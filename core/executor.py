"""LLM execution and self-verification loop."""

import json
import urllib.error
import urllib.request


MAX_ATTEMPTS = 3
DEFAULT_MAX_TOKENS = 3072


class VerificationError(RuntimeError):
    """Raised when all self-verification attempts fail."""


def execute_with_verification(
    prompt,
    clarified_task,
    config,
    max_attempts=MAX_ATTEMPTS,
    progress_callback=None,
):
    """Execute a prompt and retry until the output passes verification."""
    if max_attempts <= 0:
        raise ValueError("max_attempts must be positive")

    current_prompt = prompt
    last_output = ""
    last_reason = ""
    for attempt in range(1, max_attempts + 1):
        _report(
            progress_callback,
            {"type": "attempt_start", "attempt": attempt, "prompt": current_prompt},
        )
        response = call_chat_completion(current_prompt, config)
        last_output = response["content"]
        ok, last_reason = verify_output(last_output, clarified_task)
        _report(
            progress_callback,
            {
                "type": "attempt_result",
                "attempt": attempt,
                "status": "ok" if ok else "ng",
                "reason": last_reason,
                "output": last_output,
                "finish_reason": response.get("finish_reason"),
                "usage": response.get("usage"),
                "raw_response": response.get("raw_response"),
            },
        )
        if ok:
            return last_output
        current_prompt = build_retry_prompt(prompt, clarified_task, last_output, last_reason, attempt)

    raise VerificationError(
        f"Output failed self-verification after {max_attempts} attempts: {last_reason}"
    )


def _report(progress_callback, event):
    if progress_callback is not None:
        progress_callback(event)


def call_chat_completion(prompt, config):
    """Call an OpenAI-compatible chat completions endpoint.

    Returns a dict with the following keys (for observability — record them in transcripts):
      - content: str — assistant message text
      - finish_reason: Optional[str] — e.g. "stop", "length", "content_filter"
      - usage: Optional[dict] — prompt_tokens / completion_tokens など
      - model: Optional[str] — server-reported model name
      - raw_response: dict — レスポンス本体そのまま
    """
    payload = {
        "model": config["model"],
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": config.get("max_tokens", DEFAULT_MAX_TOKENS),
        "stream": False,
    }
    body = json.dumps(payload).encode("utf-8")
    request = urllib.request.Request(
        config["endpoint"],
        data=body,
        headers={"Content-Type": "application/json"},
        method="POST",
    )

    try:
        with urllib.request.urlopen(request, timeout=config["timeout_sec"]) as response:
            response_body = response.read().decode("utf-8")
    except urllib.error.HTTPError as exc:
        err_body = ""
        try:
            err_body = exc.read().decode("utf-8", errors="replace")
        except Exception:
            pass
        raise RuntimeError(
            f"Failed to call local LLM endpoint: HTTP {exc.code} {exc.reason}; body={err_body[:1000]}"
        ) from exc
    except urllib.error.URLError as exc:
        raise RuntimeError(f"Failed to call local LLM endpoint: {exc}") from exc

    try:
        data = json.loads(response_body)
        choice = data["choices"][0]
        content = choice["message"]["content"]
    except (KeyError, IndexError, TypeError, json.JSONDecodeError) as exc:
        raise RuntimeError(
            f"Local LLM response did not match the expected schema. body={response_body[:1000]}"
        ) from exc

    return {
        "content": content,
        "finish_reason": choice.get("finish_reason"),
        "usage": data.get("usage"),
        "model": data.get("model"),
        "raw_response": data,
    }


def verify_output(output, clarified_task):
    """Verify generated output against basic completion requirements."""
    text = (output or "").strip()
    if not text:
        return False, "output is empty"

    lowered = text.lower()
    failure_markers = (
        "i cannot",
        "i can't",
        "cannot complete",
        "unable to complete",
        "error:",
    )
    if any(marker in lowered for marker in failure_markers):
        return False, "output appears to be a failure message"

    goal = clarified_task.get("goal", "").strip()
    if goal and len(text) < min(20, len(goal)):
        return False, "output is too short to satisfy the goal"

    return True, "ok"


def build_retry_prompt(original_prompt, clarified_task, previous_output, reason, attempt):
    """Build a retry prompt that tells the model what failed verification.

    original_prompt が str の場合は str を、list (マルチモーダル content) の場合は
    list を返す。後者では元の画像 part を再添付し、前後を text part で挟む。
    """
    preface = "\n".join(
        [
            "Your previous response was invalid.",
            f"Attempt that failed: {attempt}",
            f"Failure reason: {reason}",
            "Do not return an empty response, and do not output chain-of-thought tags.",
            "",
            "Original task and input:",
        ]
    )
    closing = "\n".join(
        [
            "",
            "Previous answer:",
            previous_output or "(empty)",
            "",
            "Now produce the corrected final answer. Start immediately with the answer content.",
        ]
    )

    if isinstance(original_prompt, list):
        return (
            [{"type": "text", "text": preface}]
            + list(original_prompt)
            + [{"type": "text", "text": closing}]
        )

    return "\n".join([preface, original_prompt, closing])
