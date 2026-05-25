"""LLM execution and self-verification loop."""

import json
import urllib.error
import urllib.request


MAX_ATTEMPTS = 3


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
        last_output = call_chat_completion(current_prompt, config)
        ok, last_reason = verify_output(last_output, clarified_task)
        _report(
            progress_callback,
            {
                "type": "attempt_result",
                "attempt": attempt,
                "status": "ok" if ok else "ng",
                "reason": last_reason,
                "output": last_output,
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
    """Call an OpenAI-compatible chat completions endpoint."""
    payload = {
        "model": config["model"],
        "messages": [{"role": "user", "content": prompt}],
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
    except urllib.error.URLError as exc:
        raise RuntimeError(f"Failed to call local LLM endpoint: {exc}") from exc

    try:
        data = json.loads(response_body)
        return data["choices"][0]["message"]["content"]
    except (KeyError, IndexError, TypeError, json.JSONDecodeError) as exc:
        raise RuntimeError("Local LLM response did not match the expected schema") from exc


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
    """Build a retry prompt that tells the model what failed verification."""
    constraints = "\n".join(f"- {item}" for item in clarified_task.get("constraints", []))
    done_conditions = "\n".join(
        f"- {item}" for item in clarified_task.get("done_conditions", [])
    )
    return "\n".join(
        [
            original_prompt,
            "",
            "The previous answer failed self-verification.",
            f"Attempt: {attempt}",
            f"Reason: {reason}",
            "",
            "Original constraints:",
            constraints or "- None",
            "",
            "Done conditions:",
            done_conditions or "- None",
            "",
            "Previous answer:",
            previous_output,
            "",
            "Revise the answer so it satisfies the goal and done conditions.",
        ]
    )
