import io
import json
import urllib.error
from unittest.mock import patch

import pytest

from core.executor import VerificationError, call_chat_completion, execute_with_verification
from core.executor import build_retry_prompt


class FakeResponse:
    def __init__(self, content):
        self.content = content

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, traceback):
        return False

    def read(self):
        return self.content


def response_bytes(content, finish_reason="stop", usage=None):
    payload = {
        "choices": [{"message": {"content": content}, "finish_reason": finish_reason}],
        "usage": usage or {"prompt_tokens": 10, "completion_tokens": 5},
        "model": "Gemma-4-E2B-it-GGUF",
    }
    return json.dumps(payload).encode("utf-8")


def test_call_chat_completion_sends_expected_request():
    config = {
        "endpoint": "http://localhost:13305/v1/chat/completions",
        "model": "Gemma-4-E2B-it-GGUF",
        "timeout_sec": 30,
        "stream": False,
    }

    with patch("urllib.request.urlopen", return_value=FakeResponse(response_bytes("done"))) as mock:
        result = call_chat_completion("hello", config)

    request = mock.call_args.args[0]
    payload = json.loads(request.data.decode("utf-8"))
    assert result["content"] == "done"
    assert result["finish_reason"] == "stop"
    assert result["usage"] == {"prompt_tokens": 10, "completion_tokens": 5}
    assert result["model"] == "Gemma-4-E2B-it-GGUF"
    assert result["raw_response"]["choices"][0]["message"]["content"] == "done"
    assert payload == {
        "model": "Gemma-4-E2B-it-GGUF",
        "messages": [{"role": "user", "content": "hello"}],
        "max_tokens": 3072,
        "stream": False,
    }
    assert mock.call_args.kwargs["timeout"] == 30


def test_call_chat_completion_accepts_configured_max_tokens():
    config = {
        "endpoint": "http://localhost:13305/v1/chat/completions",
        "model": "Gemma-4-E2B-it-GGUF",
        "timeout_sec": 30,
        "stream": False,
        "max_tokens": 500,
    }

    with patch("urllib.request.urlopen", return_value=FakeResponse(response_bytes("done"))) as mock:
        call_chat_completion("hello", config)

    request = mock.call_args.args[0]
    payload = json.loads(request.data.decode("utf-8"))
    assert payload["max_tokens"] == 500


def test_execute_with_verification_retries_until_success():
    outputs = [
        FakeResponse(response_bytes("")),
        FakeResponse(response_bytes("This final answer is complete enough.")),
    ]

    config = {
        "endpoint": "http://localhost:13305/v1/chat/completions",
        "model": "Gemma-4-E2B-it-GGUF",
        "timeout_sec": 30,
        "stream": False,
    }
    clarified = {
        "goal": "Create an answer",
        "constraints": ["Be useful"],
        "done_conditions": ["Non-empty"],
    }

    with patch("urllib.request.urlopen", side_effect=outputs) as mock:
        result = execute_with_verification("prompt", clarified, config)

    assert result == "This final answer is complete enough."
    assert mock.call_count == 2


def test_execute_with_verification_reports_attempt_progress():
    outputs = [FakeResponse(response_bytes("This final answer is complete enough."))]
    config = {
        "endpoint": "http://localhost:13305/v1/chat/completions",
        "model": "Gemma-4-E2B-it-GGUF",
        "timeout_sec": 30,
        "stream": False,
    }
    clarified = {
        "goal": "Create an answer",
        "constraints": ["Be useful"],
        "done_conditions": ["Non-empty"],
    }
    events = []

    with patch("urllib.request.urlopen", side_effect=outputs):
        execute_with_verification("prompt", clarified, config, progress_callback=events.append)

    assert events[0] == {"type": "attempt_start", "attempt": 1, "prompt": "prompt"}
    result_event = events[1]
    assert result_event["type"] == "attempt_result"
    assert result_event["attempt"] == 1
    assert result_event["status"] == "ok"
    assert result_event["reason"] == "ok"
    assert result_event["output"] == "This final answer is complete enough."
    assert result_event["finish_reason"] == "stop"
    assert result_event["usage"] == {"prompt_tokens": 10, "completion_tokens": 5}
    assert result_event["raw_response"]["choices"][0]["finish_reason"] == "stop"


def test_execute_with_verification_stops_after_three_failures():
    outputs = [FakeResponse(response_bytes("")) for _ in range(3)]
    config = {
        "endpoint": "http://localhost:13305/v1/chat/completions",
        "model": "Gemma-4-E2B-it-GGUF",
        "timeout_sec": 30,
        "stream": False,
    }
    clarified = {
        "goal": "Create an answer",
        "constraints": [],
        "done_conditions": [],
    }

    with patch("urllib.request.urlopen", side_effect=outputs) as mock:
        with pytest.raises(VerificationError):
            execute_with_verification("prompt", clarified, config)

    assert mock.call_count == 3


def test_call_chat_completion_surfaces_http_error_body():
    config = {
        "endpoint": "http://localhost:13305/v1/chat/completions",
        "model": "Gemma-4-E2B-it-GGUF",
        "timeout_sec": 30,
        "stream": False,
    }
    err_body = b'{"error":"prompt too long: 12345 tokens"}'
    http_err = urllib.error.HTTPError(
        url=config["endpoint"],
        code=400,
        msg="Bad Request",
        hdrs=None,
        fp=io.BytesIO(err_body),
    )

    with patch("urllib.request.urlopen", side_effect=http_err):
        with pytest.raises(RuntimeError, match="prompt too long"):
            call_chat_completion("hello", config)


def test_build_retry_prompt_repeats_original_prompt_and_empty_previous_answer():
    retry_prompt = build_retry_prompt(
        "Original task and input",
        {},
        "",
        "output is empty",
        2,
    )

    assert "Original task and input:" in retry_prompt
    assert "Original task and input" in retry_prompt
    assert "Previous answer:\n(empty)" in retry_prompt
    assert "Start immediately with the answer content" in retry_prompt


def test_build_retry_prompt_preserves_image_part_for_multimodal_input():
    original = [
        {"type": "text", "text": "system + task"},
        {"type": "image_url", "image_url": {"url": "data:image/png;base64,ZmFrZQ=="}},
    ]

    retry = build_retry_prompt(original, {}, "bad answer", "output is empty", 1)

    assert isinstance(retry, list)
    # 先頭: 失敗通知の text part
    assert retry[0]["type"] == "text"
    assert "Failure reason: output is empty" in retry[0]["text"]
    # 中央: 元の text + image を保持
    assert retry[1] == original[0]
    assert retry[2] == original[1]
    # 末尾: 再生成指示の text part
    assert retry[-1]["type"] == "text"
    assert "Previous answer:\nbad answer" in retry[-1]["text"]
    assert "Start immediately with the answer content" in retry[-1]["text"]


def test_call_chat_completion_passes_list_content_through():
    """画像入りリスト content も payload にそのまま渡る。"""
    config = {
        "endpoint": "http://localhost:13305/v1/chat/completions",
        "model": "Gemma-4-E2B-it-GGUF",
        "timeout_sec": 30,
        "stream": False,
    }
    multimodal = [
        {"type": "text", "text": "describe"},
        {"type": "image_url", "image_url": {"url": "data:image/png;base64,ZmFrZQ=="}},
    ]

    with patch("urllib.request.urlopen", return_value=FakeResponse(response_bytes("ok"))) as mock:
        call_chat_completion(multimodal, config)

    payload = json.loads(mock.call_args.args[0].data.decode("utf-8"))
    assert payload["messages"][0]["content"] == multimodal
