import json
from unittest.mock import patch

import pytest

from core.executor import VerificationError, call_chat_completion, execute_with_verification


class FakeResponse:
    def __init__(self, content):
        self.content = content

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, traceback):
        return False

    def read(self):
        return self.content


def response_bytes(content):
    return json.dumps({"choices": [{"message": {"content": content}}]}).encode("utf-8")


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
    assert result == "done"
    assert payload == {
        "model": "Gemma-4-E2B-it-GGUF",
        "messages": [{"role": "user", "content": "hello"}],
        "stream": False,
    }
    assert mock.call_args.kwargs["timeout"] == 30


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

    assert events == [
        {"type": "attempt_start", "attempt": 1, "prompt": "prompt"},
        {
            "type": "attempt_result",
            "attempt": 1,
            "status": "ok",
            "reason": "ok",
            "output": "This final answer is complete enough.",
        },
    ]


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
