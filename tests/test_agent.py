import json
import io

import pytest

import agent
from agent import ask_clarification_questions, load_config, plan_with_clarification


def test_load_config_accepts_expected_shape(tmp_path):
    config_path = tmp_path / "config.json"
    config_path.write_text(
        json.dumps(
            {
                "endpoint": "http://localhost:13305/v1/chat/completions",
                "model": "Gemma-4-E2B-it-GGUF",
                "timeout_sec": 30,
                "stream": False,
            }
        ),
        encoding="utf-8",
    )

    config = load_config(config_path)

    assert config["model"] == "Gemma-4-E2B-it-GGUF"


def test_load_config_rejects_streaming(tmp_path):
    config_path = tmp_path / "config.json"
    config_path.write_text(
        json.dumps(
            {
                "endpoint": "http://localhost:13305/v1/chat/completions",
                "model": "Gemma-4-E2B-it-GGUF",
                "timeout_sec": 30,
                "stream": True,
            }
        ),
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="stream to false"):
        load_config(config_path)


def test_load_config_accepts_optional_planning_section(tmp_path):
    config_path = tmp_path / "config.json"
    config_path.write_text(
        json.dumps(
            {
                "endpoint": "http://localhost:13305/v1/chat/completions",
                "model": "Gemma-4-E2B-it-GGUF",
                "timeout_sec": 30,
                "stream": False,
                "planning": {
                    "enabled": True,
                    "max_rounds": 10,
                    "leader_model": "Gemma-4-E4B-it-GGUF",
                    "specialist_model": "Gemma-4-E2B-it-GGUF",
                    "specialists": [
                        {"name": "Builder", "focus": "Plan the work stages."},
                        {"name": "Reviewer", "focus": "Find ambiguity and risks."},
                    ],
                },
            }
        ),
        encoding="utf-8",
    )

    config = load_config(config_path)

    assert config["planning"]["max_rounds"] == 10


class FakeInput(io.StringIO):
    def isatty(self):
        return True


def test_ask_clarification_questions_reads_interactive_answer(monkeypatch):
    monkeypatch.setattr(agent.sys, "stdin", FakeInput("Use three bullets.\n\n"))

    answer = ask_clarification_questions(["How should the answer be formatted?"])

    assert answer == "Use three bullets."


def test_ask_clarification_questions_rejects_noninteractive_stdin(monkeypatch):
    monkeypatch.setattr(agent.sys, "stdin", io.StringIO(""))

    with pytest.raises(RuntimeError, match="stdin is not interactive"):
        ask_clarification_questions(["How should the answer be formatted?"])


def test_plan_with_clarification_replans_after_answer(monkeypatch):
    clarification = {
        "status": "needs_clarification",
        "goal": "Summarize",
        "assumptions": [],
        "constraints": [],
        "stages": [],
        "done_conditions": [],
        "system_prompt": "",
        "clarification_questions": ["How long?"],
        "discussion_summary": "Need length.",
    }
    ready = dict(clarification)
    ready.update(
        {
            "status": "ready",
            "system_prompt": "You are ready.",
            "clarification_questions": [],
        }
    )
    calls = []

    def fake_plan_task(
        task,
        input_text,
        config,
        clarification_answers=None,
        progress_callback=None,
        *,
        input_kind="text",
    ):
        calls.append((clarification_answers, input_kind))
        return clarification if len(calls) == 1 else ready

    monkeypatch.setattr(agent, "plan_task", fake_plan_task)
    monkeypatch.setattr(agent, "ask_clarification_questions", lambda questions: "Three bullets.")

    plan = plan_with_clarification("Summarize", "", {}, agent.StepReporter().planner_event)

    assert plan["status"] == "ready"
    assert calls[1][0] == [{"questions": ["How long?"], "answer": "Three bullets."}]
    # 既定では input_kind は "text"
    assert all(input_kind == "text" for _, input_kind in calls)
