import json

from core.transcript import TranscriptWriter


def base_config():
    return {
        "endpoint": "http://localhost:13305/v1/chat/completions",
        "model": "Gemma-4-E2B-it-GGUF",
        "timeout_sec": 30,
        "stream": False,
        "planning": {
            "enabled": True,
            "leader_model": "Gemma-4-E4B-it-GGUF",
            "specialist_model": "Gemma-4-E2B-it-GGUF",
            "max_rounds": 3,
            "min_rounds": 1,
        },
    }


def ready_plan_payload(system_prompt="You are a careful agent."):
    return {
        "status": "ready",
        "goal": "Summarize the input",
        "system_prompt": system_prompt,
        "clarification_questions": [],
        "next_round_agenda": [],
        "leader_opinion": "",
        "notes": "ok",
    }


def builder_output(body="Draft body"):
    return f"DRAFT:\n{body}\n\nCHANGES:\n- 初版"


def test_transcript_writes_round_structure_with_round0_and_evolution(tmp_path):
    writer = TranscriptWriter.start(
        task="Summarize the input",
        input_text="hello world",
        config=base_config(),
        log_dir=tmp_path,
    )

    # Round 0: Leader opening
    writer.planner_event(
        {
            "type": "planner_leader_opening",
            "round": 0,
            "model": "Gemma-4-E4B-it-GGUF",
            "prompt": "opening prompt",
            "raw_output": "INTERPRETATION:\n...\n\nDECISION: proceed",
            "interpretation": "summarize",
            "approach": "plain",
            "key_points": ["長さ", "形式"],
            "decision": "proceed",
            "clarification_questions": [],
        }
    )

    # Round 1
    writer.planner_event({"type": "planner_round_start", "round": 1, "max_rounds": 3})
    writer.planner_event(
        {
            "type": "planner_specialist",
            "round": 1,
            "name": "組み立て役",
            "role_style": "builder",
            "model": "Gemma-4-E2B-it-GGUF",
            "prompt": "builder prompt round 1",
            "output": builder_output("Draft v1"),
        }
    )
    writer.planner_event(
        {
            "type": "planner_specialist",
            "round": 1,
            "name": "検証役",
            "role_style": "critic",
            "model": "Gemma-4-E2B-it-GGUF",
            "prompt": "critic prompt round 1",
            "output": "critic output round 1",
        }
    )
    writer.planner_event(
        {
            "type": "planner_leader",
            "round": 1,
            "model": "Gemma-4-E4B-it-GGUF",
            "prompt": "leader prompt round 1",
            "raw_output": "OPINION:\n...\n\nDECISION: continue\n\nNEXT_AGENDA:\n- foo",
            "opinion_text": "needs more form",
            "decision": "continue",
            "next_round_agenda": ["foo"],
            "notes": "",
        }
    )

    # Round 2
    writer.planner_event({"type": "planner_round_start", "round": 2, "max_rounds": 3})
    writer.planner_event(
        {
            "type": "planner_specialist",
            "round": 2,
            "name": "組み立て役",
            "role_style": "builder",
            "model": "Gemma-4-E2B-it-GGUF",
            "prompt": "builder prompt round 2",
            "output": builder_output("Draft v2 final"),
        }
    )
    writer.planner_event(
        {
            "type": "planner_specialist",
            "round": 2,
            "name": "検証役",
            "role_style": "critic",
            "model": "Gemma-4-E2B-it-GGUF",
            "prompt": "critic prompt round 2",
            "output": "critic output round 2",
        }
    )
    writer.planner_event(
        {
            "type": "planner_leader",
            "round": 2,
            "model": "Gemma-4-E4B-it-GGUF",
            "prompt": "leader prompt round 2",
            "raw_output": "OPINION:\n...\n\nDECISION: ready",
            "opinion_text": "looks good",
            "decision": "ready",
            "next_round_agenda": [],
            "notes": "ok",
        }
    )

    final_plan = ready_plan_payload("Draft v2 final")
    writer.executor_event({"type": "attempt_start", "attempt": 1, "prompt": "exec prompt"})
    writer.executor_event(
        {
            "type": "attempt_result",
            "attempt": 1,
            "status": "ok",
            "reason": "ok",
            "output": "final answer",
        }
    )

    writer.finalize(final_plan=final_plan, final_output="final answer")

    document = json.loads(writer.path.read_text(encoding="utf-8"))

    assert document["schema_version"] == 2
    assert document["task"] == "Summarize the input"
    assert document["goal"] == "Summarize the input"
    assert document["final_status"] == "ready"
    assert document["config_snapshot"]["leader_model"] == "Gemma-4-E4B-it-GGUF"

    assert [item["round"] for item in document["rounds"]] == [0, 1, 2]
    round_zero = document["rounds"][0]
    assert round_zero["leader_opening"]["decision"] == "proceed"
    assert round_zero["leader_opening"]["key_points"] == ["長さ", "形式"]
    assert round_zero["leader_opening"]["interpretation"] == "summarize"

    round_one = document["rounds"][1]
    assert round_one["builder_draft_before"] is None
    assert round_one["builder_draft_after"] == "Draft v1"
    assert [s["name"] for s in round_one["specialists"]] == ["組み立て役", "検証役"]
    assert round_one["leader"]["prompt"] == "leader prompt round 1"
    assert round_one["leader"]["decision"] == "continue"
    assert round_one["leader"]["opinion_text"] == "needs more form"
    assert round_one["leader"]["next_round_agenda"] == ["foo"]

    round_two = document["rounds"][2]
    assert round_two["builder_draft_before"] == "Draft v1"
    assert round_two["builder_draft_after"] == "Draft v2 final"
    assert round_two["leader"]["decision"] == "ready"

    assert document["builder_draft_evolution"] == [
        {"round": 1, "text": "Draft v1"},
        {"round": 2, "text": "Draft v2 final"},
    ]

    assert document["executor"]["attempts"][0]["status"] == "ok"
    assert document["executor"]["attempts"][0]["output"] == "final answer"
    assert document["executor"]["final_output"] == "final answer"
    assert document["error"] is None


def test_transcript_round0_only_clarification_path(tmp_path):
    writer = TranscriptWriter.start(
        task="Do something vague",
        input_text="",
        config=base_config(),
        log_dir=tmp_path,
    )
    writer.planner_event(
        {
            "type": "planner_leader_opening",
            "round": 0,
            "model": "Gemma-4-E4B-it-GGUF",
            "prompt": "opening prompt",
            "raw_output": "INTERPRETATION:\n...\n\nDECISION: needs_clarification",
            "interpretation": "vague",
            "approach": "ask",
            "key_points": [],
            "decision": "needs_clarification",
            "clarification_questions": ["何が欲しいですか？"],
        }
    )
    writer.finalize(
        final_plan={
            "status": "needs_clarification",
            "goal": "Do something vague",
            "clarification_questions": ["何が欲しいですか？"],
        },
        final_output=None,
    )

    document = json.loads(writer.path.read_text(encoding="utf-8"))
    assert document["schema_version"] == 2
    assert document["final_status"] == "needs_clarification"
    assert [item["round"] for item in document["rounds"]] == [0]
    assert document["rounds"][0]["leader_opening"]["clarification_questions"] == [
        "何が欲しいですか？"
    ]
    assert document["builder_draft_evolution"] == []


def test_transcript_finalize_error_writes_failed_status(tmp_path):
    writer = TranscriptWriter.start(
        task="T",
        input_text="",
        config=base_config(),
        log_dir=tmp_path,
    )
    writer.planner_event({"type": "planner_round_start", "round": 1, "max_rounds": 3})

    writer.finalize_error(RuntimeError("boom"))

    document = json.loads(writer.path.read_text(encoding="utf-8"))
    assert document["final_status"] == "failed"
    assert "boom" in document["error"]


def test_transcript_records_response_meta(tmp_path):
    writer = TranscriptWriter.start(
        task="T",
        input_text="",
        config=base_config(),
        log_dir=tmp_path,
    )
    writer.planner_event(
        {
            "type": "planner_leader_opening",
            "round": 0,
            "model": "Gemma-4-E4B-it-GGUF",
            "prompt": "opening prompt",
            "raw_output": "INTERPRETATION:\n...\n\nDECISION: proceed",
            "interpretation": "x",
            "approach": "y",
            "key_points": [],
            "decision": "proceed",
            "clarification_questions": [],
            "finish_reason": "stop",
            "usage": {"prompt_tokens": 500, "completion_tokens": 200},
            "raw_response": {"id": "resp-0"},
        }
    )
    writer.planner_event({"type": "planner_round_start", "round": 1, "max_rounds": 3})
    writer.planner_event(
        {
            "type": "planner_specialist",
            "round": 1,
            "name": "組み立て役",
            "role_style": "builder",
            "model": "Gemma-4-E2B-it-GGUF",
            "prompt": "builder prompt",
            "output": builder_output("Draft"),
            "finish_reason": "length",
            "usage": {"prompt_tokens": 1000, "completion_tokens": 1500},
            "raw_response": {"id": "resp-b"},
        }
    )
    writer.planner_event(
        {
            "type": "planner_leader",
            "round": 1,
            "model": "Gemma-4-E4B-it-GGUF",
            "prompt": "leader prompt",
            "raw_output": "OPINION:\nx\nDECISION: ready",
            "opinion_text": "x",
            "decision": "ready",
            "next_round_agenda": [],
            "notes": "",
            "finish_reason": "stop",
            "usage": {"prompt_tokens": 1200, "completion_tokens": 300},
            "raw_response": {"id": "resp-l"},
            "retry": {
                "prompt": "retry prompt",
                "raw_output": "garbage",
                "finish_reason": "length",
                "usage": {"prompt_tokens": 1100, "completion_tokens": 2000},
                "raw_response": {"id": "resp-l-retry"},
                "adopted": False,
            },
        }
    )
    writer.finalize(
        final_plan={"status": "ready", "goal": "T"},
        final_output="answer",
    )

    document = json.loads(writer.path.read_text(encoding="utf-8"))
    opening = document["rounds"][0]["leader_opening"]
    assert opening["finish_reason"] == "stop"
    assert opening["usage"]["prompt_tokens"] == 500
    assert opening["raw_response"]["id"] == "resp-0"

    builder_record = document["rounds"][1]["specialists"][0]
    assert builder_record["finish_reason"] == "length"
    assert builder_record["usage"]["completion_tokens"] == 1500
    assert builder_record["raw_response"]["id"] == "resp-b"

    leader_record = document["rounds"][1]["leader"]
    assert leader_record["finish_reason"] == "stop"
    assert leader_record["raw_response"]["id"] == "resp-l"
    assert leader_record["retry"]["adopted"] is False
    assert leader_record["retry"]["raw_response"]["id"] == "resp-l-retry"


def test_transcript_records_input_kind_image_with_meta(tmp_path):
    writer = TranscriptWriter.start(
        task="この画像を説明して",
        input_text="画像メタ情報:\n- フォーマット: PNG\n- 寸法: 1024×768px",
        config=base_config(),
        log_dir=tmp_path,
        input_kind="image",
        input_meta={"format": "PNG", "width": 1024, "height": 768, "size_bytes": 9999},
    )
    writer.finalize(final_plan=ready_plan_payload(), final_output="answer")

    document = json.loads(writer.path.read_text(encoding="utf-8"))
    assert document["input_kind"] == "image"
    assert document["input_meta"]["format"] == "PNG"
    assert document["input_meta"]["width"] == 1024


def test_transcript_defaults_input_kind_to_text(tmp_path):
    writer = TranscriptWriter.start(
        task="t",
        input_text="hello",
        config=base_config(),
        log_dir=tmp_path,
    )
    writer.finalize(final_plan=ready_plan_payload(), final_output="answer")

    document = json.loads(writer.path.read_text(encoding="utf-8"))
    assert document["input_kind"] == "text"
    assert document["input_meta"] is None


def test_transcript_truncates_long_input_preview(tmp_path):
    long_text = "あ" * 5000
    writer = TranscriptWriter.start(
        task="T",
        input_text=long_text,
        config=base_config(),
        log_dir=tmp_path,
    )
    writer.finalize(final_plan=ready_plan_payload(), final_output="x")

    document = json.loads(writer.path.read_text(encoding="utf-8"))
    assert document["input_text_chars"] == 5000
    assert document["input_text_truncated"] is True
    assert len(document["input_text_preview"]) == 4000
