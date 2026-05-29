from unittest.mock import patch

import pytest

from core.planner import PlanningError, plan_task


def llm(content, finish_reason="stop"):
    """Helper to build a call_chat_completion-style response dict."""
    return {
        "content": content,
        "finish_reason": finish_reason,
        "usage": {"prompt_tokens": 100, "completion_tokens": 50},
        "model": "test-model",
        "raw_response": {
            "choices": [
                {"message": {"content": content}, "finish_reason": finish_reason}
            ]
        },
    }


def llm_seq(*contents):
    """Helper to wrap a list of string responses into LLM dicts."""
    return [llm(c) for c in contents]


def config():
    return {
        "endpoint": "http://localhost:13305/v1/chat/completions",
        "model": "Gemma-4-E2B-it-GGUF",
        "timeout_sec": 30,
        "stream": False,
        "planning": {"min_rounds": 1, "max_rounds": 2},
    }


def opening_proceed():
    return (
        "INTERPRETATION:\nタスクは入力を要約する。\n\n"
        "APPROACH:\n素直な日本語要約 system_prompt を組む。\n\n"
        "KEY_POINTS:\n- 出力形式\n- 長さ制約\n\n"
        "DECISION: proceed\n"
    )


def opening_clarify():
    return (
        "INTERPRETATION:\nゴールが不明。\n\n"
        "APPROACH:\n質問を返したい。\n\n"
        "KEY_POINTS:\n- 不明点を解消\n\n"
        "DECISION: needs_clarification\n\n"
        "CLARIFICATION_QUESTIONS:\n- 何字程度ですか？\n"
    )


def builder_draft(body="あなたは入力を1段落で要約するエージェントです。"):
    return (
        f"DRAFT:\n{body}\n\n"
        "CHANGES:\n- 初版\n\n"
        "REASONING:\n- 素直に書いた\n\n"
        "OPEN:\n- なし"
    )


def critic_sufficient():
    return "GOAL_FIT:\nOK\n\nSUFFICIENT\nREASON:\n- a\n- b\n- c"


def critic_issues():
    return "GOAL_FIT:\nNeeds work.\n\nISSUES:\n1. 出力形式が不明: 箇条書きと明記して"


def leader_ready():
    return (
        "OPINION:\n組み立て役のDRAFTで十分到達できる。\n\n"
        "DECISION: ready\n\n"
        "NEXT_AGENDA:\n\n"
        "NOTES:\nなし\n"
    )


def leader_continue():
    return (
        "OPINION:\n出力形式が曖昧。\n\n"
        "DECISION: continue\n\n"
        "NEXT_AGENDA:\n- 出力形式を箇条書きに固定する\n\n"
        "NOTES:\nなし\n"
    )


def leader_clarification():
    return (
        "OPINION:\n要約長が分からない。\n\n"
        "DECISION: needs_clarification\n\n"
        "CLARIFICATION_QUESTIONS:\n- 要約は何字ですか？\n\n"
        "NOTES:\n要件確定が必要\n"
    )


def test_plan_task_round0_proceed_then_ready():
    outputs = [
        opening_proceed(),
        builder_draft(),
        critic_sufficient(),
        leader_ready(),
    ]
    with patch("core.planner.call_chat_completion", side_effect=llm_seq(*outputs)) as mock:
        plan = plan_task("Summarize the input", "hello world", config())

    assert plan["status"] == "ready"
    assert "あなたは入力を1段落で要約するエージェント" in plan["system_prompt"]
    assert mock.call_count == 4


def test_plan_task_uses_builder_draft_as_system_prompt():
    body = "あなたは特殊な要約エージェントです。出力は3行。"
    outputs = [
        opening_proceed(),
        builder_draft(body=body),
        critic_sufficient(),
        leader_ready(),
    ]
    with patch("core.planner.call_chat_completion", side_effect=llm_seq(*outputs)):
        plan = plan_task("Summarize the input", "hello world", config())

    assert plan["system_prompt"] == body


def test_plan_task_carries_agenda_to_next_round_builder():
    test_config = config()
    test_config["planning"] = {"min_rounds": 1, "max_rounds": 2}
    prompts = []
    outputs = [
        opening_proceed(),
        builder_draft(body="draft v1"),
        critic_issues(),
        leader_continue(),
        builder_draft(body="draft v2"),
        critic_sufficient(),
        leader_ready(),
    ]

    def fake_call(prompt, call_config):
        prompts.append(prompt)
        return llm(outputs[len(prompts) - 1])

    with patch("core.planner.call_chat_completion", side_effect=fake_call):
        plan = plan_task("Summarize the input", "", test_config)

    assert plan["status"] == "ready"
    assert plan["system_prompt"] == "draft v2"
    builder_round_two_prompt = prompts[4]
    assert "出力形式を箇条書きに固定する" in builder_round_two_prompt


def test_plan_task_clarification_at_round0():
    outputs = [opening_clarify()]
    with patch("core.planner.call_chat_completion", side_effect=llm_seq(*outputs)) as mock:
        plan = plan_task("Do something", "", config())

    assert plan["status"] == "needs_clarification"
    assert plan["clarification_questions"] == ["何字程度ですか？"]
    assert mock.call_count == 1


def test_plan_task_clarification_during_round():
    outputs = [
        opening_proceed(),
        builder_draft(),
        critic_issues(),
        leader_clarification(),
    ]
    with patch("core.planner.call_chat_completion", side_effect=llm_seq(*outputs)):
        plan = plan_task("Summarize the input", "x", config())

    assert plan["status"] == "needs_clarification"
    assert "要約は何字ですか？" in plan["clarification_questions"]


def test_plan_task_stops_at_max_rounds_and_uses_latest_draft():
    test_config = config()
    test_config["planning"] = {"min_rounds": 1, "max_rounds": 2}
    outputs = [
        opening_proceed(),
        builder_draft(body="d1"),
        critic_issues(),
        leader_continue(),
        builder_draft(body="d2"),
        critic_issues(),
        leader_continue(),
    ]
    with patch("core.planner.call_chat_completion", side_effect=llm_seq(*outputs)):
        plan = plan_task("Summarize the input", "", test_config)

    assert plan["status"] == "ready"
    assert plan["system_prompt"] == "d2"


def test_plan_task_critic_receives_current_round_builder_output():
    outputs = [
        opening_proceed(),
        builder_draft(body="あなたはPII匿名化エージェントです。"),
        critic_sufficient(),
        leader_ready(),
    ]
    prompts = []

    def fake_call(prompt, call_config):
        prompts.append(prompt)
        return llm(outputs[len(prompts) - 1])

    with patch("core.planner.call_chat_completion", side_effect=fake_call):
        plan_task("Mask PII", "sample", config())

    critic_prompt = prompts[2]
    assert "今ラウンドの組み立て役の発言" in critic_prompt
    assert "あなたはPII匿名化エージェントです。" in critic_prompt


def test_plan_task_forces_minimum_discussion_rounds():
    test_config = config()
    test_config["planning"] = {"min_rounds": 2, "max_rounds": 2}
    outputs = [
        opening_proceed(),
        builder_draft(body="d1"),
        critic_sufficient(),
        leader_ready(),  # min_rounds 未達なので継続される
        builder_draft(body="d2"),
        critic_sufficient(),
        leader_ready(),
    ]
    with patch("core.planner.call_chat_completion", side_effect=llm_seq(*outputs)) as mock:
        plan = plan_task("Summarize", "", test_config)

    assert plan["status"] == "ready"
    assert plan["system_prompt"] == "d2"
    assert mock.call_count == 7


def test_plan_task_can_use_basic_plan_when_planning_disabled():
    test_config = config()
    test_config["planning"] = {"enabled": False, "min_rounds": 1}

    with patch("core.planner.call_chat_completion") as mock:
        plan = plan_task("Write a greeting", "", test_config)

    assert plan["status"] == "ready"
    assert plan["goal"] == "Write a greeting"
    assert plan["system_prompt"]
    mock.assert_not_called()


def test_plan_task_retries_leader_when_decision_missing():
    leader_bad = "OPINION:\n何か言ったけど DECISION 行を入れ忘れた\n\nNEXT_AGENDA:\n- foo"
    outputs = [
        opening_proceed(),
        builder_draft(),
        critic_sufficient(),
        leader_bad,
        leader_ready(),
    ]
    with patch("core.planner.call_chat_completion", side_effect=llm_seq(*outputs)) as mock:
        plan = plan_task("Summarize", "", config())

    assert plan["status"] == "ready"
    assert mock.call_count == 5


def test_plan_task_defaults_to_continue_when_retry_also_fails():
    leader_bad = "OPINION:\nDECISION 行抜け\n\nNEXT_AGENDA:\n- something"
    test_config = config()
    test_config["planning"] = {"min_rounds": 1, "max_rounds": 2}
    outputs = [
        opening_proceed(),
        builder_draft(body="d1"),
        critic_sufficient(),
        leader_bad,            # round 1 main: decision missing
        leader_bad,            # round 1 retry: still missing → continue 扱い
        builder_draft(body="d2"),
        critic_sufficient(),
        leader_ready(),        # round 2: ready
    ]
    with patch("core.planner.call_chat_completion", side_effect=llm_seq(*outputs)):
        plan = plan_task("Summarize", "", test_config)

    assert plan["status"] == "ready"
    assert plan["system_prompt"] == "d2"


def test_plan_task_uses_role_specific_max_tokens():
    role_max_tokens = []
    outputs = [
        opening_proceed(),
        builder_draft(),
        critic_sufficient(),
        leader_ready(),
    ]

    def fake_call(prompt, call_config):
        role_max_tokens.append(call_config.get("max_tokens"))
        return llm(outputs[len(role_max_tokens) - 1])

    test_config = config()
    test_config["planning"] = {
        "min_rounds": 1,
        "max_rounds": 1,
        "max_tokens": {
            "builder": 1234,
            "critic": 2222,
            "leader": 3333,
            "leader_opening": 999,
        },
    }

    with patch("core.planner.call_chat_completion", side_effect=fake_call):
        plan_task("Summarize the input", "", test_config)

    assert role_max_tokens == [999, 1234, 2222, 3333]


def test_plan_task_uses_role_specific_timeout():
    role_timeouts = []
    outputs = [
        opening_proceed(),
        builder_draft(),
        critic_sufficient(),
        leader_ready(),
    ]

    def fake_call(prompt, call_config):
        role_timeouts.append(call_config.get("timeout_sec"))
        return llm(outputs[len(role_timeouts) - 1])

    test_config = config()
    test_config["planning"] = {
        "min_rounds": 1,
        "max_rounds": 1,
        "timeout_sec": {
            "builder": 45,
            "critic": 60,
            "leader": 200,
            "leader_opening": 30,
        },
    }

    with patch("core.planner.call_chat_completion", side_effect=fake_call):
        plan_task("Summarize the input", "", test_config)

    assert role_timeouts == [30, 45, 60, 200]


def test_default_specialists_use_japanese_role_definitions():
    outputs = [
        opening_proceed(),
        builder_draft(),
        critic_sufficient(),
        leader_ready(),
    ]
    prompts = []

    def fake_call(prompt, call_config):
        prompts.append(prompt)
        return llm(outputs[len(prompts) - 1])

    with patch("core.planner.call_chat_completion", side_effect=fake_call):
        plan_task("Summarize the input", "", config())

    # prompts[0] は Round 0 リーダー、[1] は組み立て役、[2] は検証役
    assert "あなたは「組み立て役」です。" in prompts[1]
    assert "あなたは「検証役」です。" in prompts[2]


def test_critic_prompt_forbids_simultaneous_issues_and_sufficient():
    outputs = [
        opening_proceed(),
        builder_draft(),
        critic_sufficient(),
        leader_ready(),
    ]
    prompts = []

    def fake_call(prompt, call_config):
        prompts.append(prompt)
        return llm(outputs[len(prompts) - 1])

    with patch("core.planner.call_chat_completion", side_effect=fake_call):
        plan_task("Summarize the input", "", config())

    critic_prompt = prompts[2]
    assert "ISSUES と SUFFICIENT は排他" in critic_prompt
    assert "両方の同時出力は禁止" in critic_prompt


def test_plan_task_limits_large_system_prompt():
    body = "x" * 3000
    outputs = [
        opening_proceed(),
        builder_draft(body=body),
        critic_sufficient(),
        leader_ready(),
    ]
    with patch("core.planner.call_chat_completion", side_effect=llm_seq(*outputs)):
        plan = plan_task("Summarize", "hello", config())

    assert len(plan["system_prompt"]) < 1300
    assert plan["system_prompt"].endswith("...(truncated)")


def test_leader_prompt_does_not_contain_specialist_json_dump():
    outputs = [
        opening_proceed(),
        builder_draft(),
        critic_sufficient(),
        leader_ready(),
    ]
    prompts = []

    def fake_call(prompt, call_config):
        prompts.append(prompt)
        return llm(outputs[len(prompts) - 1])

    with patch("core.planner.call_chat_completion", side_effect=fake_call):
        plan_task("Summarize", "", config())

    leader_prompt = prompts[3]
    assert '"name":' not in leader_prompt
    assert '"focus":' not in leader_prompt
    assert '"output":' not in leader_prompt


def test_round0_leader_receives_input_text():
    outputs = [
        opening_proceed(),
        builder_draft(),
        critic_sufficient(),
        leader_ready(),
    ]
    prompts = []

    def fake_call(prompt, call_config):
        prompts.append(prompt)
        return llm(outputs[len(prompts) - 1])

    with patch("core.planner.call_chat_completion", side_effect=fake_call):
        plan_task("Summarize", "hello world body", config())

    assert "hello world body" in prompts[0]


def test_invalid_planning_max_rounds_raises():
    test_config = config()
    test_config["planning"] = {"max_rounds": 0}
    with pytest.raises(ValueError, match="max_rounds"):
        plan_task("Summarize", "", test_config)


def test_plan_task_rejects_unknown_input_kind():
    with pytest.raises(ValueError, match="Unsupported input_kind"):
        plan_task("t", "", config(), input_kind="video")


def test_plan_task_blind_mode_injects_advisory_for_image_input():
    """input_kind='image' のとき、全プロンプトに妄想モードの注意書きが入り、
    入力欄ラベルも "メタ情報" に切り替わる。"""
    outputs = [
        opening_proceed(),
        builder_draft(),
        critic_sufficient(),
        leader_ready(),
    ]
    prompts = []

    def fake_call(prompt, call_config):
        prompts.append(prompt)
        return llm(outputs[len(prompts) - 1])

    image_meta_text = (
        "画像メタ情報 (本体は executor のみが参照):\n"
        "- フォーマット: PNG\n- 寸法: 800×600px"
    )

    with patch("core.planner.call_chat_completion", side_effect=fake_call):
        plan_task("画像を説明して", image_meta_text, config(), input_kind="image")

    # 4 つすべて (opening / builder / critic / leader) に advisory が入る
    for index, prompt in enumerate(prompts):
        assert "妄想モード" in prompt, f"missing advisory in prompt[{index}]"
        assert "画像本体は会議には共有されません" in prompt, (
            f"missing meta-only label in prompt[{index}]"
        )
        # 画像メタ情報のテキストはそのまま渡る
        assert "800×600px" in prompt


def test_plan_task_text_mode_does_not_inject_advisory():
    outputs = [
        opening_proceed(),
        builder_draft(),
        critic_sufficient(),
        leader_ready(),
    ]
    prompts = []

    def fake_call(prompt, call_config):
        prompts.append(prompt)
        return llm(outputs[len(prompts) - 1])

    with patch("core.planner.call_chat_completion", side_effect=fake_call):
        plan_task("Summarize", "body", config())  # default input_kind="text"

    for prompt in prompts:
        assert "妄想モード" not in prompt
        # 通常のラベルが出る
        assert "ユーザーが渡した入力テキスト" in prompt
