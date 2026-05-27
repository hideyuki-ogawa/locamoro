from core.prompt_builder import build_prompt


def test_build_prompt_includes_system_prompt_task_and_input():
    prompt = build_prompt(
        {
            "goal": "Summarize the document",
            "system_prompt": "あなたは要約エージェントです。",
        },
        "Document body",
    )

    assert "あなたは要約エージェントです。" in prompt
    assert "Summarize the document" in prompt
    assert "Document body" in prompt
    assert "Produce only the final answer" in prompt
    assert "Never return an empty response" in prompt
    assert "Start the answer immediately" in prompt
    assert "chain-of-thought" in prompt


def test_build_prompt_uses_default_system_prompt_when_missing():
    prompt = build_prompt({"goal": "Say hi", "system_prompt": ""}, "")

    assert "あなたはローカルのタスク処理エージェント" in prompt
    assert "Say hi" in prompt
    assert "Input text:" not in prompt
