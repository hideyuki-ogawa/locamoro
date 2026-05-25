from core.prompt_builder import build_prompt


def test_build_prompt_includes_clarified_task_and_input():
    prompt = build_prompt(
        {
            "goal": "Summarize the document",
            "constraints": ["Keep it short"],
            "done_conditions": ["Mentions the main idea"],
        },
        "Document body",
    )

    assert "Summarize the document" in prompt
    assert "Keep it short" in prompt
    assert "Mentions the main idea" in prompt
    assert "Document body" in prompt
    assert "Produce only the final answer" in prompt
