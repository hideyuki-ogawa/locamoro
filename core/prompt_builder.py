"""Prompt construction for planned tasks."""


DEFAULT_SYSTEM_PROMPT = (
    "あなたはローカルのタスク処理エージェントです。"
    "ユーザーのタスクと入力に厳密に従って、最終成果物をそのまま出力してください。"
)


def build_prompt(planned_task, input_text=""):
    """Build the execution prompt passed to the local LLM."""
    goal = planned_task["goal"]
    system_prompt = planned_task.get("system_prompt") or DEFAULT_SYSTEM_PROMPT

    parts = [system_prompt, "", "Task:", goal]
    if input_text:
        parts.extend(["", "Input text:", input_text])
    parts.extend(
        [
            "",
            "Final response rules:",
            "- Produce only the final answer for the user.",
            "- Never return an empty response.",
            "- Start the answer immediately with the requested result.",
            "- Do not include planning notes, agent names, or chain-of-thought tags.",
        ]
    )
    return "\n".join(parts)
