"""Prompt construction for clarified tasks."""


def build_prompt(clarified_task, input_text=""):
    """Build the execution prompt passed to the local LLM."""
    goal = clarified_task["goal"]
    constraints = clarified_task.get("constraints", [])
    done_conditions = clarified_task.get("done_conditions", [])

    parts = [
        "You are a local task processing agent.",
        "",
        "Goal:",
        goal,
        "",
        "Constraints:",
        _format_list(constraints),
        "",
        "Done conditions:",
        _format_list(done_conditions),
    ]
    if input_text:
        parts.extend(["", "Input:", input_text])
    parts.extend(["", "Produce only the final answer for the user."])
    return "\n".join(parts)


def _format_list(items):
    if not items:
        return "- None"
    return "\n".join(f"- {item}" for item in items)
