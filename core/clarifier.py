"""Task clarification helpers."""


def clarify_task(task, input_text=""):
    """Return a dict describing the task goal, constraints, and done conditions."""
    normalized_task = (task or "").strip()
    if not normalized_task:
        raise ValueError("Task must not be empty")

    constraints = [
        "Use only the provided task and optional input text.",
        "Preserve important facts and structure from the input.",
    ]
    if input_text:
        constraints.append("Base the answer on the supplied input file content.")
    else:
        constraints.append("Proceed using the task text when no input file is supplied.")

    return {
        "goal": normalized_task,
        "constraints": constraints,
        "done_conditions": [
            "The output directly addresses the stated goal.",
            "The output is complete enough for the user to act on.",
            "The output does not contain unrelated filler.",
        ],
    }
