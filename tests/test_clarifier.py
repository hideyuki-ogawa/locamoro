from core.clarifier import clarify_task


def test_clarify_task_returns_required_keys():
    clarified = clarify_task("Summarize the input", "hello world")

    assert set(clarified) == {"goal", "constraints", "done_conditions"}
    assert clarified["goal"] == "Summarize the input"
    assert clarified["constraints"]
    assert clarified["done_conditions"]


def test_clarify_task_rejects_empty_task():
    try:
        clarify_task("   ")
    except ValueError as exc:
        assert "Task must not be empty" in str(exc)
    else:
        raise AssertionError("Expected ValueError")
