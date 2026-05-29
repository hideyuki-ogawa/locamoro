import base64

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


def test_build_prompt_returns_multimodal_list_when_image_provided():
    image_bytes = b"\x89PNG\r\n\x1a\nfake-png-bytes"
    image_meta = {"format": "PNG", "mime_type": "image/png"}

    prompt = build_prompt(
        {"goal": "この画像を説明して", "system_prompt": "あなたは画像解説者です。"},
        input_text="",
        image_bytes=image_bytes,
        image_meta=image_meta,
    )

    assert isinstance(prompt, list)
    assert len(prompt) == 2
    text_part, image_part = prompt
    assert text_part["type"] == "text"
    assert "あなたは画像解説者です。" in text_part["text"]
    assert "この画像を説明して" in text_part["text"]
    assert "Input image:" in text_part["text"]
    assert "Produce only the final answer" in text_part["text"]

    assert image_part["type"] == "image_url"
    expected_b64 = base64.b64encode(image_bytes).decode("ascii")
    assert image_part["image_url"]["url"] == f"data:image/png;base64,{expected_b64}"


def test_build_prompt_image_defaults_to_png_mime_when_meta_missing():
    prompt = build_prompt(
        {"goal": "describe", "system_prompt": "sys"},
        image_bytes=b"abc",
    )

    assert isinstance(prompt, list)
    assert prompt[1]["image_url"]["url"].startswith("data:image/png;base64,")


def test_build_prompt_image_with_text_input_includes_both():
    prompt = build_prompt(
        {"goal": "G", "system_prompt": "S"},
        input_text="ヒント: 領収書です",
        image_bytes=b"x",
        image_meta={"mime_type": "image/jpeg"},
    )

    assert isinstance(prompt, list)
    assert "ヒント: 領収書です" in prompt[0]["text"]
    assert prompt[1]["image_url"]["url"].startswith("data:image/jpeg;base64,")
