"""Prompt construction for planned tasks.

テキスト入力時: 単一文字列を返す（既存挙動）。
画像入力時: OpenAI 互換のマルチモーダル content (list[dict]) を返す。
    [{"type": "text", "text": ...}, {"type": "image_url", "image_url": {"url": "data:..."}}]
"""

import base64


DEFAULT_SYSTEM_PROMPT = (
    "あなたはローカルのタスク処理エージェントです。"
    "ユーザーのタスクと入力に厳密に従って、最終成果物をそのまま出力してください。"
)

_FINAL_RULES = [
    "",
    "Final response rules:",
    "- Produce only the final answer for the user.",
    "- Never return an empty response.",
    "- Start the answer immediately with the requested result.",
    "- Do not include planning notes, agent names, or chain-of-thought tags.",
]


def build_prompt(planned_task, input_text="", *, image_bytes=None, image_meta=None):
    """Build the execution prompt for the local LLM.

    Returns:
        str  -- 通常のテキスト入力時
        list -- 画像が与えられたとき (OpenAI 互換マルチモーダル content)
    """
    goal = planned_task["goal"]
    system_prompt = planned_task.get("system_prompt") or DEFAULT_SYSTEM_PROMPT

    text_parts = [system_prompt, "", "Task:", goal]
    if input_text:
        text_parts.extend(["", "Input text:", input_text])
    if image_bytes is not None:
        text_parts.extend(["", "Input image: (添付の画像を参照してください)"])
    text_parts.extend(_FINAL_RULES)
    text = "\n".join(text_parts)

    if image_bytes is None:
        return text

    mime = (image_meta or {}).get("mime_type") or "image/png"
    encoded = base64.b64encode(image_bytes).decode("ascii")
    data_url = f"data:{mime};base64,{encoded}"
    return [
        {"type": "text", "text": text},
        {"type": "image_url", "image_url": {"url": data_url}},
    ]
