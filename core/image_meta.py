"""Stdlib-only image metadata extraction for blind planner consumption.

planner は画像の中身を見ない設計 (input_kind="image" の "妄想モード")。
ここでは画像ヘッダから format / width / height / size_bytes / mime_type だけを
取り出し、テキストとして planner に渡すための道具を提供する。

サポート: PNG / JPEG。それ以外は format="unknown" で width/height は None。
"""

import struct
from pathlib import Path


PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"
JPEG_SOI = b"\xff\xd8"

# JPEG Start-Of-Frame markers (baseline / progressive / etc.)
# 0xC4 (DHT) / 0xC8 (JPG reserved) / 0xCC (DAC) は除外。
_SOF_MARKERS = set(range(0xC0, 0xD0)) - {0xC4, 0xC8, 0xCC}


def read_image_meta(path):
    """Read minimal metadata from an image file.

    Returns a dict with keys:
        format     -- "PNG" | "JPEG" | "unknown"
        width      -- int | None
        height     -- int | None
        size_bytes -- int
        mime_type  -- str
    """
    file_path = Path(path)
    data = file_path.read_bytes()
    size_bytes = len(data)

    if data.startswith(PNG_SIGNATURE):
        return _parse_png(data, size_bytes)
    if data.startswith(JPEG_SOI):
        return _parse_jpeg(data, size_bytes)
    return {
        "format": "unknown",
        "width": None,
        "height": None,
        "size_bytes": size_bytes,
        "mime_type": "application/octet-stream",
    }


def describe_image_for_planner(meta):
    """Render an image meta dict as a short Japanese description for the planner."""
    lines = [f"- フォーマット: {meta.get('format', 'unknown')}"]
    width, height = meta.get("width"), meta.get("height")
    if width and height:
        lines.append(f"- 寸法: {width}×{height}px")
    else:
        lines.append("- 寸法: 不明")
    lines.append(f"- サイズ: {meta.get('size_bytes', 0)} bytes")
    lines.append(f"- MIME: {meta.get('mime_type', 'application/octet-stream')}")
    return "\n".join(lines)


def _parse_png(data, size_bytes):
    # 8-byte signature + 4-byte chunk length + 4-byte 'IHDR' = bytes 0..15
    # IHDR data starts at byte 16: width(4), height(4)
    if len(data) < 24:
        return _unknown_with_format("PNG", size_bytes, "image/png")
    width, height = struct.unpack(">II", data[16:24])
    return {
        "format": "PNG",
        "width": width,
        "height": height,
        "size_bytes": size_bytes,
        "mime_type": "image/png",
    }


def _parse_jpeg(data, size_bytes):
    n = len(data)
    i = 2  # skip SOI
    while i < n - 1:
        if data[i] != 0xFF:
            i += 1
            continue
        # Skip fill bytes (multiple 0xFF in a row)
        while i < n and data[i] == 0xFF:
            i += 1
        if i >= n:
            break
        marker = data[i]
        i += 1
        # Standalone markers without length
        if marker in (0x00, 0xD0, 0xD1, 0xD2, 0xD3, 0xD4, 0xD5, 0xD6, 0xD7, 0xD8, 0xD9):
            continue
        # Read segment length (includes the 2 length bytes themselves)
        if i + 2 > n:
            break
        seg_len = struct.unpack(">H", data[i : i + 2])[0]
        if seg_len < 2:
            break
        if marker in _SOF_MARKERS:
            # SOF segment payload: precision(1) height(2) width(2) ...
            if i + 7 > n:
                break
            height, width = struct.unpack(">HH", data[i + 3 : i + 7])
            return {
                "format": "JPEG",
                "width": width,
                "height": height,
                "size_bytes": size_bytes,
                "mime_type": "image/jpeg",
            }
        i += seg_len
    return _unknown_with_format("JPEG", size_bytes, "image/jpeg")


def _unknown_with_format(fmt, size_bytes, mime):
    return {
        "format": fmt,
        "width": None,
        "height": None,
        "size_bytes": size_bytes,
        "mime_type": mime,
    }
