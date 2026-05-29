"""Tests for core.image_meta — stdlib-only image header parsing."""

import struct

import pytest

from core.image_meta import (
    PNG_SIGNATURE,
    JPEG_SOI,
    describe_image_for_planner,
    read_image_meta,
)


def _make_png_bytes(width, height):
    """Build a minimal PNG byte sequence with just the signature + IHDR."""
    ihdr_data = struct.pack(">II", width, height) + b"\x08\x02\x00\x00\x00"
    ihdr_chunk = (
        struct.pack(">I", len(ihdr_data))
        + b"IHDR"
        + ihdr_data
        + b"\x00\x00\x00\x00"  # fake CRC
    )
    return PNG_SIGNATURE + ihdr_chunk


def _make_jpeg_bytes(width, height, with_app0=True):
    """Build a minimal JPEG byte sequence: SOI, optional APP0, then SOF0."""
    parts = [JPEG_SOI]
    if with_app0:
        # APP0 segment: marker FF E0, length 16, "JFIF\0", version, units, x/y density, thumb 0x0
        app0_data = b"JFIF\x00\x01\x01\x00\x00\x01\x00\x01\x00\x00"
        parts.append(b"\xff\xe0" + struct.pack(">H", 2 + len(app0_data)) + app0_data)
    # SOF0: marker FF C0, length, precision 8, height, width, ncomp 3 + 3*3=9 bytes
    sof_data = b"\x08" + struct.pack(">HH", height, width) + b"\x03\x01\x22\x00\x02\x11\x01\x03\x11\x01"
    parts.append(b"\xff\xc0" + struct.pack(">H", 2 + len(sof_data)) + sof_data)
    parts.append(b"\xff\xd9")  # EOI
    return b"".join(parts)


def test_read_image_meta_parses_png_dimensions(tmp_path):
    path = tmp_path / "tiny.png"
    path.write_bytes(_make_png_bytes(120, 80))

    meta = read_image_meta(path)

    assert meta["format"] == "PNG"
    assert meta["width"] == 120
    assert meta["height"] == 80
    assert meta["mime_type"] == "image/png"
    assert meta["size_bytes"] == path.stat().st_size


def test_read_image_meta_parses_jpeg_dimensions(tmp_path):
    path = tmp_path / "tiny.jpg"
    path.write_bytes(_make_jpeg_bytes(640, 480))

    meta = read_image_meta(path)

    assert meta["format"] == "JPEG"
    assert meta["width"] == 640
    assert meta["height"] == 480
    assert meta["mime_type"] == "image/jpeg"


def test_read_image_meta_parses_jpeg_without_app0(tmp_path):
    """Some JPEGs start directly with SOF after SOI."""
    path = tmp_path / "no_app0.jpg"
    path.write_bytes(_make_jpeg_bytes(200, 100, with_app0=False))

    meta = read_image_meta(path)

    assert meta["format"] == "JPEG"
    assert meta["width"] == 200
    assert meta["height"] == 100


def test_read_image_meta_unknown_format(tmp_path):
    path = tmp_path / "weird.bin"
    path.write_bytes(b"NOT_AN_IMAGE_AT_ALL")

    meta = read_image_meta(path)

    assert meta["format"] == "unknown"
    assert meta["width"] is None
    assert meta["height"] is None
    assert meta["size_bytes"] == len(b"NOT_AN_IMAGE_AT_ALL")
    assert meta["mime_type"] == "application/octet-stream"


def test_describe_image_for_planner_includes_format_dims_and_mime():
    meta = {
        "format": "PNG",
        "width": 1024,
        "height": 768,
        "size_bytes": 5000,
        "mime_type": "image/png",
    }

    description = describe_image_for_planner(meta)

    assert "PNG" in description
    assert "1024×768px" in description
    assert "5000 bytes" in description
    assert "image/png" in description


def test_describe_image_for_planner_handles_missing_dims():
    meta = {
        "format": "unknown",
        "width": None,
        "height": None,
        "size_bytes": 42,
        "mime_type": "application/octet-stream",
    }

    description = describe_image_for_planner(meta)

    assert "unknown" in description
    assert "不明" in description
    assert "42 bytes" in description


def test_read_image_meta_missing_file_raises(tmp_path):
    path = tmp_path / "does_not_exist.png"
    with pytest.raises(FileNotFoundError):
        read_image_meta(path)
