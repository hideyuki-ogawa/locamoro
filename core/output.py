"""Output helpers."""

import sys
from pathlib import Path


def write_output(text, output_path=None):
    """Write text to a UTF-8 file or stdout."""
    if output_path:
        Path(output_path).write_text(text, encoding="utf-8")
        return
    sys.stdout.write(text)
    if text and not text.endswith("\n"):
        sys.stdout.write("\n")
