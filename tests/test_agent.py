import json

import pytest

from agent import load_config


def test_load_config_accepts_expected_shape(tmp_path):
    config_path = tmp_path / "config.json"
    config_path.write_text(
        json.dumps(
            {
                "endpoint": "http://localhost:13305/v1/chat/completions",
                "model": "Gemma-4-E2B-it-GGUF",
                "timeout_sec": 30,
                "stream": False,
            }
        ),
        encoding="utf-8",
    )

    config = load_config(config_path)

    assert config["model"] == "Gemma-4-E2B-it-GGUF"


def test_load_config_rejects_streaming(tmp_path):
    config_path = tmp_path / "config.json"
    config_path.write_text(
        json.dumps(
            {
                "endpoint": "http://localhost:13305/v1/chat/completions",
                "model": "Gemma-4-E2B-it-GGUF",
                "timeout_sec": 30,
                "stream": True,
            }
        ),
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="stream to false"):
        load_config(config_path)
