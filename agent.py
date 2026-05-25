"""CLI entrypoint for the local LLM task agent."""

import argparse
import json
import sys
from pathlib import Path
from pprint import pformat

from core.clarifier import clarify_task
from core.executor import execute_with_verification
from core.output import write_output
from core.prompt_builder import build_prompt


REQUIRED_CONFIG_KEYS = ("endpoint", "model", "timeout_sec", "stream")


def load_config(path):
    config_path = Path(path)
    if not config_path.exists():
        raise FileNotFoundError(f"Config file not found: {config_path}")

    try:
        config = json.loads(config_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ValueError(f"Invalid JSON in config file: {config_path}") from exc

    missing = [key for key in REQUIRED_CONFIG_KEYS if key not in config]
    if missing:
        raise ValueError(f"Config file is missing required keys: {', '.join(missing)}")
    if config["stream"] is not False:
        raise ValueError("config.json must set stream to false")
    if not isinstance(config["timeout_sec"], (int, float)) or config["timeout_sec"] <= 0:
        raise ValueError("config.json timeout_sec must be a positive number")
    return config


def read_optional_input(path):
    if path is None:
        return ""
    return Path(path).read_text(encoding="utf-8")


def parse_args(argv):
    parser = argparse.ArgumentParser(description="Run a local LLM task agent.")
    parser.add_argument("task", help="Task text to process")
    parser.add_argument("--input", dest="input_path", help="Optional UTF-8 input file")
    parser.add_argument("--output", dest="output_path", help="Optional UTF-8 output file")
    parser.add_argument("--config", default="config.json", help="Path to config.json")
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Show each processing step and intermediate output on stderr",
    )
    return parser.parse_args(argv)


def run(argv):
    args = parse_args(argv)
    reporter = StepReporter(enabled=args.verbose)
    reporter.step("設定読み込み", f"path={args.config}")
    config = load_config(args.config)
    reporter.output(
        {
            "endpoint": config["endpoint"],
            "model": config["model"],
            "timeout_sec": config["timeout_sec"],
            "stream": config["stream"],
        }
    )

    reporter.step("入力読み込み", f"path={args.input_path or '(なし)'}")
    input_text = read_optional_input(args.input_path)
    reporter.output(input_text or "(入力ファイルなし)")

    reporter.step("タスク明確化")
    clarified = clarify_task(args.task, input_text)
    reporter.output(clarified)

    reporter.step("プロンプト生成")
    prompt = build_prompt(clarified, input_text)
    reporter.output(prompt)

    result = execute_with_verification(
        prompt,
        clarified,
        config,
        progress_callback=reporter.executor_event,
    )
    reporter.step("出力")
    reporter.output(result)
    write_output(result, args.output_path)
    return 0


class StepReporter:
    """Writes human-readable progress details to stderr when enabled."""

    def __init__(self, enabled=False, preview_limit=800):
        self.enabled = enabled
        self.preview_limit = preview_limit

    def step(self, name, detail=""):
        if not self.enabled:
            return
        suffix = f" - {detail}" if detail else ""
        print(f"[step] {name}{suffix}", file=sys.stderr)

    def output(self, value):
        if not self.enabled:
            return
        print(self._preview(value), file=sys.stderr)

    def executor_event(self, event):
        if not self.enabled:
            return
        if event["type"] == "attempt_start":
            self.step("LLM実行", f"attempt={event['attempt']}")
            self.output(event["prompt"])
        elif event["type"] == "attempt_result":
            self.step(
                "自己検証",
                f"attempt={event['attempt']} status={event['status']} reason={event['reason']}",
            )
            self.output(event["output"])

    def _preview(self, value):
        if isinstance(value, str):
            text = value
        else:
            text = pformat(value, width=88, sort_dicts=False)
        if len(text) <= self.preview_limit:
            return text
        return f"{text[:self.preview_limit]}... (truncated, {len(text)} chars)"


def main():
    try:
        return run(sys.argv[1:])
    except Exception as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
