"""CLI entrypoint for the local LLM task agent."""

import argparse
import json
import sys
from pathlib import Path
from pprint import pformat

from core.executor import execute_with_verification
from core.image_meta import describe_image_for_planner, read_image_meta
from core.output import write_output
from core.planner import NEEDS_CLARIFICATION, READY, plan_task
from core.prompt_builder import build_prompt
from core.transcript import TranscriptWriter


REQUIRED_CONFIG_KEYS = ("endpoint", "model", "timeout_sec", "stream")
DEFAULT_LOG_DIR = Path("logs/runs")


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
    _validate_planning_config(config)
    return config


def _validate_planning_config(config):
    planning = config.get("planning")
    if planning is None:
        return
    if not isinstance(planning, dict):
        raise ValueError("config.json planning must be an object")
    if "enabled" in planning and not isinstance(planning["enabled"], bool):
        raise ValueError("config.json planning.enabled must be a boolean")
    if "max_rounds" in planning:
        value = planning["max_rounds"]
        if not isinstance(value, int) or value <= 0:
            raise ValueError("config.json planning.max_rounds must be a positive integer")
    if "min_rounds" in planning:
        value = planning["min_rounds"]
        if not isinstance(value, int) or value <= 0:
            raise ValueError("config.json planning.min_rounds must be a positive integer")
    if "specialists" in planning:
        specialists = planning["specialists"]
        if not isinstance(specialists, list) or len(specialists) != 2:
            raise ValueError("config.json planning.specialists must contain exactly two items")


def read_optional_input(path):
    if path is None:
        return ""
    return Path(path).read_text(encoding="utf-8")


def parse_args(argv):
    parser = argparse.ArgumentParser(description="Run a local LLM task agent.")
    parser.add_argument("task", help="Task text to process")
    parser.add_argument("--input", dest="input_path", help="Optional UTF-8 input file")
    parser.add_argument(
        "--image",
        dest="image_path",
        help=(
            "Optional image file (PNG/JPEG). Planner だけ目隠しで、executor が画像を見て処理する。"
        ),
    )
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
    reporter = StepReporter(verbose=args.verbose, preview_limit=None)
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

    image_bytes = None
    image_meta = None
    planner_input_text = input_text
    input_kind = "text"
    if args.image_path:
        reporter.step("画像読み込み", f"path={args.image_path}")
        image_bytes = Path(args.image_path).read_bytes()
        image_meta = read_image_meta(args.image_path)
        image_description = describe_image_for_planner(image_meta)
        reporter.output(image_description)
        # planner には画像のメタ情報だけ渡す (本体は見せない)。
        # 既存の input_text があれば併記する。
        blocks = []
        if input_text:
            blocks.append("補助テキスト:\n" + input_text)
        blocks.append("画像メタ情報 (本体は executor のみが参照):\n" + image_description)
        planner_input_text = "\n\n".join(blocks)
        input_kind = "image"

    writer = TranscriptWriter.start(
        args.task,
        planner_input_text,
        config,
        log_dir=DEFAULT_LOG_DIR,
        input_kind=input_kind,
        input_meta=image_meta,
    )
    reporter.step("ログ出力先", str(writer.path))
    planner_cb = _fan_out(reporter.planner_event, writer.planner_event)
    executor_cb = _fan_out(reporter.executor_event, writer.executor_event)

    try:
        reporter.step("複数エージェント計画")
        planned = plan_with_clarification(
            args.task,
            planner_input_text,
            config,
            planner_cb,
            input_kind=input_kind,
        )
        reporter.output(planned)

        reporter.step("プロンプト生成")
        prompt = build_prompt(
            planned,
            input_text,
            image_bytes=image_bytes,
            image_meta=image_meta,
        )
        reporter.output(prompt)

        result = execute_with_verification(
            prompt,
            planned,
            config,
            progress_callback=executor_cb,
        )
        reporter.step("出力")
        reporter.output(result)
        write_output(result, args.output_path)
        writer.finalize(planned, result)
        return 0
    except Exception as exc:
        writer.finalize_error(exc)
        raise


def plan_with_clarification(
    task,
    input_text,
    config,
    progress_callback=None,
    max_cycles=3,
    *,
    input_kind="text",
):
    answers = []
    for _ in range(max_cycles + 1):
        planned = plan_task(
            task,
            input_text,
            config,
            clarification_answers=answers,
            progress_callback=progress_callback,
            input_kind=input_kind,
        )
        if planned["status"] == READY:
            return planned
        if planned["status"] != NEEDS_CLARIFICATION:
            raise RuntimeError(f"Unknown planning status: {planned['status']}")
        answer = ask_clarification_questions(planned["clarification_questions"])
        answers.append({"questions": planned["clarification_questions"], "answer": answer})
    raise RuntimeError("Clarification did not produce an executable plan")


def _fan_out(*subscribers):
    callbacks = [cb for cb in subscribers if cb is not None]

    def broadcast(event):
        for cb in callbacks:
            cb(event)

    return broadcast


def ask_clarification_questions(questions):
    if not sys.stdin.isatty():
        joined = "\n".join(f"- {question}" for question in questions)
        raise RuntimeError(f"Clarification required, but stdin is not interactive:\n{joined}")
    print("追加で確認したいことがあります。", file=sys.stderr)
    for index, question in enumerate(questions, start=1):
        print(f"{index}. {question}", file=sys.stderr)
    print("回答を入力してください。空行で終了します:", file=sys.stderr)
    lines = []
    while True:
        line = sys.stdin.readline()
        if line == "":
            break
        line = line.rstrip("\n")
        if not line:
            break
        lines.append(line)
    answer = "\n".join(lines).strip()
    if not answer:
        raise RuntimeError("Clarification answer must not be empty")
    return answer


class StepReporter:
    """Print planner discussion to stderr by default; verbose mode adds executor and step traces.

    既定では 3 人の発言（Leader オープニング / Builder / Critic / Leader 判定）が常に表示される。
    --verbose 時のみ、内部ステップやプロンプト/実行エージェント出力も表示する。
    """

    def __init__(self, verbose=False, preview_limit=None):
        self.verbose = verbose
        self.preview_limit = preview_limit

    # ---- 発言系（常時プリント） ----
    def speech(self, header, body):
        print("", file=sys.stderr)
        print(f"--- {header} ---", file=sys.stderr)
        print(self._render(body), file=sys.stderr)

    def divider(self, title, always=False):
        if not (always or self.verbose):
            return
        print("", file=sys.stderr)
        print("=" * 72, file=sys.stderr)
        print(f"[{title}]", file=sys.stderr)
        print("=" * 72, file=sys.stderr)

    # ---- verbose 系 ----
    def step(self, name, detail=""):
        if not self.verbose:
            return
        suffix = f" - {detail}" if detail else ""
        print(f"[step] {name}{suffix}", file=sys.stderr)

    def output(self, value):
        if not self.verbose:
            return
        print(self._render(value), file=sys.stderr)

    def executor_event(self, event):
        if not self.verbose:
            return
        if event["type"] == "attempt_start":
            self.step("実行エージェント入力", f"attempt={event['attempt']}")
            self.output(event["prompt"])
        elif event["type"] == "attempt_result":
            self.step(
                "実行エージェント出力",
                f"attempt={event['attempt']} status={event['status']} reason={event['reason']}",
            )
            self.output(event["output"] or "(empty output)")

    def planner_event(self, event):
        event_type = event.get("type")
        if event_type == "planner_round_start":
            self.divider(
                f"Planning round {event['round']} / {event['max_rounds']}", always=True
            )
            return
        if event_type == "planner_leader_opening":
            self.divider("Planning round 0 (Leader opening)", always=True)
            body_lines = []
            if event.get("interpretation"):
                body_lines.append(f"INTERPRETATION:\n{event['interpretation']}")
            if event.get("approach"):
                body_lines.append(f"APPROACH:\n{event['approach']}")
            key_points = event.get("key_points") or []
            if key_points:
                body_lines.append(
                    "KEY_POINTS:\n" + "\n".join(f"- {kp}" for kp in key_points)
                )
            decision = event.get("decision")
            if decision:
                body_lines.append(f"DECISION: {decision}")
            clarifications = event.get("clarification_questions") or []
            if clarifications:
                body_lines.append(
                    "CLARIFICATION_QUESTIONS:\n"
                    + "\n".join(f"- {q}" for q in clarifications)
                )
            body = "\n\n".join(body_lines) if body_lines else (event.get("raw_output") or "")
            header = f"Round 0 / リーダー (model={event.get('model', '(unknown)')})"
            self.speech(header, body)
            return
        if event_type == "planner_specialist":
            header = (
                f"Round {event['round']} / {event['name']} "
                f"(model={event.get('model', '(unknown)')})"
            )
            self.speech(header, event.get("output") or "")
            return
        if event_type == "planner_leader":
            header = (
                f"Round {event['round']} / リーダー "
                f"(model={event.get('model', '(unknown)')})"
            )
            body_lines = []
            if event.get("opinion_text"):
                body_lines.append(f"OPINION:\n{event['opinion_text']}")
            body_lines.append(f"DECISION: {event.get('decision', '(unknown)')}")
            agenda = event.get("next_round_agenda") or []
            if agenda:
                body_lines.append(
                    "NEXT_AGENDA:\n" + "\n".join(f"- {item}" for item in agenda)
                )
            if event.get("notes"):
                body_lines.append(f"NOTES:\n{event['notes']}")
            self.speech(header, "\n\n".join(body_lines))
            return

    def _render(self, value):
        if isinstance(value, str):
            text = value
        else:
            text = pformat(value, width=88, sort_dicts=False)
        if self.preview_limit is None or len(text) <= self.preview_limit:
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
