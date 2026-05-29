"""Per-run transcript writer that records planner discussion and executor output as JSON.

Schema v2 (20260527):
- rounds[0] は Leader のオープニング (round 0)。`leader_opening` を持つ。
- rounds[1..] は通常ラウンド。`specialists` と `leader` を持つ。
- leader は opinion_text / decision / next_round_agenda / notes / raw_output / prompt / model を保持。
- 旧 schema v1 にあった repair / fallback_used / parsed_plan は廃止。
- system_prompt_evolution は builder_draft_evolution に改称し、Builder の DRAFT 遷移を残す。
"""

import json
import uuid
from datetime import datetime, timezone
from pathlib import Path


SCHEMA_VERSION = 2
MAX_INPUT_PREVIEW_CHARS = 4000


class TranscriptWriter:
    """Collect planner and executor events for a single run and write one JSON file."""

    def __init__(self, run_id, log_dir, task, input_text, config, input_kind="text", input_meta=None):
        self.run_id = run_id
        self.log_dir = Path(log_dir)
        self.path = self.log_dir / f"{run_id}.json"
        self.started_at = _now_iso()
        self.task = task
        self.input_text = input_text or ""
        self.input_kind = input_kind
        self.input_meta = input_meta  # 画像メタ等。バイナリ本体は含めない。
        self.config_snapshot = _snapshot_config(config)

        self._rounds = {}
        self._round_order = []
        self._executor_attempts = []
        self._final_output = None
        self._final_plan = None
        self._error = None
        self._finished = False

    @classmethod
    def start(cls, task, input_text, config, log_dir, input_kind="text", input_meta=None):
        run_id = _make_run_id()
        writer = cls(run_id, log_dir, task, input_text, config, input_kind=input_kind, input_meta=input_meta)
        writer.log_dir.mkdir(parents=True, exist_ok=True)
        return writer

    def planner_event(self, event):
        event_type = event.get("type")
        round_number = event.get("round")

        if event_type == "planner_leader_opening":
            record = self._ensure_round(0, started=True)
            record["leader_opening"] = {
                "model": event.get("model"),
                "prompt": event.get("prompt"),
                "raw_output": event.get("raw_output"),
                "interpretation": event.get("interpretation"),
                "approach": event.get("approach"),
                "key_points": event.get("key_points") or [],
                "decision": event.get("decision"),
                "clarification_questions": event.get("clarification_questions") or [],
                "finish_reason": event.get("finish_reason"),
                "usage": event.get("usage"),
                "raw_response": event.get("raw_response"),
            }
            record["finished_at"] = _now_iso()
            return

        if event_type == "planner_round_start":
            self._ensure_round(round_number, started=True)
            return
        if round_number is None:
            return
        record = self._ensure_round(round_number)

        if event_type == "planner_specialist":
            record["specialists"].append(
                {
                    "name": event.get("name"),
                    "role_style": event.get("role_style"),
                    "model": event.get("model"),
                    "prompt": event.get("prompt"),
                    "raw_output": event.get("output"),
                    "finish_reason": event.get("finish_reason"),
                    "usage": event.get("usage"),
                    "raw_response": event.get("raw_response"),
                }
            )
        elif event_type == "planner_leader":
            leader = record["leader"]
            leader["model"] = event.get("model")
            leader["prompt"] = event.get("prompt")
            leader["raw_output"] = event.get("raw_output")
            leader["opinion_text"] = event.get("opinion_text")
            leader["decision"] = event.get("decision")
            leader["next_round_agenda"] = event.get("next_round_agenda") or []
            leader["notes"] = event.get("notes")
            leader["finish_reason"] = event.get("finish_reason")
            leader["usage"] = event.get("usage")
            leader["raw_response"] = event.get("raw_response")
            leader["retry"] = event.get("retry")
            draft = _extract_builder_draft_from_specialists(record.get("specialists", []))
            if draft:
                record["builder_draft_after"] = draft
            record["finished_at"] = _now_iso()

    def executor_event(self, event):
        event_type = event.get("type")
        attempt = event.get("attempt")
        if event_type == "attempt_start":
            self._executor_attempts.append(
                {
                    "attempt": attempt,
                    "prompt": event.get("prompt"),
                    "started_at": _now_iso(),
                }
            )
        elif event_type == "attempt_result":
            current = self._current_attempt(attempt)
            current["status"] = event.get("status")
            current["reason"] = event.get("reason")
            current["output"] = event.get("output")
            current["finish_reason"] = event.get("finish_reason")
            current["usage"] = event.get("usage")
            current["raw_response"] = event.get("raw_response")
            current["finished_at"] = _now_iso()

    def finalize(self, final_plan, final_output):
        self._final_plan = final_plan
        self._final_output = final_output
        self._write()

    def finalize_error(self, error):
        self._error = repr(error)
        self._write()

    def _ensure_round(self, round_number, started=False):
        if round_number not in self._rounds:
            if round_number == 0:
                self._rounds[round_number] = {
                    "round": 0,
                    "started_at": _now_iso() if started else None,
                    "finished_at": None,
                    "leader_opening": None,
                }
            else:
                self._rounds[round_number] = {
                    "round": round_number,
                    "started_at": _now_iso() if started else None,
                    "finished_at": None,
                    "builder_draft_before": self._previous_builder_draft(),
                    "specialists": [],
                    "leader": {
                        "model": None,
                        "prompt": None,
                        "raw_output": None,
                        "opinion_text": None,
                        "decision": None,
                        "next_round_agenda": [],
                        "notes": None,
                        "finish_reason": None,
                        "usage": None,
                        "raw_response": None,
                        "retry": None,
                    },
                    "builder_draft_after": None,
                }
            self._round_order.append(round_number)
        elif started and self._rounds[round_number]["started_at"] is None:
            self._rounds[round_number]["started_at"] = _now_iso()
        return self._rounds[round_number]

    def _previous_builder_draft(self):
        for round_number in reversed(self._round_order):
            if round_number == 0:
                continue
            draft = self._rounds[round_number].get("builder_draft_after")
            if draft:
                return draft
        return None

    def _current_attempt(self, attempt):
        if self._executor_attempts and self._executor_attempts[-1].get("attempt") == attempt:
            return self._executor_attempts[-1]
        record = {"attempt": attempt}
        self._executor_attempts.append(record)
        return record

    def _write(self):
        if self._finished:
            return
        self._finished = True
        # Builder draft の遷移をラウンドごとに抽出
        for round_number in self._round_order:
            if round_number == 0:
                continue
            record = self._rounds[round_number]
            draft = _extract_builder_draft_from_specialists(record.get("specialists", []))
            if draft:
                record["builder_draft_after"] = draft
        rounds = [self._rounds[number] for number in self._round_order]
        evolution = [
            {"round": item["round"], "text": item["builder_draft_after"]}
            for item in rounds
            if item.get("round", 0) != 0 and item.get("builder_draft_after")
        ]
        document = {
            "run_id": self.run_id,
            "schema_version": SCHEMA_VERSION,
            "task": self.task,
            "input_kind": self.input_kind,
            "input_meta": self.input_meta,
            "input_text_preview": self.input_text[:MAX_INPUT_PREVIEW_CHARS],
            "input_text_chars": len(self.input_text),
            "input_text_truncated": len(self.input_text) > MAX_INPUT_PREVIEW_CHARS,
            "config_snapshot": self.config_snapshot,
            "started_at": self.started_at,
            "finished_at": _now_iso(),
            "final_status": self._derive_final_status(),
            "goal": self._derive_goal(),
            "builder_draft_evolution": evolution,
            "rounds": rounds,
            "executor": {
                "attempts": self._executor_attempts,
                "final_output": self._final_output,
            },
            "error": self._error,
        }
        self.path.write_text(json.dumps(document, ensure_ascii=False, indent=2), encoding="utf-8")

    def _derive_final_status(self):
        if self._error:
            return "failed"
        if self._final_plan and isinstance(self._final_plan, dict):
            status = self._final_plan.get("status")
            if status:
                return status
        for round_number in reversed(self._round_order):
            if round_number == 0:
                continue
            decision = self._rounds[round_number]["leader"].get("decision")
            if decision:
                return decision
        return "unknown"

    def _derive_goal(self):
        if self._final_plan and isinstance(self._final_plan, dict):
            goal = self._final_plan.get("goal")
            if goal:
                return goal
        return None


def _extract_builder_draft_from_specialists(specialists):
    for entry in specialists:
        if entry.get("role_style") != "builder":
            continue
        text = entry.get("raw_output") or ""
        lines = text.splitlines()
        draft_lines = []
        in_draft = False
        for line in lines:
            stripped = line.strip()
            if not in_draft:
                if stripped.upper().startswith("DRAFT"):
                    in_draft = True
                continue
            if stripped.upper().startswith(("CHANGES:", "REASONING:", "OPEN:")):
                break
            draft_lines.append(line)
        draft = "\n".join(draft_lines).strip()
        if draft:
            return draft
    return None


def _snapshot_config(config):
    planning = config.get("planning") or {}
    return {
        "endpoint": config.get("endpoint"),
        "model": config.get("model"),
        "leader_model": planning.get("leader_model", config.get("model")),
        "specialist_model": planning.get("specialist_model", config.get("model")),
        "max_rounds": planning.get("max_rounds"),
        "min_rounds": planning.get("min_rounds"),
        "planning_enabled": planning.get("enabled", True) if planning else True,
    }


def _make_run_id():
    timestamp = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H-%M-%SZ")
    return f"{timestamp}_{uuid.uuid4().hex[:8]}"


def _now_iso():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")
