"""Multi-agent planning before final task execution.

設計（20260527 改修）:
- LLM 間の通信は素テキストの議事録に統一する。JSON は記録装置として transcript 側にだけ残す。
- 議論のオープナーは Leader (Round 0)。input_text を参照するのはここだけ。
- Round 1〜N は Builder → Critic → Leader の順で発言。
- system_prompt の本文は Builder の最終 DRAFT を抽出してそのまま採用する。Leader は本文を書き換えない。
- Leader の Round 1〜N 出力はセクション形式（OPINION / DECISION / NEXT_AGENDA / NOTES）。
"""

import re

from core.executor import call_chat_completion


DEFAULT_MAX_ROUNDS = 10
DEFAULT_MIN_ROUNDS = 2
MAX_PLANNING_INPUT_CHARS = 4000
MAX_SYSTEM_PROMPT_CHARS = 1200
MAX_NOTES_CHARS = 400
MAX_OPINION_CHARS = 1200
DEFAULT_MAX_TOKENS = {
    "builder": 2500,
    "critic": 1500,
    "leader": 2000,
    "leader_opening": 1500,
}
DEFAULT_TIMEOUT_SEC = {
    "builder": 120,
    "critic": 120,
    "leader": 180,
    "leader_opening": 180,
}
READY = "ready"
NEEDS_CLARIFICATION = "needs_clarification"
CONTINUE = "continue"
ALLOWED_DECISIONS = (READY, CONTINUE, NEEDS_CLARIFICATION)


class PlanningError(RuntimeError):
    """Raised when multi-agent planning cannot produce a valid plan."""


def plan_task(
    task,
    input_text,
    config,
    clarification_answers=None,
    progress_callback=None,
    *,
    input_kind="text",
):
    """Run a leader plus builder/critic planning discussion for a task.

    input_kind:
        "text"  -- 入力はテキスト。input_text をそのまま参照する。
        "image" -- 入力は画像。planner は中身を見ず、メタ情報だけを見て
                   "もし X なら / もし Y なら" の場合分けで system_prompt を組む
                   (= 「妄想モード」)。input_text には画像メタの説明を入れる。
    """
    normalized_task = (task or "").strip()
    if not normalized_task:
        raise ValueError("Task must not be empty")
    if input_kind not in ("text", "image"):
        raise ValueError(f"Unsupported input_kind: {input_kind!r}")

    planning_config = _resolve_planning_config(config)
    if not planning_config["enabled"]:
        return _basic_plan(normalized_task)

    context = {
        "task": normalized_task,
        "input_text": _limit_text(input_text or "", MAX_PLANNING_INPUT_CHARS),
        "input_kind": input_kind,
        "clarification_answers": clarification_answers or [],
    }
    discussion = []
    latest_builder_draft = None
    latest_decision = {
        "decision": CONTINUE,
        "opinion_text": "",
        "next_round_agenda": [],
        "notes": "",
        "clarification_questions": [],
    }

    opening = _run_leader_opening(
        context, planning_config, config, progress_callback
    )
    discussion.append({"round": 0, "leader_opening": opening})
    if opening["decision"] == NEEDS_CLARIFICATION and opening["clarification_questions"]:
        return _build_clarification_plan(normalized_task, opening)

    for round_number in range(1, planning_config["max_rounds"] + 1):
        _report(
            progress_callback,
            {
                "type": "planner_round_start",
                "round": round_number,
                "max_rounds": planning_config["max_rounds"],
            },
        )
        specialist_outputs = []
        current_round_builder = None
        for specialist in planning_config["specialists"]:
            prompt = _build_specialist_prompt(
                specialist,
                context,
                discussion,
                round_number,
                current_round_builder=current_round_builder,
            )
            style = specialist.get("style")
            response = call_chat_completion(
                prompt,
                _role_config(
                    config,
                    specialist["model"],
                    max_tokens=planning_config["max_tokens"].get(
                        style, DEFAULT_MAX_TOKENS.get(style)
                    ),
                    timeout_sec=planning_config["timeout_sec"].get(
                        style, DEFAULT_TIMEOUT_SEC.get(style)
                    ),
                ),
            )
            output = response["content"]
            specialist_outputs.append(
                {
                    "name": specialist["name"],
                    "style": specialist.get("style"),
                    "focus": specialist["focus"],
                    "output": output,
                    "finish_reason": response.get("finish_reason"),
                    "usage": response.get("usage"),
                    "raw_response": response.get("raw_response"),
                }
            )
            if specialist.get("style") == "builder":
                current_round_builder = output
                extracted = _extract_builder_draft(output)
                if extracted:
                    latest_builder_draft = extracted
            _report(
                progress_callback,
                {
                    "type": "planner_specialist",
                    "round": round_number,
                    "name": specialist["name"],
                    "role_style": specialist.get("style"),
                    "model": specialist["model"],
                    "prompt": prompt,
                    "output": output,
                    "finish_reason": response.get("finish_reason"),
                    "usage": response.get("usage"),
                    "raw_response": response.get("raw_response"),
                },
            )

        leader_prompt = _build_leader_prompt(
            context,
            discussion,
            specialist_outputs,
            round_number,
            planning_config["min_rounds"],
            planning_config["max_rounds"],
        )
        leader_response = call_chat_completion(
            leader_prompt,
            _role_config(
                config,
                planning_config["leader_model"],
                max_tokens=planning_config["max_tokens"].get(
                    "leader", DEFAULT_MAX_TOKENS["leader"]
                ),
                timeout_sec=planning_config["timeout_sec"].get(
                    "leader", DEFAULT_TIMEOUT_SEC["leader"]
                ),
            ),
        )
        leader_output = leader_response["content"]
        leader_meta = {
            "finish_reason": leader_response.get("finish_reason"),
            "usage": leader_response.get("usage"),
            "raw_response": leader_response.get("raw_response"),
        }
        leader_retry_record = None
        parsed = _parse_leader_sections(leader_output)
        if parsed["decision"] is None:
            retry_prompt = _build_leader_retry_prompt(leader_prompt, leader_output)
            retry_response = call_chat_completion(
                retry_prompt,
                _role_config(
                    config,
                    planning_config["leader_model"],
                    max_tokens=planning_config["max_tokens"].get(
                        "leader", DEFAULT_MAX_TOKENS["leader"]
                    ),
                    timeout_sec=planning_config["timeout_sec"].get(
                        "leader", DEFAULT_TIMEOUT_SEC["leader"]
                    ),
                ),
            )
            leader_output_retry = retry_response["content"]
            leader_retry_record = {
                "prompt": retry_prompt,
                "raw_output": leader_output_retry,
                "finish_reason": retry_response.get("finish_reason"),
                "usage": retry_response.get("usage"),
                "raw_response": retry_response.get("raw_response"),
            }
            parsed_retry = _parse_leader_sections(leader_output_retry)
            if parsed_retry["decision"] is not None:
                # 採用するのは retry のほうだが、元の出力もログに残す
                leader_retry_record["adopted"] = True
                leader_output = leader_output_retry
                leader_meta = {
                    "finish_reason": retry_response.get("finish_reason"),
                    "usage": retry_response.get("usage"),
                    "raw_response": retry_response.get("raw_response"),
                }
                parsed = parsed_retry
            else:
                leader_retry_record["adopted"] = False
                parsed["decision"] = CONTINUE
                parsed["notes"] = (
                    parsed["notes"] or "Leader response did not include DECISION; defaulted to continue."
                )

        latest_decision = parsed
        discussion.append(
            {
                "round": round_number,
                "specialists": specialist_outputs,
                "leader": {
                    "model": planning_config["leader_model"],
                    "prompt": leader_prompt,
                    "raw_output": leader_output,
                    "opinion_text": parsed["opinion_text"],
                    "decision": parsed["decision"],
                    "next_round_agenda": parsed["next_round_agenda"],
                    "notes": parsed["notes"],
                    "clarification_questions": parsed["clarification_questions"],
                    "finish_reason": leader_meta["finish_reason"],
                    "usage": leader_meta["usage"],
                    "raw_response": leader_meta["raw_response"],
                    "retry": leader_retry_record,
                },
            }
        )
        _report(
            progress_callback,
            {
                "type": "planner_leader",
                "round": round_number,
                "model": planning_config["leader_model"],
                "prompt": leader_prompt,
                "raw_output": leader_output,
                "opinion_text": parsed["opinion_text"],
                "decision": parsed["decision"],
                "next_round_agenda": parsed["next_round_agenda"],
                "notes": parsed["notes"],
                "finish_reason": leader_meta["finish_reason"],
                "usage": leader_meta["usage"],
                "raw_response": leader_meta["raw_response"],
                "retry": leader_retry_record,
            },
        )

        if parsed["decision"] == NEEDS_CLARIFICATION and parsed["clarification_questions"]:
            return _build_clarification_plan_from_decision(
                normalized_task, opening, parsed
            )
        if parsed["decision"] == READY:
            if round_number < planning_config["min_rounds"]:
                # min_rounds 未達なら継続させる
                continue
            return _build_ready_plan(
                normalized_task, opening, parsed, latest_builder_draft
            )

    # max_rounds 到達。最後の判定が clarification なら clarification、それ以外は ready 化する
    if (
        latest_decision["decision"] == NEEDS_CLARIFICATION
        and latest_decision["clarification_questions"]
    ):
        return _build_clarification_plan_from_decision(
            normalized_task, opening, latest_decision
        )
    if not latest_builder_draft:
        raise PlanningError("Planning ended without any Builder draft to use as system_prompt")
    forced = dict(latest_decision)
    forced["decision"] = READY
    forced["notes"] = (
        latest_decision["notes"]
        or "Reached the round limit and adopted the latest Builder draft."
    )
    return _build_ready_plan(normalized_task, opening, forced, latest_builder_draft)


# ---------------------------------------------------------------------------
# Round 0: Leader opening
# ---------------------------------------------------------------------------


def _run_leader_opening(context, planning_config, config, progress_callback):
    prompt = _build_leader_opening_prompt(context)
    response = call_chat_completion(
        prompt,
        _role_config(
            config,
            planning_config["leader_model"],
            max_tokens=planning_config["max_tokens"].get(
                "leader_opening", DEFAULT_MAX_TOKENS["leader_opening"]
            ),
            timeout_sec=planning_config["timeout_sec"].get(
                "leader_opening", DEFAULT_TIMEOUT_SEC["leader_opening"]
            ),
        ),
    )
    output = response["content"]
    parsed = _parse_leader_opening(output)
    record = {
        "model": planning_config["leader_model"],
        "prompt": prompt,
        "raw_output": output,
        "interpretation": parsed["interpretation"],
        "approach": parsed["approach"],
        "key_points": parsed["key_points"],
        "decision": parsed["decision"],
        "clarification_questions": parsed["clarification_questions"],
        "finish_reason": response.get("finish_reason"),
        "usage": response.get("usage"),
        "raw_response": response.get("raw_response"),
    }
    _report(
        progress_callback,
        {
            "type": "planner_leader_opening",
            "round": 0,
            "model": planning_config["leader_model"],
            "prompt": prompt,
            "raw_output": output,
            "interpretation": parsed["interpretation"],
            "approach": parsed["approach"],
            "key_points": parsed["key_points"],
            "decision": parsed["decision"],
            "clarification_questions": parsed["clarification_questions"],
            "finish_reason": response.get("finish_reason"),
            "usage": response.get("usage"),
            "raw_response": response.get("raw_response"),
        },
    )
    return record


def _build_leader_opening_prompt(context):
    sections = [
        "あなたはローカルマルチエージェント計画会議のリーダーです。",
        "あなたの役目は、会議の冒頭でゴールを解釈し、組み立て役・検証役に方針と論点を提示することです。",
        "あとから組み立て役(Builder)が system_prompt のドラフトを書き、検証役(Critic)が叩き、",
        "あなた(Leader)が判定する流れになります。今はその前段の議論オープナーです。",
        "",
        "ルール:",
        "- 出力は素のテキスト。JSON や Markdown コードブロックは使わない。",
        "- 必ず以下のセクション見出しを順に書いてください: INTERPRETATION: / APPROACH: / KEY_POINTS: / DECISION:",
        "- ゴール自体がユーザー入力から不明確なときに限り DECISION: needs_clarification とし、CLARIFICATION_QUESTIONS: を続けて 1〜3 件挙げる。",
        "- それ以外は DECISION: proceed として議論開始を指示する。",
    ]
    advisory = _blind_advisory(context.get("input_kind", "text"))
    if advisory:
        sections.extend(["", advisory])
    sections.extend(
        [
            "",
            "出力フォーマット:",
            "INTERPRETATION:",
            "<このタスクをどう解釈したか。入力テキストの形・想定する成果物の形を 2〜5 文で>",
            "",
            "APPROACH:",
            "<system_prompt をどう組み立てたいか。Builder への方針提示として 2〜5 文で>",
            "",
            "KEY_POINTS:",
            "- <Builder と Critic に議論してほしい論点1>",
            "- <論点2>",
            "- <論点3 (任意)>",
            "",
            "DECISION: proceed   ← もしくは needs_clarification",
            "",
            "CLARIFICATION_QUESTIONS:   ← DECISION が needs_clarification のときだけ",
            "- <質問1>",
            "",
            "ユーザーのタスク:",
            context["task"],
            "",
            _input_section_label(context.get("input_kind", "text")),
            context["input_text"] or "(なし)",
            "",
            "これまでの明確化回答:",
            _format_clarification_answers(context["clarification_answers"]),
        ]
    )
    return "\n".join(sections)


def _parse_leader_opening(text):
    sections = _split_sections(
        text,
        keys=("INTERPRETATION", "APPROACH", "KEY_POINTS", "DECISION", "CLARIFICATION_QUESTIONS"),
    )
    decision_raw = sections.get("DECISION", "").strip().lower()
    decision = None
    if "needs_clarification" in decision_raw:
        decision = NEEDS_CLARIFICATION
    elif "proceed" in decision_raw or "continue" in decision_raw or "ok" in decision_raw:
        decision = "proceed"
    return {
        "interpretation": sections.get("INTERPRETATION", "").strip(),
        "approach": sections.get("APPROACH", "").strip(),
        "key_points": _parse_bullet_list(sections.get("KEY_POINTS", "")),
        "decision": decision or "proceed",
        "clarification_questions": _parse_bullet_list(
            sections.get("CLARIFICATION_QUESTIONS", "")
        ),
    }


# ---------------------------------------------------------------------------
# Round 1〜N
# ---------------------------------------------------------------------------


def _build_specialist_prompt(
    specialist, context, discussion, round_number, current_round_builder=None
):
    style_instruction = _specialist_style_instruction(specialist.get("style"))
    input_kind = context.get("input_kind", "text")
    sections = [
        f"あなたは「{specialist['name']}」として、ローカルマルチエージェント計画会議に参加しています。",
        f"あなたの担当: {specialist['focus']}",
        style_instruction,
    ]
    advisory = _blind_advisory(input_kind)
    if advisory:
        sections.extend(["", advisory])
    sections.extend(
        [
            "",
            f"現在のラウンド: {round_number}",
            "",
            "ユーザーのタスク:",
            context["task"],
            "",
            _input_section_label(input_kind),
            context["input_text"] or "(なし)",
            "",
            "これまでの明確化回答:",
            _format_clarification_answers(context["clarification_answers"]),
            "",
            "これまでの会議議事録:",
            _format_transcript(discussion),
        ]
    )
    if specialist.get("style") == "critic" and current_round_builder:
        sections.extend(
            [
                "",
                "今ラウンドの組み立て役の発言(これに対して検討してください):",
                current_round_builder,
            ]
        )
    return "\n".join(sections)


def _specialist_style_instruction(style):
    if style == "builder":
        return "\n".join(
            [
                "あなたは「組み立て役」です。",
                "仕事: executor が実際に読む system_prompt のドラフトを書き、ラウンドを重ねて改訂する。",
                "ルール:",
                "- 初回は Leader の APPROACH と KEY_POINTS を踏まえて素直なドラフトを書く。",
                "- 2ラウンド目以降は、前ラウンドの検証役の指摘と Leader の OPINION / NEXT_AGENDA を反映して改訂する。",
                "- ドラフトは executor がそのまま読む本文。前置きや汎用的な注意書きは入れない。",
                "- 必要であれば手順や出力形式の指定もドラフト本体に書き込む。",
                "- **簡潔にアイデアを説明すること**。装飾的なマークダウン (**太字**、長い見出し) や冗長な反復表現は使わない。",
                "  箇条書きで要点を最短で伝え、同じ事を別の言い方で繰り返さない。目安: DRAFT 本体は 800 文字以内。",
                "- CHANGES / REASONING / OPEN も冗長にせず、要点だけを短く書く。",
                "",
                "出力フォーマット(この形式厳守):",
                "DRAFT:",
                "<system_prompt 本体>",
                "",
                "CHANGES:",
                "- <前回からの変更点。初回は「初版」とだけ書く>",
                "",
                "REASONING:",
                "- <なぜこの改訂にしたか。指摘や議題にどう応えたか>",
                "",
                "OPEN:",
                "- <自分でも判断に迷っている点。なければ「なし」>",
            ]
        )
    if style == "critic":
        return "\n".join(
            [
                "あなたは「検証役」です。",
                "仕事: 組み立て役の最新ドラフトがゴール到達に十分かを検討し、具体的な懸念を列挙する。",
                "ルール:",
                "- 今ラウンドの組み立て役の DRAFT と REASONING を必ず受け取って判断する。",
                "- ゴールと入力データ(言語・長さ・構造)を踏まえ、達成を妨げる懸念を遠慮なく列挙する。",
                "- 指摘の数に上限はない。重要度の高い順に書く。",
                "- 「あいまい」「不明確」のような抽象語は禁止。「ここをこう直せ」と具体的に書く。",
                "- 本当にこのドラフトで行けると判断したときのみ SUFFICIENT を返す。",
                "- 重要: ISSUES と SUFFICIENT は排他です。どちらか一方だけを出力してください。両方の同時出力は禁止。",
                "  懸念が1つでもある場合は ISSUES だけ。完全に問題なしの場合のみ SUFFICIENT だけを出力。",
                "",
                "出力フォーマット(どちらか一方だけを必ず選ぶ):",
                "",
                "▼ 形式A: 懸念がある場合(SUFFICIENT は書かない)",
                "GOAL_FIT:",
                "<このドラフトでゴール到達できる見込みを 1〜3 文で>",
                "",
                "ISSUES:",
                "1. <懸念点>: <具体的な修正案>",
                "2. <懸念点>: <具体的な修正案>",
                "... (必要なだけ列挙)",
                "",
                "▼ 形式B: 完全に問題なしの場合(ISSUES は書かない)",
                "GOAL_FIT:",
                "<このドラフトでゴール到達できる見込みを 1〜3 文で>",
                "",
                "SUFFICIENT",
                "REASON:",
                "- <根拠1>",
                "- <根拠2>",
                "- <根拠3>",
            ]
        )
    return "\n".join(
        [
            "あなたの役目は、executor 用の system_prompt をより良いものにするための意見を出すことです。",
            "ゴール達成に向けて具体的な改善案を述べてください。",
        ]
    )


def _build_leader_prompt(
    context,
    discussion,
    specialist_outputs,
    round_number,
    min_rounds,
    max_rounds,
):
    input_kind = context.get("input_kind", "text")
    sections = [
        "あなたはローカルマルチエージェント計画会議の「リーダー」です。",
        "今ラウンドの組み立て役のドラフトと検証役の判定を踏まえ、自分の意見を述べた上で判定を下します。",
        "system_prompt の本文は組み立て役が書きます。あなたは本文を書き換えず、判断と意見表明に専念します。",
        "",
        "ルール:",
        "- 出力は素のテキスト。JSON や Markdown コードブロックは使わない。",
        "- 必ず以下のセクション見出しを順に書く: OPINION: / DECISION: / NEXT_AGENDA: / NOTES:",
        "- DECISION は次のいずれか: ready / continue / needs_clarification",
        "- 検証役が SUFFICIENT かつ自分も到達できると判断 → DECISION: ready。",
        "- 到達に不安が残る、または検証役に ISSUES がある → DECISION: continue。",
        "  - その場合、NEXT_AGENDA に「次ラウンドで具体的に議論すべき点」を 1〜4 項目書く。",
        "- ゴール自体がユーザー入力から不明確 → DECISION: needs_clarification。",
        "  - その場合、NEXT_AGENDA の代わりに CLARIFICATION_QUESTIONS: を続けて 1〜3 件挙げる。",
        f"- 現在のラウンド: {round_number} / {max_rounds}。最低ラウンド数: {min_rounds}。",
        f"- 現在のラウンドが {min_rounds} 未満の場合、DECISION: ready にはしないでください(議論を深めるため)。",
    ]
    advisory = _blind_advisory(input_kind)
    if advisory:
        sections.extend(["", advisory])
    sections.extend(
        [
            "",
            "出力フォーマット:",
            "OPINION:",
            "<今ラウンドのドラフトへの所感、Critic への賛否、自分の追加観点を 2〜6 文で>",
            "",
            "DECISION: <ready | continue | needs_clarification>",
            "",
            "NEXT_AGENDA:",
            "- <次ラウンドの論点1>",
            "- <次ラウンドの論点2>",
            "",
            "NOTES:",
            "<補足。短く。なければ「なし」>",
            "",
            "ユーザーのタスク:",
            context["task"],
            "",
            _input_section_label(input_kind),
            context["input_text"] or "(なし)",
            "",
            "これまでの明確化回答:",
            _format_clarification_answers(context["clarification_answers"]),
            "",
            "これまでの会議議事録:",
            _format_transcript(discussion),
            "",
            "今ラウンドの組み立て役の発言:",
            _output_for_style(specialist_outputs, "builder") or "(発言なし)",
            "",
            "今ラウンドの検証役の発言:",
            _output_for_style(specialist_outputs, "critic") or "(発言なし)",
        ]
    )
    return "\n".join(sections)


def _build_leader_retry_prompt(original_prompt, broken_output):
    return "\n".join(
        [
            "前回のあなたの応答からは DECISION 行を読み取れませんでした。",
            "下記のフォーマットを必ず守って、もう一度同じラウンドの判定を出してください。",
            "",
            "必須セクション:",
            "OPINION: / DECISION: / NEXT_AGENDA: / NOTES:",
            "",
            "DECISION は ready / continue / needs_clarification のいずれかです。",
            "",
            "元の議事プロンプト:",
            original_prompt,
            "",
            "あなたの前回応答:",
            broken_output,
        ]
    )


def _parse_leader_sections(text):
    sections = _split_sections(
        text,
        keys=("OPINION", "DECISION", "NEXT_AGENDA", "NOTES", "CLARIFICATION_QUESTIONS"),
    )
    decision_raw = sections.get("DECISION", "").strip().lower()
    decision = None
    for candidate in ALLOWED_DECISIONS:
        if candidate in decision_raw:
            decision = candidate
            break
    return {
        "opinion_text": _limit_text(sections.get("OPINION", "").strip(), MAX_OPINION_CHARS),
        "decision": decision,
        "next_round_agenda": _parse_bullet_list(sections.get("NEXT_AGENDA", "")),
        "notes": _limit_text(sections.get("NOTES", "").strip(), MAX_NOTES_CHARS),
        "clarification_questions": _parse_bullet_list(
            sections.get("CLARIFICATION_QUESTIONS", "")
        ),
    }


# ---------------------------------------------------------------------------
# Plan assembly
# ---------------------------------------------------------------------------


def _build_ready_plan(task, opening, parsed, latest_builder_draft):
    return {
        "status": READY,
        "goal": task,
        "system_prompt": _limit_text(latest_builder_draft, MAX_SYSTEM_PROMPT_CHARS),
        "opening": opening,
        "leader_opinion": parsed["opinion_text"],
        "next_round_agenda": [],
        "clarification_questions": [],
        "notes": parsed["notes"],
    }


def _build_clarification_plan(task, opening):
    return {
        "status": NEEDS_CLARIFICATION,
        "goal": task,
        "system_prompt": "",
        "opening": opening,
        "leader_opinion": opening.get("interpretation", ""),
        "next_round_agenda": [],
        "clarification_questions": list(opening.get("clarification_questions", [])),
        "notes": "Leader requested clarification at Round 0.",
    }


def _build_clarification_plan_from_decision(task, opening, parsed):
    return {
        "status": NEEDS_CLARIFICATION,
        "goal": task,
        "system_prompt": "",
        "opening": opening,
        "leader_opinion": parsed["opinion_text"],
        "next_round_agenda": parsed["next_round_agenda"],
        "clarification_questions": list(parsed["clarification_questions"]),
        "notes": parsed["notes"] or "Leader requested clarification.",
    }


def _basic_plan(task):
    return {
        "status": READY,
        "goal": task,
        "system_prompt": (
            "あなたはローカルのタスク処理エージェントです。"
            "ユーザーのタスクと入力に厳密に従って最終成果物を出力してください。"
            "空応答や内部メモは出力しないでください。"
        ),
        "opening": None,
        "leader_opinion": "",
        "next_round_agenda": [],
        "clarification_questions": [],
        "notes": "planning disabled",
    }


# ---------------------------------------------------------------------------
# Config resolution
# ---------------------------------------------------------------------------


def _resolve_planning_config(config):
    planning = config.get("planning", {})
    if planning is None:
        planning = {}
    if not isinstance(planning, dict):
        raise ValueError("config.json planning must be an object when provided")

    max_rounds = planning.get("max_rounds", DEFAULT_MAX_ROUNDS)
    if not isinstance(max_rounds, int) or max_rounds <= 0:
        raise ValueError("config.json planning.max_rounds must be a positive integer")
    max_rounds = min(max_rounds, DEFAULT_MAX_ROUNDS)
    min_rounds = planning.get("min_rounds", DEFAULT_MIN_ROUNDS)
    if not isinstance(min_rounds, int) or min_rounds <= 0:
        raise ValueError("config.json planning.min_rounds must be a positive integer")
    min_rounds = min(min_rounds, max_rounds)

    base_model = config["model"]
    specialist_model = planning.get("specialist_model", base_model)
    specialists = planning.get("specialists")
    if specialists is None:
        specialists = [
            {
                "name": "組み立て役",
                "focus": "ゴール達成のための system_prompt ドラフトを書き、議論を踏まえて改訂する。",
                "style": "builder",
                "model": specialist_model,
            },
            {
                "name": "検証役",
                "focus": "組み立て役のドラフトがゴール到達に十分かを検討し、具体的な懸念点を列挙する。",
                "style": "critic",
                "model": specialist_model,
            },
        ]
    else:
        specialists = [_normalize_specialist(item, specialist_model) for item in specialists]
    if len(specialists) != 2:
        raise ValueError("config.json planning.specialists must contain exactly two specialists")

    max_tokens_setting = planning.get("max_tokens") or {}
    if not isinstance(max_tokens_setting, dict):
        raise ValueError("config.json planning.max_tokens must be an object when provided")
    max_tokens = dict(DEFAULT_MAX_TOKENS)
    for role in ("builder", "critic", "leader", "leader_opening"):
        if role in max_tokens_setting:
            value = max_tokens_setting[role]
            if not isinstance(value, int) or value <= 0:
                raise ValueError(f"config.json planning.max_tokens.{role} must be a positive integer")
            max_tokens[role] = value

    timeout_setting = planning.get("timeout_sec") or {}
    if not isinstance(timeout_setting, dict):
        raise ValueError("config.json planning.timeout_sec must be an object when provided")
    timeout_sec = dict(DEFAULT_TIMEOUT_SEC)
    for role in ("builder", "critic", "leader", "leader_opening"):
        if role in timeout_setting:
            value = timeout_setting[role]
            if not isinstance(value, (int, float)) or value <= 0:
                raise ValueError(
                    f"config.json planning.timeout_sec.{role} must be a positive number"
                )
            timeout_sec[role] = value

    return {
        "enabled": planning.get("enabled", True) is not False,
        "max_rounds": max_rounds,
        "min_rounds": min_rounds,
        "leader_model": planning.get("leader_model", base_model),
        "specialists": specialists,
        "max_tokens": max_tokens,
        "timeout_sec": timeout_sec,
    }


def _normalize_specialist(item, default_model):
    if not isinstance(item, dict):
        raise ValueError("Each planning specialist must be an object")
    return {
        "name": str(item.get("name") or "Specialist"),
        "focus": str(item.get("focus") or "ゴール達成のために具体的なドラフトを提案する。"),
        "style": str(item.get("style") or "custom"),
        "model": item.get("model") or default_model,
    }


def _role_config(config, model, max_tokens=None, timeout_sec=None):
    role_config = dict(config)
    role_config["model"] = model
    if max_tokens is not None:
        role_config["max_tokens"] = max_tokens
    if timeout_sec is not None:
        role_config["timeout_sec"] = timeout_sec
    return role_config


# ---------------------------------------------------------------------------
# Input-kind aware labels and advisories (blind / 妄想モード)
# ---------------------------------------------------------------------------


def _input_section_label(input_kind):
    """Header line preceding the input body in each prompt."""
    if input_kind == "image":
        return "ユーザーが渡した入力のメタ情報(画像本体は会議には共有されません):"
    return "ユーザーが渡した入力テキスト(参考):"


def _blind_advisory(input_kind):
    """Extra instruction block injected when the planner cannot see raw content."""
    if input_kind != "image":
        return ""
    return "\n".join(
        [
            "⚠️ 妄想モード (画像入力):",
            "- 入力は画像ファイルです。会議メンバー (Builder / Critic / Leader) は画像の内容を見ていません。",
            "- 上記の入力欄にはメタ情報 (フォーマット・寸法・サイズ等) しか書かれていません。",
            "- 中身を当てに行くのではなく、「もし X が写っているなら / もし Y なら…」と場合分けで設計してください。",
            "- 画像本体を見るのは最後の executor 役だけです。executor が現物を見て分岐できるよう、",
            "  考えられる主要パターンとそれぞれの手順を system_prompt にあらかじめ書き込んでください。",
        ]
    )


# ---------------------------------------------------------------------------
# Transcript formatting
# ---------------------------------------------------------------------------


def _format_transcript(discussion):
    if not discussion:
        return "(まだなし)"
    blocks = []
    for entry in discussion:
        round_number = entry.get("round")
        if round_number == 0:
            opening = entry.get("leader_opening", {})
            blocks.append(f"=== Round 0 / リーダーのオープニング ===")
            interpretation = opening.get("interpretation") or "(なし)"
            approach = opening.get("approach") or "(なし)"
            key_points = opening.get("key_points") or []
            blocks.append(f"INTERPRETATION:\n{interpretation}")
            blocks.append(f"APPROACH:\n{approach}")
            if key_points:
                kp_text = "\n".join(f"- {item}" for item in key_points)
                blocks.append(f"KEY_POINTS:\n{kp_text}")
            else:
                blocks.append("KEY_POINTS:\n(なし)")
            continue
        for specialist in entry.get("specialists", []):
            name = specialist.get("name", "発言者")
            blocks.append(f"=== Round {round_number} / {name} ===")
            blocks.append(_as_text(specialist.get("output")) or "(発言なし)")
        leader = entry.get("leader")
        if leader:
            blocks.append(f"=== Round {round_number} / リーダー ===")
            opinion = leader.get("opinion_text") or "(意見なし)"
            decision = leader.get("decision") or "(判定なし)"
            agenda = leader.get("next_round_agenda") or []
            notes = leader.get("notes") or ""
            leader_block = [f"OPINION:\n{opinion}", f"DECISION: {decision}"]
            if agenda:
                agenda_text = "\n".join(f"- {item}" for item in agenda)
                leader_block.append(f"NEXT_AGENDA:\n{agenda_text}")
            if notes:
                leader_block.append(f"NOTES:\n{notes}")
            blocks.append("\n\n".join(leader_block))
    return "\n\n".join(blocks)


def _output_for_style(specialist_outputs, style):
    for entry in specialist_outputs:
        if entry.get("style") == style:
            return _as_text(entry.get("output"))
    return ""


# ---------------------------------------------------------------------------
# Generic helpers
# ---------------------------------------------------------------------------


def _split_sections(text, keys):
    """Split free-form text by ALLCAPS section headers like 'OPINION:' on their own line."""
    body = _as_text(text)
    if not body:
        return {key: "" for key in keys}
    # 行頭が "KEY:" になっている箇所を境にする。ブロック内に同じトークンがあっても無視する。
    header_re = re.compile(
        r"^\s*(" + "|".join(re.escape(k) for k in keys) + r")\s*:\s*", re.MULTILINE
    )
    matches = list(header_re.finditer(body))
    result = {key: "" for key in keys}
    if not matches:
        return result
    for index, match in enumerate(matches):
        key = match.group(1)
        start = match.end()
        end = matches[index + 1].start() if index + 1 < len(matches) else len(body)
        result[key] = body[start:end].strip()
    return result


def _parse_bullet_list(text):
    body = _as_text(text)
    if not body:
        return []
    items = []
    for line in body.splitlines():
        stripped = line.strip()
        if not stripped:
            continue
        if stripped.startswith(("- ", "* ", "・")):
            items.append(stripped[2:].strip() if stripped[1] == " " else stripped[1:].strip())
            continue
        # "1. ..." 形式
        m = re.match(r"^\d+[.)]\s*(.+)$", stripped)
        if m:
            items.append(m.group(1).strip())
            continue
        # 見出し直下の自由文も取り込めるよう、(なし)以外なら追加
        if stripped.lower() in {"(なし)", "なし", "none", "n/a"}:
            continue
        items.append(stripped)
    return items


def _format_clarification_answers(answers):
    if not answers:
        return "- なし"
    lines = []
    for index, item in enumerate(answers, start=1):
        questions = _as_list(item.get("questions") if isinstance(item, dict) else "")
        answer = _as_text(item.get("answer") if isinstance(item, dict) else item)
        lines.append(f"{index}. 質問: {' / '.join(questions) or '(なし)'}")
        lines.append(f"   回答: {answer or '(なし)'}")
    return "\n".join(lines)


def _extract_builder_draft(builder_output):
    text = _as_text(builder_output)
    if not text:
        return ""
    lines = text.splitlines()
    draft_lines = []
    in_draft = False
    for line in lines:
        stripped = line.strip()
        if not in_draft:
            if stripped.upper().startswith("DRAFT"):
                in_draft = True
            continue
        if stripped.upper() in {"CHANGES:", "REASONING:", "OPEN:"} or stripped.upper().startswith(
            ("CHANGES:", "REASONING:", "OPEN:")
        ):
            break
        draft_lines.append(line)
    draft = "\n".join(draft_lines).strip()
    return draft


def _as_text(value):
    if value is None:
        return ""
    if isinstance(value, str):
        return value.strip()
    return str(value).strip()


def _as_list(value):
    if value is None:
        return []
    if isinstance(value, list):
        return [_as_text(item) for item in value if _as_text(item)]
    text = _as_text(value)
    return [text] if text else []


def _limit_text(text, max_chars):
    text = _as_text(text)
    if max_chars <= 0 or len(text) <= max_chars:
        return text
    return text[:max_chars].rstrip() + "...(truncated)"


def _report(progress_callback, event):
    if progress_callback is not None:
        progress_callback(event)
