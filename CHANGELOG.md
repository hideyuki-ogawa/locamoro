# Changelog

このプロジェクトの主な変更点を記録します。
バージョニングは [Semantic Versioning](https://semver.org/lang/ja/) を採用しています。

## [0.1.0] - 2026-05-27

### 追加
- **複数エージェント計画会議** (`core/planner.py`): Round 0 でリーダーがゴール解釈と論点を提示し、Round 1〜N で組み立て役 (Builder) → 検証役 (Critic) → リーダー判定の順に発言する構成。LLM 間の受け渡しは素テキストの議事録のみ。
- **Leader のセクション形式出力**: `OPINION` / `DECISION` / `NEXT_AGENDA` / `NOTES` を直書き。JSON dump はやめて切断問題を解消。`DECISION` が読めなかった場合は 1 回だけ再質問し、最終ラウンドでは最新 Builder DRAFT を採用する。
- **system_prompt の所有権を Builder に移譲**: 最終的に Executor に渡す本文は、最後の Builder DRAFT を抽出したもの。
- **1 実行 1 JSON のラン履歴** (`core/transcript.py`, `logs/runs/*.json`, `schema_version: 2`): Round 0 / 各ラウンドの specialists / leader、Executor の attempts を構造化して記録。
- **API レスポンス全体の記録**: `call_chat_completion` の戻り値を dict 化し、`finish_reason` / `usage` / `model` / `raw_response` を保持。HTTP エラー時はレスポンスボディを例外メッセージに含める。Leader の retry が発動した場合は元の出力と retry の両方を `leader.retry` に残す。
- **CLI で 3 人の発言を既定でプリント**: `--verbose` 無しでも Leader オープニング / Builder / Critic / Leader 判定が stderr に流れる。`--verbose` 時のみ内部ステップとプロンプトも表示。
- **config.json の `planning` セクション**: `enabled` / `max_rounds` / `min_rounds` / `leader_model` / `specialist_model` / `specialists` / 各ロールの `max_tokens` / `timeout_sec` を指定可能。
- Builder 用テストヘルパ・Round 0 / Leader セクション / 議事録テキスト連結 / API レスポンス記録の検証テストを追加 (`tests/test_planner.py`, `tests/test_transcript.py`)。

### 変更
- `core/prompt_builder.py` を計画済みタスクの `system_prompt` を実行プロンプト本体として組み立てる形に変更。`Goal:` / `Constraints:` / `Done conditions:` を並べる旧フォーマットは廃止。
- `agent.py` を「計画 → プロンプト生成 → 実行 → 出力」の流れに再構成。`needs_clarification` が返ったら CLI で対話的に問い返し、回答を加えて再計画する `plan_with_clarification` を導入。
- Builder のシステムプロンプトに「簡潔にアイデアを説明する (装飾的なマークダウンや反復を避け、DRAFT は 800 字以内を目安)」を追記。
- `planning.max_tokens.builder` を 2500 に引き上げ (DRAFT 途中切断対策)。
- `planning.max_rounds` の既定運用値を 3 に設定 (会議が長くなりすぎないよう)。
- README.md にエージェント計画会議の説明と `planning` 設定例を追記。

### 修正
- Builder DRAFT が `max_tokens` 不足で途中切断され、Critic 以降が空応答 / HTTP 400 に落ちる連鎖を緩和 (Builder の max_tokens 増 + 簡潔指示 + API レスポンス観測装置の追加)。

### 内部
- `.gitignore` に `logs/` を追加。
- 既存テストを新フローに追随 (41 件全通過)。

## [0.0.1] - 2026-05-25

### 追加
- 初回公開リリース。Python 標準ライブラリ + ローカル LLM (lemonade の OpenAI 互換 API) で動く、汎用テキストタスク処理エージェントの最小構成。
- CLI (`agent.py`): `python agent.py "<タスク>" --input <file> --output <file>` で実行。`--verbose` で各工程を stderr に表示。
- 5 ステップ処理: タスク明確化 (`core/clarifier.py`) → プロンプト生成 (`core/prompt_builder.py`) → LLM 実行 (`core/executor.py`) → 自己検証 → 出力 (`core/output.py`)。
- `core/executor.py`: `urllib.request` のみで OpenAI 互換 `/v1/chat/completions` を呼ぶ。`stream: false` 固定、`timeout_sec` 指定、自己検証 NG 時に最大 3 回まで再実行し、3 回失敗で例外。
- `config.json`: `endpoint` / `model` / `timeout_sec` / `stream` の最小スキーマ。
- サンプル入力 `sample/privacy_document.txt`。
- pytest スイート (executor 自己検証ループ、clarifier 構造化、prompt_builder 出力、CLI 設定読み込み)。
- ランタイム依存は Python 標準ライブラリのみ。クラウド API への送信なし。

[0.1.0]: https://github.com/hideyuki-ogawa/locamoro/releases/tag/v0.1.0
[0.0.1]: https://github.com/hideyuki-ogawa/locamoro/releases/tag/v0.0.1
