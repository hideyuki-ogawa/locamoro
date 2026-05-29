# local-llm-agent

Python 標準ライブラリとローカル LLM（lemonade の OpenAI 互換 API）だけで動く、汎用タスク処理エージェントです。

ユーザーのテキストタスクを受け取り、次の5ステップで処理します。

1. 複数エージェント計画
2. プロンプト生成
3. LLM 実行
4. 自己検証
5. 結果出力

## 特徴

- ランタイム依存は Python 標準ライブラリのみ
- クラウド API へ送信しないローカル実行前提
- lemonade の OpenAI 互換 `/v1/chat/completions` を使用
- リーダー + 専門家2人の計画会議で作業段階と実行プロンプトを作成
- 情報が足りない場合は CLI で質問し、回答を受けて再計画
- 自己検証に失敗した場合は最大3回まで再実行
- 3回失敗した場合は例外を出して停止
- 出力先は stdout またはファイルを選択可能

## 必要環境

- Python 3.10 以上
- uv
- pytest（dev 依存）
- lemonade などのローカル LLM サーバー

## セットアップ

開発依存を含めてテストを実行する場合は、次のコマンドを使います。

```bash
uv run pytest
```

`uv run pytest` の初回実行時に、必要な dev 依存が `.venv` に作成されます。

## 設定

設定は `config.json` に記述します。

```json
{
  "endpoint": "http://localhost:13305/v1/chat/completions",
  "model": "Gemma-4-E2B-it-GGUF",
  "timeout_sec": 30,
  "stream": false
}
```

注意点:

- `stream` は `false` 固定です。
- `config.json` に API キー、トークン、シークレットを書かないでください。
- `model` は利用するローカル LLM に合わせて変更できます。
- `planning` セクションは任意です。未指定の場合は既存の `model` を全ロールで使います。

計画会議のモデルを分ける場合:

```json
{
  "endpoint": "http://localhost:13305/v1/chat/completions",
  "model": "Gemma-4-E2B-it-GGUF",
  "timeout_sec": 30,
  "stream": false,
  "planning": {
    "enabled": true,
    "max_rounds": 10,
    "leader_model": "Gemma-4-E4B-it-GGUF",
    "specialist_model": "Gemma-4-E2B-it-GGUF",
    "specialists": [
      {
        "name": "Builder",
        "style": "builder",
        "focus": "Design concrete executor instructions and output shape."
      },
      {
        "name": "Reviewer",
        "style": "critic",
        "focus": "Find ambiguity, failure modes, and verification checks."
      }
    ]
  }
}
```

## 使い方

入力ファイルなしで実行する場合:

```bash
python agent.py "短い挨拶文を作って"
```

入力ファイルを渡す場合:

```bash
python agent.py "この文章を要約して" --input input.txt
```

結果をファイルに保存する場合:

```bash
python agent.py "この文章を要約して" --input input.txt --output output.txt
```

作業工程と中間出力を確認する場合:

```bash
python agent.py "この文章を要約して" --input input.txt --verbose
```

`--verbose` を付けると、設定読み込み、入力読み込み、複数エージェント計画、プロンプト生成、LLM 実行、自己検証、出力の各工程が stderr に表示されます。最終結果は通常どおり stdout または `--output` に出力されます。

設定ファイルを指定する場合:

```bash
python agent.py "この文章を要約して" --config config.json
```

### 画像入力 (妄想モード)

PNG/JPEG を `--image` で渡せます。計画会議のメンバー (Builder / Critic / Leader) は
**画像本体を見ず**、ヘッダから抽出したメタ情報 (フォーマット・寸法・サイズ) だけを参照して
「もし X なら / もし Y なら…」と場合分けで system_prompt を組み立てます (= 妄想モード)。
実際に画像を見るのは最後の executor だけ。

```bash
python agent.py "この画像のレシートから金額を抜き出して" --image receipt.png
```

`--input` のテキストと併用すれば、補助文脈として planner にも executor にも渡ります。
動作には lemonade 側で画像対応モデル (例: Gemma 4 マルチモーダル GGUF) が必要です。

## ディレクトリ構成

```text
├── agent.py
├── config.json
├── pyproject.toml
├── core/
│   ├── clarifier.py
│   ├── planner.py
│   ├── prompt_builder.py
│   ├── executor.py
│   └── output.py
└── tests/
```

## モジュール概要

- `agent.py`: CLI 引数の処理、設定読み込み、各ステップの呼び出し
- `core/clarifier.py`: 旧来の単純なタスク構造化ヘルパー
- `core/planner.py`: リーダー + 専門家2人の会議で作業計画を生成
- `core/prompt_builder.py`: 計画済みタスクから LLM 実行用プロンプトを生成
- `core/executor.py`: LLM 通信、自己検証、最大3回の再実行制御
- `core/output.py`: stdout またはファイルへの出力

## テスト

全テストを実行します。

```bash
uv run pytest
```

現在の主なテスト対象:

- 設定読み込み
- タスク明確化
- 複数エージェント計画
- プロンプト生成
- LLM 通信リクエスト形式
- 自己検証ループ
- 3回失敗時の例外

## 開発ルール

- ランタイムで外部パッケージを import しない
- LLM 通信は `urllib.request` を使う
- ステップ間のデータ受け渡しは `dict` を使う
- 自己検証ループは必ず最大3回で止める
- 失敗を握りつぶさない

## 開発メモ

開発用のローカルメモやエージェント向け指示ファイルは、このリポジトリには含めていません。
