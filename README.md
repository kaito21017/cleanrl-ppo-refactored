# cleanrl-ppo-refactored

連続行動空間向け強化学習アルゴリズム **PPO (Proximal Policy Optimization)** の定番シングルファイル実装である [CleanRL `ppo_continuous_action.py`](https://github.com/vwxyzjn/cleanrl/blob/master/cleanrl/ppo_continuous_action.py) をベースに、機械学習・ロボティクス研究における **再現性・保守性・テスト容易性** を高めるためにリファクタリングしたプロジェクトです。

東京農工大学大学院 2025年度「人工知能応用特論Ⅰ：機械学習・データサイエンスのためのプログラミング」最終課題として作成しました。

---

## 変更元コードからの主な改善点

| 観点 | 変更元 (`cleanrl/ppo_continuous_action.py`) | 本リポジトリ (`cleanrl-ppo-refactored`) |
| :--- | :--- | :--- |
| **パッケージ管理** | `requirements.txt` / Poetry 中心 | `uv` (`pyproject.toml` + `uv.lock`) による高速かつ厳密な依存関係固定 |
| **開発環境再現** | なし | `.devcontainer/` (Dockerfile + `devcontainer.json`) および `.vscode/settings.json` を整備 |
| **ディレクトリ構造** | 1ファイル完結型（約300行超） | `uv init --lib` 準拠の `src/` レイアウト（`envs/`, `models/`, `algorithms/`, `evaluation/`, `utils/`） |
| **コード品質・型安全性** | 型ヒント・静的解析設定が最小限 | 全モジュールへ厳格な型ヒント・Docstringを付与し、`Ruff`（lint/format）に完全準拠 |
| **自動テスト** | 単体テストなし | `pytest`（フィクスチャ・パラメータ化）による GAE 解析解・モデルI/O・シード再現性・E2E 検証 + GitHub Actions CI |
| **実験管理・再現性** | CLI引数中心、TensorBoardログ中心 | YAML Config + 実行時 `resolved_config.yaml` 自動保存、全乱数シード固定、`metrics_history.json` / `metrics.csv` 生データ保存、全体＋全エピソード詳細の階層的評価JSON、`best.pt` / `latest.pt` 管理、生データからの図再生成スクリプト |

---

## ディレクトリ構成

```text
cleanrl-ppo-refactored/
├── .devcontainer/           # Dev Container 設定 (Dockerfile, devcontainer.json)
├── .github/workflows/       # GitHub Actions CI (Ruff + pytest)
├── .vscode/                 # VS Code 推奨設定
├── configs/                 # 実験設定 YAML ファイル
│   ├── pendulum_default.yaml
│   └── pendulum_conservative_kl.yaml
├── experiments/             # 実験実行・評価・可視化スクリプト
│   ├── train.py
│   ├── evaluate.py
│   ├── plot_metrics.py
│   └── run_experiment.sh
├── models/                  # 学習済みモデル保存先 (.gitignore 対象)
├── results/                 # 実験ログ・生データ・図の保存先 (.gitignore 対象)
├── src/ppo_control/         # ライブラリ本体 (src レイアウト)
│   ├── algorithms/          # RolloutBuffer, GAE, PPOTrainer
│   ├── envs/                # Gymnasium 連続制御環境ファクトリ
│   ├── evaluation/          # 決定論的評価・階層的レポート出力
│   ├── models/              # ActorCritic ネットワーク・チェックポイント I/O
│   └── utils/               # Config管理, JSON/CSV I/O, シード固定
├── tests/                   # pytest テストスイート
├── pyproject.toml           # パッケージ・Ruff・pytest 設定
├── uv.lock                  # 依存関係ロックファイル
└── README.md
```

---

## 環境構築

### 方法1: `uv` を直接使う場合（推奨）

```bash
uv sync --dev
```

### 方法2: VS Code Dev Container を使う場合

1. VS Code で本リポジトリを開く
2. コマンドパレットから `Dev Containers: Reopen in Container` を実行する
3. コンテナ起動後、`postCreateCommand` により自動で `uv sync --dev` が完了する

---

## 実験の再現手順

### 一括実行（学習 → 評価 → 学習曲線プロット生成）

```bash
bash experiments/run_experiment.sh configs/pendulum_default.yaml
```

比較設定（KL早期終了あり）での実行:

```bash
bash experiments/run_experiment.sh configs/pendulum_conservative_kl.yaml
```

### 個別スクリプトと生成物の対応表

| 実行コマンド | 主な出力ファイル | 内容 |
| :--- | :--- | :--- |
| `uv run python experiments/train.py --config configs/pendulum_default.yaml` | `results/<exp>/resolved_config.yaml`<br>`results/<exp>/metrics_history.json`<br>`results/<exp>/metrics.csv`<br>`results/<exp>/train_eval_comparison.json`<br>`models/<exp>/best.pt`, `latest.pt` | 実行時設定の保存、学習メトリクス履歴（生データ）、学習前後評価比較、モデルチェックポイント |
| `uv run python experiments/evaluate.py --config configs/pendulum_default.yaml` | `results/<exp>/eval_summary.json` | 決定論的ロールアウトの全体統計＋全エピソード個別結果（階層的解析出力） |
| `uv run python experiments/plot_metrics.py --metrics-csv results/<exp>/metrics.csv` | `results/<exp>/learning_curves.png` | `metrics.csv` のみから再現生成される報酬・損失・KL/説明分散プロット |

---

## コード品質チェックとテスト

```bash
# Ruff による静的解析とフォーマット確認
uv run ruff check .
uv run ruff format --check .

# pytest による全ユニット・統合テストの実行
uv run pytest -v

# ※ ROS2 など外部の pytest プラグインが PYTHONPATH に入っている環境では以下を使用
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 uv run pytest -v
```

---

## 参考・ライセンス

- 変更元コード: [CleanRL `ppo_continuous_action.py`](https://github.com/vwxyzjn/cleanrl/blob/master/cleanrl/ppo_continuous_action.py) (MIT License)
- 再現性設計原則: G. K. Sandve et al., *"Ten Simple Rules for Reproducible Computational Research"*, PLOS Comput. Biol., 2013
