# cleanrl-ppo-refactored

CleanRL の [`ppo_continuous_action.py`](https://github.com/vwxyzjn/cleanrl/blob/master/cleanrl/ppo_continuous_action.py) をベースに、モジュール分割・YAML による設定管理・テストコードを追加して整理した連続行動空間向けの PPO 実装です。

## 構成

```text
cleanrl-ppo-refactored/
├── .devcontainer/        # Dev Container 設定
├── configs/              # 実験設定 (YAML)
├── experiments/          # 学習・評価・プロット用スクリプト
├── models/               # チェックポイント保存先
├── results/              # ログ・メトリクス (CSV/JSON)・図の出力先
├── src/ppo_control/      # 本体パッケージ (envs, models, algorithms, evaluation, utils)
└── tests/                # pytest テストコード
```

## セットアップ

`uv` を使う場合:

```bash
uv sync --dev
```

VS Code の Dev Container を使う場合は、リポジトリを開いて `Dev Containers: Reopen in Container` を実行すると自動で `uv sync --dev` まで行われます。

## 実行方法

学習・評価・学習曲線のプロットをまとめて実行する場合:

```bash
bash experiments/run_experiment.sh configs/pendulum_default.yaml
```

個別に実行する場合:

```bash
# 学習 (results/<experiment_name>/ に設定とメトリクス、models/<experiment_name>/ に重みを保存)
uv run python experiments/train.py --config configs/pendulum_default.yaml

# 保存済みモデルの評価 (results/<experiment_name>/eval_summary.json を出力)
uv run python experiments/evaluate.py --config configs/pendulum_default.yaml

# metrics.csv から学習曲線を生成 (learning_curves.png を出力)
uv run python experiments/plot_metrics.py --metrics-csv results/pendulum_default/metrics.csv
```

別設定での実行例:

```bash
bash experiments/run_experiment.sh configs/pendulum_conservative_kl.yaml
```

## テスト・Lint

```bash
uv run ruff check .
uv run ruff format --check .
uv run pytest -v
```

ROS 2 など外部の pytest プラグインが `PYTHONPATH` に入っている環境では `PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 uv run pytest -v` を使用してください。

## 参考

- [CleanRL - `ppo_continuous_action.py`](https://github.com/vwxyzjn/cleanrl/blob/master/cleanrl/ppo_continuous_action.py)
