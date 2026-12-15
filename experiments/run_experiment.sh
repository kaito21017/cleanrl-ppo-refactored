#!/usr/bin/env bash
# 学習 -> 評価 -> 学習曲線可視化を一括実行する再現実験パイプライン（Sandve+ ルール2）
set -euo pipefail

CONFIG_PATH="${1:-configs/pendulum_default.yaml}"

# YAMLから experiment_name を抽出
EXP_NAME=$(uv run python -c "
from ppo_control.utils.config import load_config
print(load_config('${CONFIG_PATH}').experiment_name)
")

echo "=== [1/3] 学習を実行します (config: ${CONFIG_PATH}) ==="
uv run python experiments/train.py --config "${CONFIG_PATH}"

echo "=== [2/3] 保存済みモデルを評価します ==="
uv run python experiments/evaluate.py --config "${CONFIG_PATH}"

echo "=== [3/3] 生データCSVから学習曲線を生成します ==="
uv run python experiments/plot_metrics.py \
  --metrics-csv "results/${EXP_NAME}/metrics.csv" \
  --output "results/${EXP_NAME}/learning_curves.png"

echo "=== パイプライン完了: results/${EXP_NAME}/ ==="
