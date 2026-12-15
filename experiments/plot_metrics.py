"""保存済み生データ（metrics.csv）からの学習曲線プロット生成スクリプト.

Sandve+ (2013) のルール1・7に従い、学習時に保存された生データCSVのみから
いつでも同一の図を再生成できるようにする。
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

# ヘッドレス環境（サーバー・CI・DevContainer）でも動作するよう Agg バックエンドを指定
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from ppo_control.utils.io import load_metrics_csv  # noqa: E402


def parse_args() -> argparse.Namespace:
    """コマンドライン引数をパースする."""
    parser = argparse.ArgumentParser(
        description="metrics.csv から PPO 学習診断プロットを生成する"
    )
    parser.add_argument(
        "--metrics-csv",
        type=Path,
        required=True,
        help="入力となる metrics.csv のパス",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="出力PNGパス（未指定時は metrics.csv と同階層の learning_curves.png）",
    )
    return parser.parse_args()


def plot_learning_curves(metrics_csv: Path, output_path: Path) -> Path:
    """metrics.csv を読み込み、報酬・損失・KL/説明分散の3パネル図を保存する."""
    rows = load_metrics_csv(metrics_csv)
    if not rows:
        raise ValueError(f"CSV にデータ行が存在しません: {metrics_csv}")

    steps = [row["global_step"] for row in rows]
    policy_losses = [row["policy_loss"] for row in rows]
    value_losses = [row["value_loss"] for row in rows]
    approx_kls = [row["approx_kl"] for row in rows]
    explained_vars = [row["explained_variance"] for row in rows]

    # エピソードリターンが記録されているイテレーションのみ抽出
    ret_steps = [row["global_step"] for row in rows if "mean_episodic_return" in row]
    ret_vals = [row["mean_episodic_return"] for row in rows if "mean_episodic_return" in row]

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.2))

    # 1. エピソードリターン推移
    if ret_steps:
        axes[0].plot(ret_steps, ret_vals, marker="o", linewidth=1.8, color="#1f77b4")
    axes[0].set_title("Mean Episodic Return")
    axes[0].set_xlabel("Global Step")
    axes[0].set_ylabel("Return")
    axes[0].grid(True, alpha=0.3)

    # 2. Policy Loss / Value Loss 推移
    axes[1].plot(steps, policy_losses, label="Policy Loss", linewidth=1.6, color="#ff7f0e")
    axes[1].plot(steps, value_losses, label="Value Loss", linewidth=1.6, color="#2ca02c")
    axes[1].set_title("PPO Losses")
    axes[1].set_xlabel("Global Step")
    axes[1].set_ylabel("Loss")
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)

    # 3. Approx KL / Explained Variance 推移
    axes[2].plot(steps, approx_kls, label="Approx KL", linewidth=1.6, color="#d62728")
    axes[2].plot(
        steps, explained_vars, label="Explained Variance", linewidth=1.6, color="#9467bd"
    )
    axes[2].set_title("Diagnostics (KL & Explained Variance)")
    axes[2].set_xlabel("Global Step")
    axes[2].legend()
    axes[2].grid(True, alpha=0.3)

    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=150)
    plt.close(fig)
    return output_path


def main() -> None:
    """プロット生成のメインエントリーポイント."""
    args = parse_args()
    output_path = args.output or (args.metrics_csv.parent / "learning_curves.png")
    saved = plot_learning_curves(args.metrics_csv, output_path)
    print(f"[可視化完了] 図を保存しました: {saved}")


if __name__ == "__main__":
    main()
