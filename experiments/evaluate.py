"""保存済みチェックポイントの独立評価スクリプト.

学習済みモデル（.pt）と設定YAMLを読み込み、決定論的ロールアウトを実行して
全体サマリーと全エピソード詳細（階層的解析出力: ルール8）をJSONへ保存する。
"""

from __future__ import annotations

import argparse
from pathlib import Path

from ppo_control.evaluation.evaluator import evaluate_policy
from ppo_control.models.actor_critic import ActorCritic
from ppo_control.utils.config import load_config
from ppo_control.utils.io import save_json
from ppo_control.utils.seed import resolve_device, set_global_seed


def parse_args() -> argparse.Namespace:
    """コマンドライン引数をパースする."""
    parser = argparse.ArgumentParser(
        description="保存済みPPOチェックポイントを評価し、階層的評価レポートを出力する"
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("configs/pendulum_default.yaml"),
        help="実験設定YAMLファイルのパス",
    )
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=None,
        help="チェックポイントパス（未指定時は models/<experiment_name>/best.pt）",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="評価結果JSON出力先（未指定時は results/<experiment_name>/eval_summary.json）",
    )
    return parser.parse_args()


def main() -> None:
    """評価パイプラインのメインエントリーポイント."""
    args = parse_args()
    config = load_config(args.config)
    set_global_seed(config.seed, deterministic_torch=config.deterministic_torch)
    device = resolve_device(config.device)

    ckpt_path = args.checkpoint or (
        Path(config.model_dir) / config.experiment_name / "best.pt"
    )
    output_path = args.output or (
        Path(config.output_dir) / config.experiment_name / "eval_summary.json"
    )

    agent, metadata = ActorCritic.load_checkpoint(ckpt_path, device=device)
    report = evaluate_policy(
        agent=agent,
        env_id=config.env.env_id,
        num_episodes=config.eval.num_episodes,
        seed=config.seed + 20_000,
        deterministic=config.eval.deterministic,
        clip_obs=config.env.clip_obs,
        device=device,
    )

    payload = {
        "checkpoint": str(ckpt_path),
        "checkpoint_metadata": metadata,
        "report": report.to_dict(),
    }
    saved_path = save_json(payload, output_path)

    print(f"[評価完了] チェックポイント: {ckpt_path}")
    print(f"  出力ファイル: {saved_path}")
    print(
        f"  平均リターン: {report.mean_return:.2f} ± {report.std_return:.2f} "
        f"(min={report.min_return:.2f}, max={report.max_return:.2f})"
    )


if __name__ == "__main__":
    main()
