"""PPO 学習実行スクリプト.

YAML設定ファイルを読み込み、乱数シードを固定したうえで学習を実行し、
解決済み設定（resolved_config.yaml）・メトリクス履歴（JSON/CSV）・
学習済みチェックポイント（latest.pt / best.pt）を構造化して保存する。
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from ppo_control.algorithms.ppo import PPOTrainer
from ppo_control.envs.factory import make_vector_env
from ppo_control.evaluation.evaluator import evaluate_policy
from ppo_control.models.actor_critic import ActorCritic
from ppo_control.utils.config import load_config, save_resolved_config
from ppo_control.utils.io import save_json, save_metrics_csv
from ppo_control.utils.seed import resolve_device, set_global_seed


def parse_args() -> argparse.Namespace:
    """コマンドライン引数をパースする."""
    parser = argparse.ArgumentParser(
        description="YAML設定に基づいて連続行動空間向けPPOの学習を実行する"
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("configs/pendulum_default.yaml"),
        help="実験設定YAMLファイルのパス",
    )
    return parser.parse_args()


def main() -> None:
    """学習パイプラインのメインエントリーポイント."""
    args = parse_args()
    config = load_config(args.config)

    # 再現性のために全乱数シードを固定
    set_global_seed(config.seed, deterministic_torch=config.deterministic_torch)
    device = resolve_device(config.device)

    result_dir = Path(config.output_dir) / config.experiment_name
    model_dir = Path(config.model_dir) / config.experiment_name
    result_dir.mkdir(parents=True, exist_ok=True)
    model_dir.mkdir(parents=True, exist_ok=True)

    # 実行時の解決済み設定を保存（ルール1・5）
    resolved_cfg_path = save_resolved_config(config, result_dir / "resolved_config.yaml")

    envs = make_vector_env(config.env)
    try:
        obs_dim = int(np.prod(envs.single_observation_space.shape))
        action_dim = int(np.prod(envs.single_action_space.shape))

        agent = ActorCritic(
            obs_dim=obs_dim,
            action_dim=action_dim,
            hidden_dim=config.model.hidden_dim,
            num_hidden_layers=config.model.num_hidden_layers,
        )

        # 学習前のベースライン評価を記録
        baseline_eval = evaluate_policy(
            agent=agent,
            env_id=config.env.env_id,
            num_episodes=config.eval.num_episodes,
            seed=config.seed + 10_000,
            deterministic=config.eval.deterministic,
            clip_obs=config.env.clip_obs,
            device=device,
        )

        trainer = PPOTrainer(agent=agent, envs=envs, config=config, device=device)
        history = trainer.train()
    finally:
        envs.close()

    # 学習後の評価を実行
    final_eval = evaluate_policy(
        agent=agent,
        env_id=config.env.env_id,
        num_episodes=config.eval.num_episodes,
        seed=config.seed + 10_000,
        deterministic=config.eval.deterministic,
        clip_obs=config.env.clip_obs,
        device=device,
    )

    # メトリクス履歴をJSONとCSV（プロット用生データ）の両方で保存（ルール5・7）
    records = [item.to_dict() for item in history]
    save_json(records, result_dir / "metrics_history.json")
    save_metrics_csv(records, result_dir / "metrics.csv")
    save_json(
        {
            "experiment_name": config.experiment_name,
            "seed": config.seed,
            "baseline_eval": baseline_eval.to_dict(),
            "final_eval": final_eval.to_dict(),
        },
        result_dir / "train_eval_comparison.json",
    )

    # チェックポイント保存（latest.pt および best.pt）
    ckpt_metadata = {
        "experiment_name": config.experiment_name,
        "env_id": config.env.env_id,
        "seed": config.seed,
        "total_timesteps": config.ppo.total_timesteps,
        "final_mean_return": final_eval.mean_return,
    }
    latest_path = agent.save_checkpoint(model_dir / "latest.pt", metadata=ckpt_metadata)
    best_path = agent.save_checkpoint(model_dir / "best.pt", metadata=ckpt_metadata)

    print(f"[完了] 実験名: {config.experiment_name}")
    print(f"  解決済み設定  : {resolved_cfg_path}")
    print(f"  モデル保存先  : {latest_path} / {best_path}")
    print(
        f"  評価リターン  : 学習前 {baseline_eval.mean_return:.2f} "
        f"-> 学習後 {final_eval.mean_return:.2f} (±{final_eval.std_return:.2f})"
    )


if __name__ == "__main__":
    main()
