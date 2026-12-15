"""学習・保存・評価・再現性の一連フローを検証する統合スモークテスト."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from ppo_control.algorithms.ppo import PPOTrainer
from ppo_control.envs.factory import make_vector_env
from ppo_control.evaluation.evaluator import evaluate_policy
from ppo_control.models.actor_critic import ActorCritic
from ppo_control.utils.config import ExperimentConfig
from ppo_control.utils.io import load_metrics_csv, save_json, save_metrics_csv
from ppo_control.utils.seed import set_global_seed


def _run_short_training(
    config: ExperimentConfig,
) -> tuple[ActorCritic, list[dict[str, object]]]:
    """テスト用の短時間学習を実行し、学習済みモデルとメトリクス辞書列を返す."""
    set_global_seed(config.seed, deterministic_torch=True)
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
        trainer = PPOTrainer(
            agent=agent,
            envs=envs,
            config=config,
            device=torch.device("cpu"),
        )
        history = trainer.train()
    finally:
        envs.close()

    return agent, [m.to_dict() for m in history]


def test_end_to_end_training_eval_and_io(
    tmp_path: Path, small_config: ExperimentConfig
) -> None:
    """学習・保存復元・評価・CSV/JSON出力の一連フローが正常完了することを確認する."""
    agent, records = _run_short_training(small_config)
    assert len(records) == small_config.num_iterations

    # CSV/JSON 保存と再読込の検証
    csv_path = save_metrics_csv(records, tmp_path / "metrics.csv")
    json_path = save_json(records, tmp_path / "metrics_history.json")
    assert csv_path.exists()
    assert json_path.exists()
    loaded_rows = load_metrics_csv(csv_path)
    assert len(loaded_rows) == len(records)

    # チェックポイント復元と階層的評価レポートの検証
    ckpt_path = agent.save_checkpoint(tmp_path / "best.pt")
    restored, _ = ActorCritic.load_checkpoint(ckpt_path)
    report = evaluate_policy(
        agent=restored,
        env_id=small_config.env.env_id,
        num_episodes=small_config.eval.num_episodes,
        seed=999,
        deterministic=True,
    )
    assert report.num_episodes == small_config.eval.num_episodes
    assert len(report.episodes) == small_config.eval.num_episodes
    assert report.min_return <= report.mean_return <= report.max_return


def test_training_is_reproducible_with_same_seed(
    small_config: ExperimentConfig,
) -> None:
    """同一シードで2回学習した結果の重みとメトリクスが一致することを確認する."""
    agent_a, records_a = _run_short_training(small_config)
    agent_b, records_b = _run_short_training(small_config)

    assert records_a == records_b
    for p_a, p_b in zip(agent_a.parameters(), agent_b.parameters(), strict=True):
        assert torch.allclose(p_a, p_b)
