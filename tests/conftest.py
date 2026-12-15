"""pytest 共通フィクスチャ定義."""

from __future__ import annotations

import pytest
import torch

from ppo_control.models.actor_critic import ActorCritic
from ppo_control.utils.config import (
    EnvConfig,
    EvalConfig,
    ExperimentConfig,
    ModelConfig,
    PPOConfig,
)


@pytest.fixture
def small_config() -> ExperimentConfig:
    """テストを高速に実行するための軽量な ExperimentConfig を返す."""
    return ExperimentConfig(
        experiment_name="pytest_smoke",
        seed=42,
        device="cpu",
        deterministic_torch=True,
        env=EnvConfig(env_id="Pendulum-v1", num_envs=2, gamma=0.99),
        model=ModelConfig(hidden_dim=16, num_hidden_layers=2),
        ppo=PPOConfig(
            total_timesteps=64,
            num_steps=16,
            learning_rate=1e-3,
            num_minibatches=2,
            update_epochs=2,
        ),
        eval=EvalConfig(num_episodes=2, deterministic=True),
    )


@pytest.fixture
def sample_agent() -> ActorCritic:
    """Pendulum-v1 互換（obs_dim=3, action_dim=1）のテスト用 ActorCritic を返す."""
    torch.manual_seed(0)
    return ActorCritic(obs_dim=3, action_dim=1, hidden_dim=16, num_hidden_layers=2)
