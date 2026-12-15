"""ActorCritic モデルの形状・決定論的推論・チェックポイントI/Oのテスト."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch

from ppo_control.models.actor_critic import ActorCritic


@pytest.mark.parametrize(
    ("batch_size", "obs_dim", "action_dim"),
    [
        (1, 3, 1),
        (8, 11, 3),
        (16, 17, 6),
    ],
)
def test_actor_critic_output_shapes(batch_size: int, obs_dim: int, action_dim: int) -> None:
    """様々な観測・行動次元に対して出力テンソル形状が仕様通りであることを確認する."""
    agent = ActorCritic(obs_dim=obs_dim, action_dim=action_dim, hidden_dim=32)
    obs = torch.randn(batch_size, obs_dim)

    action, log_prob, entropy, value = agent.get_action_and_value(obs)
    assert action.shape == (batch_size, action_dim)
    assert log_prob.shape == (batch_size,)
    assert entropy.shape == (batch_size,)
    assert value.shape == (batch_size, 1)


def test_deterministic_action_equals_actor_mean(sample_agent: ActorCritic) -> None:
    """deterministic=True の出力が actor_mean の出力と一致することを確認する."""
    obs = torch.randn(4, sample_agent.obs_dim)
    action, _, _, _ = sample_agent.get_action_and_value(obs, deterministic=True)
    expected_mean = sample_agent.actor_mean(obs)
    assert torch.allclose(action, expected_mean)


def test_checkpoint_save_and_load_roundtrip(tmp_path: Path, sample_agent: ActorCritic) -> None:
    """チェックポイント保存・復元後に完全一致する推論結果を返すことを確認する."""
    ckpt_path = tmp_path / "checkpoints" / "best.pt"
    metadata = {"env_id": "Pendulum-v1", "seed": 42}
    sample_agent.save_checkpoint(ckpt_path, metadata=metadata)

    restored, loaded_meta = ActorCritic.load_checkpoint(ckpt_path, device="cpu")
    assert loaded_meta == metadata

    obs = torch.randn(5, sample_agent.obs_dim)
    with torch.no_grad():
        a1, _, _, v1 = sample_agent.get_action_and_value(obs, deterministic=True)
        a2, _, _, v2 = restored.get_action_and_value(obs, deterministic=True)
    assert torch.allclose(a1, a2)
    assert torch.allclose(v1, v2)


def test_invalid_dimensions_raise_value_error() -> None:
    """0以下の次元数を指定した際に ValueError となることを確認する."""
    with pytest.raises(ValueError):
        ActorCritic(obs_dim=0, action_dim=1)
    with pytest.raises(ValueError):
        ActorCritic(obs_dim=3, action_dim=0)
