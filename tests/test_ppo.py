"""PPO アルゴリズム（GAE計算・説明分散・更新ステップ）のユニットテスト."""

from __future__ import annotations

import pytest
import torch

from ppo_control.algorithms.ppo import compute_explained_variance, compute_gae


def test_compute_gae_analytical_solution() -> None:
    """2ステップ・単一環境での GAE が手計算の解析解と一致することを確認する."""
    # r_0 = 1.0, r_1 = 2.0, V(s_0) = 0.5, V(s_1) = 1.0, V(s_2) = 0.0 (終了なし)
    rewards = torch.tensor([[1.0], [2.0]])
    dones = torch.tensor([[0.0], [0.0]])
    values = torch.tensor([[0.5], [1.0]])
    next_value = torch.tensor([0.0])
    next_done = torch.tensor([0.0])
    gamma = 0.9
    gae_lambda = 0.5

    advantages, returns = compute_gae(
        rewards=rewards,
        dones=dones,
        values=values,
        next_value=next_value,
        next_done=next_done,
        gamma=gamma,
        gae_lambda=gae_lambda,
    )

    # 解析解:
    # delta_1 = r_1 + gamma * V(s_2) - V(s_1) = 2.0 + 0.0 - 1.0 = 1.0
    # A_1 = delta_1 = 1.0
    # delta_0 = r_0 + gamma * V(s_1) - V(s_0) = 1.0 + 0.9 * 1.0 - 0.5 = 1.4
    # A_0 = delta_0 + gamma * lambda * A_1 = 1.4 + 0.9 * 0.5 * 1.0 = 1.85
    expected_adv = torch.tensor([[1.85], [1.0]])
    expected_ret = expected_adv + values

    assert torch.allclose(advantages, expected_adv, atol=1e-6)
    assert torch.allclose(returns, expected_ret, atol=1e-6)


def test_compute_gae_resets_at_episode_boundary() -> None:
    """エピソード境界（done=1.0）を跨いで未来の報酬が伝播しないことを確認する."""
    rewards = torch.tensor([[1.0], [100.0]])
    dones = torch.tensor([[0.0], [1.0]])  # step 1 の開始時に前エピソードが終了
    values = torch.tensor([[0.0], [0.0]])
    next_value = torch.tensor([0.0])
    next_done = torch.tensor([1.0])

    advantages, _ = compute_gae(
        rewards=rewards,
        dones=dones,
        values=values,
        next_value=next_value,
        next_done=next_done,
        gamma=0.99,
        gae_lambda=0.95,
    )

    # step 0 は step 1 開始時点で終了しているため、step 1 の報酬 100.0 は混入しない
    assert float(advantages[0, 0].item()) == pytest.approx(1.0, abs=1e-6)
    assert float(advantages[1, 0].item()) == pytest.approx(100.0, abs=1e-6)


@pytest.mark.parametrize(
    ("y_pred", "y_true", "expected"),
    [
        ([1.0, 2.0, 3.0], [1.0, 2.0, 3.0], 1.0),
        ([0.0, 0.0, 0.0], [1.0, 2.0, 3.0], 0.0),
        ([5.0, 5.0, 5.0], [5.0, 5.0, 5.0], 0.0),
    ],
)
def test_compute_explained_variance(
    y_pred: list[float], y_true: list[float], expected: float
) -> None:
    """説明分散の計算が完全予測・定数予測・分散ゼロのケースで正しいことを確認する."""
    ev = compute_explained_variance(torch.tensor(y_pred), torch.tensor(y_true))
    assert ev == pytest.approx(expected, abs=1e-6)
