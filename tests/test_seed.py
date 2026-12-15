"""乱数シード固定による再現性のユニットテスト."""

from __future__ import annotations

import random

import numpy as np
import pytest
import torch

from ppo_control.utils.seed import set_global_seed


def test_set_global_seed_reproducibility() -> None:
    """同一シードで Python / NumPy / PyTorch の乱数列が完全一致することを確認する."""
    set_global_seed(123)
    py_a = [random.random() for _ in range(5)]
    np_a = np.random.randn(5)
    torch_a = torch.randn(5)

    set_global_seed(123)
    py_b = [random.random() for _ in range(5)]
    np_b = np.random.randn(5)
    torch_b = torch.randn(5)

    assert py_a == py_b
    assert np.allclose(np_a, np_b)
    assert torch.allclose(torch_a, torch_b)


def test_negative_seed_raises_value_error() -> None:
    """負のシード値を渡した場合に ValueError となることを確認する."""
    with pytest.raises(ValueError):
        set_global_seed(-1)
