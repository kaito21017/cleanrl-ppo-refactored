"""乱数シード固定ユーティリティモジュール.

Python標準ライブラリ・NumPy・PyTorchの乱数生成器を一括固定し、
強化学習実験の再現性（Sandve+ 2013 ルール6）を担保する。
"""

from __future__ import annotations

import os
import random

import numpy as np
import torch


def set_global_seed(seed: int, deterministic_torch: bool = True) -> None:
    """すべての主要乱数生成器のシードを固定する.

    Args:
        seed: 固定する乱数シード値（0以上の整数）。
        deterministic_torch: Trueの場合、PyTorchの決定論的アルゴリズムを有効化する。

    Raises:
        ValueError: seed が負の整数の場合。
    """
    if seed < 0:
        raise ValueError(f"seed は0以上の整数を指定してください: {seed}")

    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)

    if deterministic_torch:
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def resolve_device(device: str) -> torch.device:
    """設定文字列から実行デバイスを解決する.

    Args:
        device: "auto", "cpu", "cuda", "mps" などのデバイス指定。

    Returns:
        解決された torch.device オブジェクト。
    """
    if device == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")
    return torch.device(device)
