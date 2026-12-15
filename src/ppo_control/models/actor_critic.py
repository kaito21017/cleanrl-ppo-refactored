"""連続行動空間向け Actor-Critic ニューラルネットワークモジュール.

CleanRL の ``Agent`` クラスをリファクタリングし、直交初期化・型ヒント・
決定論的行動推論・チェックポイントの保存/復元機能を提供する。
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import Tensor, nn
from torch.distributions.normal import Normal


def init_orthogonal_linear(
    layer: nn.Linear,
    std: float = float(np.sqrt(2.0)),
    bias_const: float = 0.0,
) -> nn.Linear:
    """線形層の重みを直交初期化し、バイアスを定数初期化する.

    PPO における標準的な初期化手法（CleanRL / OpenAI Baselines 準拠）。

    Args:
        layer: 初期化対象の ``nn.Linear`` 層。
        std: 直交初期化のゲイン（標準偏差スケール）。
        bias_const: バイアスの初期値。

    Returns:
        初期化済みの ``nn.Linear`` 層。
    """
    nn.init.orthogonal_(layer.weight, gain=std)
    nn.init.constant_(layer.bias, bias_const)
    return layer


def _build_mlp(
    input_dim: int,
    hidden_dim: int,
    num_hidden_layers: int,
    output_dim: int,
    output_std: float,
) -> nn.Sequential:
    """Tanh 活性化関数を持つ多層パーセプトロン（MLP）を構築する."""
    layers: list[nn.Module] = []
    in_features = input_dim
    for _ in range(num_hidden_layers):
        layers.append(init_orthogonal_linear(nn.Linear(in_features, hidden_dim)))
        layers.append(nn.Tanh())
        in_features = hidden_dim
    layers.append(init_orthogonal_linear(nn.Linear(in_features, output_dim), std=output_std))
    return nn.Sequential(*layers)


class ActorCritic(nn.Module):
    """連続行動空間向け PPO Actor-Critic モデル.

    ガウス分布方策（状態依存の平均 + 学習可能な対数標準偏差）と
    状態価値関数 V(s) を独立した MLP で推定する。
    """

    def __init__(
        self,
        obs_dim: int,
        action_dim: int,
        hidden_dim: int = 64,
        num_hidden_layers: int = 2,
    ) -> None:
        """ActorCritic モデルを初期化する.

        Args:
            obs_dim: 観測空間の次元数。
            action_dim: 行動空間の次元数。
            hidden_dim: 各隠れ層のユニット数。
            num_hidden_layers: 隠れ層の数。

        Raises:
            ValueError: 次元数や層数が1未満の場合。
        """
        super().__init__()
        if obs_dim < 1 or action_dim < 1:
            raise ValueError(
                f"obs_dim ({obs_dim}) と action_dim ({action_dim}) は1以上が必要です"
            )
        if hidden_dim < 1 or num_hidden_layers < 1:
            raise ValueError(
                f"hidden_dim ({hidden_dim}) と num_hidden_layers "
                f"({num_hidden_layers}) は1以上が必要です"
            )

        self.obs_dim = obs_dim
        self.action_dim = action_dim
        self.hidden_dim = hidden_dim
        self.num_hidden_layers = num_hidden_layers

        # Critic ネットワーク: 状態価値 V(s) を出力（最終層 std=1.0）
        self.critic = _build_mlp(
            input_dim=obs_dim,
            hidden_dim=hidden_dim,
            num_hidden_layers=num_hidden_layers,
            output_dim=1,
            output_std=1.0,
        )
        # Actor ネットワーク: 行動分布の平均を出力（最終層 std=0.01 で初期方策を安定化）
        self.actor_mean = _build_mlp(
            input_dim=obs_dim,
            hidden_dim=hidden_dim,
            num_hidden_layers=num_hidden_layers,
            output_dim=action_dim,
            output_std=0.01,
        )
        # 行動分布の対数標準偏差（状態非依存の学習パラメータ）
        self.actor_logstd = nn.Parameter(torch.zeros(1, action_dim))

    def get_value(self, obs: Tensor) -> Tensor:
        """状態価値 V(s) を推定する.

        Args:
            obs: 観測テンソル。形状は ``(batch_size, obs_dim)``。

        Returns:
            状態価値テンソル。形状は ``(batch_size, 1)``。
        """
        return self.critic(obs)

    def get_action_and_value(
        self,
        obs: Tensor,
        action: Tensor | None = None,
        deterministic: bool = False,
    ) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        """行動・対数確率・エントロピー・状態価値をまとめて計算する.

        Args:
            obs: 観測テンソル。形状は ``(batch_size, obs_dim)``。
            action: 評価対象の行動テンソル（学習更新時）。None の場合は方策からサンプル。
            deterministic: True の場合、サンプリングせず分布の平均を行動として返す。

        Returns:
            ``(action, log_prob, entropy, value)`` のタプル。
            - action: ``(batch_size, action_dim)``
            - log_prob: ``(batch_size,)``
            - entropy: ``(batch_size,)``
            - value: ``(batch_size, 1)``
        """
        action_mean = self.actor_mean(obs)
        action_logstd = self.actor_logstd.expand_as(action_mean)
        action_std = torch.exp(action_logstd)
        dist = Normal(action_mean, action_std)

        if action is None:
            action = action_mean if deterministic else dist.sample()

        log_prob = dist.log_prob(action).sum(dim=-1)
        entropy = dist.entropy().sum(dim=-1)
        value = self.critic(obs)
        return action, log_prob, entropy, value

    def save_checkpoint(
        self,
        path: str | Path,
        metadata: dict[str, Any] | None = None,
    ) -> Path:
        """モデル重みと構造メタデータをチェックポイントファイルとして保存する.

        Args:
            path: 保存先ファイルパス（例: ``models/exp/best.pt``）。
            metadata: 学習ステップや評価スコア等の付加情報。

        Returns:
            保存したファイルの Path。
        """
        out_path = Path(path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        payload: dict[str, Any] = {
            "model_kwargs": {
                "obs_dim": self.obs_dim,
                "action_dim": self.action_dim,
                "hidden_dim": self.hidden_dim,
                "num_hidden_layers": self.num_hidden_layers,
            },
            "state_dict": self.state_dict(),
            "metadata": metadata or {},
        }
        torch.save(payload, out_path)
        return out_path

    @classmethod
    def load_checkpoint(
        cls,
        path: str | Path,
        device: torch.device | str = "cpu",
    ) -> tuple[ActorCritic, dict[str, Any]]:
        """チェックポイントから ActorCritic モデルとメタデータを復元する.

        Args:
            path: チェックポイントファイルのパス。
            device: ロード先デバイス。

        Returns:
            ``(復元済みモデル, メタデータ辞書)`` のタプル。

        Raises:
            FileNotFoundError: チェックポイントが存在しない場合。
        """
        ckpt_path = Path(path)
        if not ckpt_path.exists():
            raise FileNotFoundError(f"チェックポイントが見つかりません: {ckpt_path}")

        payload = torch.load(ckpt_path, map_location=device, weights_only=True)
        model = cls(**payload["model_kwargs"]).to(device)
        model.load_state_dict(payload["state_dict"])
        metadata: dict[str, Any] = payload.get("metadata", {})
        return model, metadata
