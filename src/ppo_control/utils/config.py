"""実験設定（Config）の定義・読み込み・検証・保存モジュール.

YAMLファイルから型安全な dataclass として実験パラメータを読み込み、
バリデーションを行った上で実行時の解決済み設定（resolved_config.yaml）を保存できる。
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import yaml


@dataclass(frozen=True)
class EnvConfig:
    """強化学習環境に関する設定."""

    env_id: str = "Pendulum-v1"
    num_envs: int = 4
    gamma: float = 0.99
    clip_obs: float = 10.0
    clip_reward: float = 10.0

    def validate(self) -> None:
        """設定値の妥当性を検証する."""
        if not self.env_id:
            raise ValueError("env_id は空文字にできません")
        if self.num_envs < 1:
            raise ValueError(f"num_envs は1以上を指定してください: {self.num_envs}")
        if not (0.0 < self.gamma <= 1.0):
            raise ValueError(f"gamma は (0, 1] の範囲で指定してください: {self.gamma}")
        if self.clip_obs <= 0.0:
            raise ValueError(f"clip_obs は正の値を指定してください: {self.clip_obs}")
        if self.clip_reward <= 0.0:
            raise ValueError(f"clip_reward は正の値を指定してください: {self.clip_reward}")


@dataclass(frozen=True)
class ModelConfig:
    """Actor-Critic ネットワーク構造に関する設定."""

    hidden_dim: int = 64
    num_hidden_layers: int = 2

    def validate(self) -> None:
        """設定値の妥当性を検証する."""
        if self.hidden_dim < 1:
            raise ValueError(f"hidden_dim は1以上を指定してください: {self.hidden_dim}")
        if self.num_hidden_layers < 1:
            raise ValueError(
                f"num_hidden_layers は1以上を指定してください: {self.num_hidden_layers}"
            )


@dataclass(frozen=True)
class PPOConfig:
    """PPOアルゴリズムおよび学習スケジュールに関する設定."""

    total_timesteps: int = 20_480
    num_steps: int = 256
    learning_rate: float = 3e-4
    anneal_lr: bool = True
    gae_lambda: float = 0.95
    num_minibatches: int = 16
    update_epochs: int = 10
    norm_adv: bool = True
    clip_coef: float = 0.2
    clip_vloss: bool = True
    ent_coef: float = 0.0
    vf_coef: float = 0.5
    max_grad_norm: float = 0.5
    target_kl: float | None = None

    def validate(self) -> None:
        """設定値の妥当性を検証する."""
        if self.total_timesteps < 1:
            raise ValueError(
                f"total_timesteps は1以上を指定してください: {self.total_timesteps}"
            )
        if self.num_steps < 1:
            raise ValueError(f"num_steps は1以上を指定してください: {self.num_steps}")
        if self.learning_rate <= 0.0:
            raise ValueError(f"learning_rate は正の値を指定してください: {self.learning_rate}")
        if not (0.0 <= self.gae_lambda <= 1.0):
            raise ValueError(
                f"gae_lambda は [0, 1] の範囲で指定してください: {self.gae_lambda}"
            )
        if self.num_minibatches < 1:
            raise ValueError(
                f"num_minibatches は1以上を指定してください: {self.num_minibatches}"
            )
        if self.update_epochs < 1:
            raise ValueError(f"update_epochs は1以上を指定してください: {self.update_epochs}")
        if self.clip_coef <= 0.0:
            raise ValueError(f"clip_coef は正の値を指定してください: {self.clip_coef}")
        if self.max_grad_norm <= 0.0:
            raise ValueError(f"max_grad_norm は正の値を指定してください: {self.max_grad_norm}")
        if self.target_kl is not None and self.target_kl <= 0.0:
            raise ValueError(f"target_kl は正の値を指定してください: {self.target_kl}")


@dataclass(frozen=True)
class EvalConfig:
    """評価ロールアウトに関する設定."""

    num_episodes: int = 10
    deterministic: bool = True

    def validate(self) -> None:
        """設定値の妥当性を検証する."""
        if self.num_episodes < 1:
            raise ValueError(f"num_episodes は1以上を指定してください: {self.num_episodes}")


@dataclass(frozen=True)
class ExperimentConfig:
    """実験全体の統合設定."""

    experiment_name: str = "pendulum_default"
    seed: int = 42
    device: str = "cpu"
    deterministic_torch: bool = True
    output_dir: str = "results"
    model_dir: str = "models"
    env: EnvConfig = field(default_factory=EnvConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    ppo: PPOConfig = field(default_factory=PPOConfig)
    eval: EvalConfig = field(default_factory=EvalConfig)

    @property
    def batch_size(self) -> int:
        """1回のロールアウトで収集する総遷移数（num_envs * num_steps）."""
        return self.env.num_envs * self.ppo.num_steps

    @property
    def minibatch_size(self) -> int:
        """1ミニバッチあたりのサンプル数."""
        return self.batch_size // self.ppo.num_minibatches

    @property
    def num_iterations(self) -> int:
        """総イテレーション（ロールアウト＋更新サイクル）数."""
        return max(1, self.ppo.total_timesteps // self.batch_size)

    def validate(self) -> None:
        """全サブ設定と整合性を検証する."""
        if not self.experiment_name:
            raise ValueError("experiment_name は空文字にできません")
        if self.seed < 0:
            raise ValueError(f"seed は0以上を指定してください: {self.seed}")
        self.env.validate()
        self.model.validate()
        self.ppo.validate()
        self.eval.validate()
        if self.batch_size < self.ppo.num_minibatches:
            raise ValueError(
                f"batch_size ({self.batch_size}) は num_minibatches "
                f"({self.ppo.num_minibatches}) 以上である必要があります"
            )

    def to_dict(self) -> dict[str, Any]:
        """辞書形式へ変換する."""
        return asdict(self)


def load_config(path: str | Path) -> ExperimentConfig:
    """YAMLファイルから ExperimentConfig を読み込み、検証して返す.

    Args:
        path: 設定YAMLファイルのパス。

    Returns:
        検証済みの ExperimentConfig インスタンス。

    Raises:
        FileNotFoundError: ファイルが存在しない場合。
        ValueError: YAML内容が辞書でない場合、またはバリデーションエラー時。
    """
    config_path = Path(path)
    if not config_path.exists():
        raise FileNotFoundError(f"設定ファイルが見つかりません: {config_path}")

    with config_path.open("r", encoding="utf-8") as fp:
        raw: Any = yaml.safe_load(fp) or {}

    if not isinstance(raw, dict):
        raise ValueError(f"設定YAMLのルートはマッピングである必要があります: {config_path}")

    env_cfg = EnvConfig(**raw.get("env", {}))
    model_cfg = ModelConfig(**raw.get("model", {}))
    ppo_cfg = PPOConfig(**raw.get("ppo", {}))
    eval_cfg = EvalConfig(**raw.get("eval", {}))

    top_level = {
        key: value for key, value in raw.items() if key not in {"env", "model", "ppo", "eval"}
    }
    config = ExperimentConfig(
        **top_level,
        env=env_cfg,
        model=model_cfg,
        ppo=ppo_cfg,
        eval=eval_cfg,
    )
    config.validate()
    return config


def save_resolved_config(config: ExperimentConfig, path: str | Path) -> Path:
    """解決済みの実験設定を YAML ファイルとして保存する.

    Args:
        config: 保存する ExperimentConfig。
        path: 出力先のYAMLファイルパス。

    Returns:
        保存したファイルの Path オブジェクト。
    """
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as fp:
        yaml.safe_dump(
            config.to_dict(),
            fp,
            allow_unicode=True,
            sort_keys=False,
        )
    return out_path
