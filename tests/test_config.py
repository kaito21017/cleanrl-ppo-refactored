"""ExperimentConfig の読み込み・バリデーション・保存に関するユニットテスト."""

from __future__ import annotations

from pathlib import Path

import pytest

from ppo_control.utils.config import (
    EnvConfig,
    ExperimentConfig,
    PPOConfig,
    load_config,
    save_resolved_config,
)


def test_load_default_yaml_config() -> None:
    """リポジトリ標準の YAML 設定が正常に読み込めることを確認する."""
    cfg = load_config(Path("configs/pendulum_default.yaml"))
    assert cfg.experiment_name == "pendulum_default"
    assert cfg.env.env_id == "Pendulum-v1"
    assert cfg.batch_size == cfg.env.num_envs * cfg.ppo.num_steps
    assert cfg.num_iterations >= 1


def test_save_and_reload_resolved_config(
    tmp_path: Path, small_config: ExperimentConfig
) -> None:
    """save_resolved_config で書き出した YAML を再読込して完全一致することを確認する."""
    out_file = tmp_path / "resolved_config.yaml"
    save_resolved_config(small_config, out_file)

    reloaded = load_config(out_file)
    assert reloaded == small_config


def test_load_missing_config_raises(tmp_path: Path) -> None:
    """存在しない設定ファイルを指定した際に FileNotFoundError となることを確認する."""
    with pytest.raises(FileNotFoundError):
        load_config(tmp_path / "nonexistent.yaml")


@pytest.mark.parametrize(
    ("gamma", "num_envs", "learning_rate", "clip_coef"),
    [
        (0.0, 2, 1e-3, 0.2),
        (1.5, 2, 1e-3, 0.2),
        (0.99, 0, 1e-3, 0.2),
        (0.99, 2, -1e-3, 0.2),
        (0.99, 2, 1e-3, 0.0),
    ],
)
def test_invalid_hyperparameters_raise_value_error(
    gamma: float,
    num_envs: int,
    learning_rate: float,
    clip_coef: float,
) -> None:
    """不正なハイパーパラメータの組み合わせで ValueError が発生することを確認する."""
    cfg = ExperimentConfig(
        env=EnvConfig(num_envs=num_envs, gamma=gamma),
        ppo=PPOConfig(learning_rate=learning_rate, clip_coef=clip_coef),
    )
    with pytest.raises(ValueError):
        cfg.validate()
