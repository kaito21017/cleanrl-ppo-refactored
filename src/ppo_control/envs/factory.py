"""Gymnasium 連続制御環境の構築ファクトリモジュール.

CleanRL の ``make_env`` をリファクタリングし、型ヒント・明示的シード管理・
観測/行動クリッピングを備えたベクトル環境および単体評価環境を提供する。
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import gymnasium as gym
import numpy as np

from ppo_control.utils.config import EnvConfig


def make_single_env(
    env_id: str,
    clip_obs: float = 10.0,
    record_stats: bool = True,
) -> Callable[[], gym.Env[Any, Any]]:
    """単一の連続制御環境を生成するファクトリ関数を返す.

    Args:
        env_id: Gymnasium の環境ID（例: "Pendulum-v1", "InvertedPendulum-v4"）。
        clip_obs: 観測値のクリッピング上限（[-clip_obs, clip_obs]）。
        record_stats: Trueの場合、エピソード報酬・長さを記録するラッパーを付与する。

    Returns:
        呼び出すと初期化済み ``gym.Env`` を返すクロージャ。
    """

    def _thunk() -> gym.Env[Any, Any]:
        env: gym.Env[Any, Any] = gym.make(env_id)
        if record_stats:
            env = gym.wrappers.RecordEpisodeStatistics(env)
        env = gym.wrappers.ClipAction(env)
        env = gym.wrappers.TransformObservation(
            env,
            lambda obs: np.clip(obs, -clip_obs, clip_obs).astype(np.float32),
            env.observation_space,
        )
        return env

    return _thunk


def make_vector_env(config: EnvConfig) -> gym.vector.SyncVectorEnv:
    """設定に基づいて並列ベクトル環境（SyncVectorEnv）を構築する.

    Args:
        config: 環境設定（EnvConfig）。

    Returns:
        連続行動空間を持つ ``SyncVectorEnv`` インスタンス。

    Raises:
        TypeError: 行動空間が連続空間（``gym.spaces.Box``）でない場合。
    """
    env_fns = [
        make_single_env(
            env_id=config.env_id,
            clip_obs=config.clip_obs,
            record_stats=True,
        )
        for _ in range(config.num_envs)
    ]
    envs = gym.vector.SyncVectorEnv(env_fns)

    if not isinstance(envs.single_action_space, gym.spaces.Box):
        envs.close()
        raise TypeError(
            f"連続行動空間 (Box) の環境のみサポートしています: {envs.single_action_space}"
        )
    return envs
