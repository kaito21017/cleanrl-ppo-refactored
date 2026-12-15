"""学習済み方策の評価モジュール.

Sandve+ (2013) のルール8（階層的な解析結果の保存）に基づき、
全体サマリー（平均・標準偏差・最小・最大）だけでなく、
全エピソード個別のリターン・ステップ数・シードを記録した構造化結果を返す。
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

import numpy as np
import torch

from ppo_control.envs.factory import make_single_env
from ppo_control.models.actor_critic import ActorCritic


@dataclass(frozen=True)
class EpisodeResult:
    """単一評価エピソードの詳細結果."""

    episode_index: int
    episode_seed: int
    total_return: float
    length: int


@dataclass(frozen=True)
class EvaluationReport:
    """階層的評価レポート（サマリー + 全エピソード詳細）."""

    env_id: str
    num_episodes: int
    deterministic: bool
    mean_return: float
    std_return: float
    min_return: float
    max_return: float
    mean_length: float
    episodes: list[EpisodeResult]

    def to_dict(self) -> dict[str, Any]:
        """JSON保存可能な辞書へ変換する."""
        return asdict(self)


def evaluate_policy(
    agent: ActorCritic,
    env_id: str,
    num_episodes: int = 10,
    seed: int = 1000,
    deterministic: bool = True,
    clip_obs: float = 10.0,
    device: torch.device | str = "cpu",
) -> EvaluationReport:
    """学習済み ActorCritic 方策を独立した評価環境でロールアウト評価する.

    Args:
        agent: 評価対象の ActorCritic モデル。
        env_id: 評価する Gymnasium 環境ID。
        num_episodes: 評価エピソード数。
        seed: 評価用ベースシード（各エピソードは ``seed + i`` を使用）。
        deterministic: True の場合、方策の平均値を用いて決定論的に行動する。
        clip_obs: 観測値クリッピング上限。
        device: 推論デバイス。

    Returns:
        全体サマリーと全エピソード詳細を含む ``EvaluationReport``。

    Raises:
        ValueError: num_episodes が1未満の場合。
    """
    if num_episodes < 1:
        raise ValueError(f"num_episodes は1以上を指定してください: {num_episodes}")

    eval_device = torch.device(device)
    agent.eval()
    env = make_single_env(env_id=env_id, clip_obs=clip_obs, record_stats=False)()

    episode_results: list[EpisodeResult] = []
    try:
        for ep_idx in range(num_episodes):
            ep_seed = seed + ep_idx
            obs, _ = env.reset(seed=ep_seed)
            done = False
            ep_return = 0.0
            ep_len = 0

            while not done:
                obs_tensor = torch.as_tensor(
                    obs, dtype=torch.float32, device=eval_device
                ).unsqueeze(0)
                with torch.no_grad():
                    action, _, _, _ = agent.get_action_and_value(
                        obs_tensor, deterministic=deterministic
                    )
                obs, reward, terminated, truncated, _ = env.step(
                    action.squeeze(0).cpu().numpy()
                )
                ep_return += float(reward)
                ep_len += 1
                done = bool(terminated or truncated)

            episode_results.append(
                EpisodeResult(
                    episode_index=ep_idx,
                    episode_seed=ep_seed,
                    total_return=ep_return,
                    length=ep_len,
                )
            )
    finally:
        env.close()

    returns = np.array([ep.total_return for ep in episode_results], dtype=np.float64)
    lengths = np.array([ep.length for ep in episode_results], dtype=np.float64)

    return EvaluationReport(
        env_id=env_id,
        num_episodes=num_episodes,
        deterministic=deterministic,
        mean_return=float(np.mean(returns)),
        std_return=float(np.std(returns)),
        min_return=float(np.min(returns)),
        max_return=float(np.max(returns)),
        mean_length=float(np.mean(lengths)),
        episodes=episode_results,
    )
