"""PPO（Proximal Policy Optimization）アルゴリズム実装モジュール.

CleanRL の ``ppo_continuous_action.py`` の中核アルゴリズムを、
ロールアウトバッファ・GAE計算関数・PPO更新ステップ・トレーナーに責務分離した実装。
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

import gymnasium as gym
import numpy as np
import torch
from torch import Tensor, nn, optim

from ppo_control.models.actor_critic import ActorCritic
from ppo_control.utils.config import ExperimentConfig


@dataclass(frozen=True)
class UpdateMetrics:
    """1回のPPO更新サイクルで得られる診断メトリクス."""

    iteration: int
    global_step: int
    learning_rate: float
    policy_loss: float
    value_loss: float
    entropy: float
    approx_kl: float
    clip_fraction: float
    explained_variance: float
    mean_episodic_return: float | None = None
    mean_episodic_length: float | None = None

    def to_dict(self) -> dict[str, Any]:
        """メトリクスを辞書に変換する."""
        return asdict(self)


def compute_gae(
    rewards: Tensor,
    dones: Tensor,
    values: Tensor,
    next_value: Tensor,
    next_done: Tensor,
    gamma: float,
    gae_lambda: float,
) -> tuple[Tensor, Tensor]:
    """Generalized Advantage Estimation (GAE) によりアドバンテージとリターンを計算する.

    Args:
        rewards: 報酬テンソル ``(num_steps, num_envs)``。
        dones: 各ステップ開始時点の終了フラグ ``(num_steps, num_envs)``。
        values: 各ステップの状態価値推定 ``(num_steps, num_envs)``。
        next_value: 最終ステップ後のブートストラップ価値 ``(num_envs,)``。
        next_done: 最終ステップ後の終了フラグ ``(num_envs,)``。
        gamma: 割引率。
        gae_lambda: GAE の平滑化係数 λ。

    Returns:
        ``(advantages, returns)`` のタプル。いずれも形状 ``(num_steps, num_envs)``。
    """
    num_steps = rewards.shape[0]
    advantages = torch.zeros_like(rewards)
    last_gae_lam = torch.zeros_like(next_value)

    for step in reversed(range(num_steps)):
        if step == num_steps - 1:
            next_nonterminal = 1.0 - next_done
            next_values = next_value
        else:
            next_nonterminal = 1.0 - dones[step + 1]
            next_values = values[step + 1]

        delta = rewards[step] + gamma * next_values * next_nonterminal - values[step]
        last_gae_lam = delta + gamma * gae_lambda * next_nonterminal * last_gae_lam
        advantages[step] = last_gae_lam

    returns = advantages + values
    return advantages, returns


def compute_explained_variance(y_pred: Tensor, y_true: Tensor) -> float:
    """価値関数の説明分散（Explained Variance）を計算する.

    1.0 に近いほど価値関数がリターンを正確に予測できていることを示す。

    Args:
        y_pred: 予測値（状態価値推定）の1次元テンソル。
        y_true: 正解値（リターン）の1次元テンソル。

    Returns:
        説明分散のスカラー値。分散が0の場合は 0.0 を返す。
    """
    var_y = torch.var(y_true, unbiased=False)
    if float(var_y.item()) < 1e-12:
        return 0.0
    ev = 1.0 - torch.var(y_true - y_pred, unbiased=False) / var_y
    return float(ev.item())


class RolloutBuffer:
    """オンポリシー学習用のロールアウト遷移バッファ."""

    def __init__(
        self,
        num_steps: int,
        num_envs: int,
        obs_dim: int,
        action_dim: int,
        device: torch.device,
    ) -> None:
        """バッファテンソルを確保して初期化する."""
        self.num_steps = num_steps
        self.num_envs = num_envs
        self.obs_dim = obs_dim
        self.action_dim = action_dim
        self.device = device

        self.obs = torch.zeros((num_steps, num_envs, obs_dim), device=device)
        self.actions = torch.zeros((num_steps, num_envs, action_dim), device=device)
        self.logprobs = torch.zeros((num_steps, num_envs), device=device)
        self.rewards = torch.zeros((num_steps, num_envs), device=device)
        self.dones = torch.zeros((num_steps, num_envs), device=device)
        self.values = torch.zeros((num_steps, num_envs), device=device)

    def store(
        self,
        step: int,
        obs: Tensor,
        action: Tensor,
        logprob: Tensor,
        reward: Tensor,
        done: Tensor,
        value: Tensor,
    ) -> None:
        """指定ステップの遷移データをバッファへ格納する."""
        self.obs[step] = obs
        self.actions[step] = action
        self.logprobs[step] = logprob
        self.rewards[step] = reward
        self.dones[step] = done
        self.values[step] = value


class PPOTrainer:
    """連続行動空間向け PPO の学習オーケストレータ."""

    def __init__(
        self,
        agent: ActorCritic,
        envs: gym.vector.SyncVectorEnv,
        config: ExperimentConfig,
        device: torch.device,
    ) -> None:
        """トレーナーを初期化する.

        Args:
            agent: 学習対象の ActorCritic モデル。
            envs: 並列ベクトル環境。
            config: 実験設定。
            device: 計算デバイス。
        """
        self.agent = agent.to(device)
        self.envs = envs
        self.config = config
        self.device = device

        self.optimizer = optim.Adam(
            self.agent.parameters(),
            lr=config.ppo.learning_rate,
            eps=1e-5,
        )
        self.buffer = RolloutBuffer(
            num_steps=config.ppo.num_steps,
            num_envs=config.env.num_envs,
            obs_dim=agent.obs_dim,
            action_dim=agent.action_dim,
            device=device,
        )

    def _anneal_learning_rate(self, iteration: int, num_iterations: int) -> float:
        """学習率を線形減衰させ、現在の学習率を返す."""
        if not self.config.ppo.anneal_lr:
            return self.config.ppo.learning_rate
        frac = 1.0 - (iteration - 1.0) / max(1, num_iterations)
        lr_now = frac * self.config.ppo.learning_rate
        self.optimizer.param_groups[0]["lr"] = lr_now
        return float(lr_now)

    def update_from_buffer(
        self,
        advantages: Tensor,
        returns: Tensor,
        iteration: int,
        global_step: int,
        learning_rate: float,
        episodic_returns: list[float],
        episodic_lengths: list[float],
    ) -> UpdateMetrics:
        """収集済みバッファから複数エポックのPPOミニバッチ更新を実行する."""
        cfg = self.config.ppo
        batch_size = self.config.batch_size
        minibatch_size = self.config.minibatch_size

        b_obs = self.buffer.obs.reshape((-1, self.agent.obs_dim))
        b_logprobs = self.buffer.logprobs.reshape(-1)
        b_actions = self.buffer.actions.reshape((-1, self.agent.action_dim))
        b_advantages = advantages.reshape(-1)
        b_returns = returns.reshape(-1)
        b_values = self.buffer.values.reshape(-1)

        indices = np.arange(batch_size)
        clip_fracs: list[float] = []
        pg_loss = torch.tensor(0.0, device=self.device)
        v_loss = torch.tensor(0.0, device=self.device)
        entropy_loss = torch.tensor(0.0, device=self.device)
        approx_kl = torch.tensor(0.0, device=self.device)

        for _ in range(cfg.update_epochs):
            np.random.shuffle(indices)
            for start in range(0, batch_size, minibatch_size):
                end = start + minibatch_size
                mb_idx = indices[start:end]

                _, new_logprob, entropy, new_value = self.agent.get_action_and_value(
                    b_obs[mb_idx],
                    action=b_actions[mb_idx],
                )
                log_ratio = new_logprob - b_logprobs[mb_idx]
                ratio = log_ratio.exp()

                with torch.no_grad():
                    # KLダイバージェンス近似（Schulman 2020 推奨の近似式）
                    approx_kl = ((ratio - 1.0) - log_ratio).mean()
                    clip_fracs.append(
                        float(((ratio - 1.0).abs() > cfg.clip_coef).float().mean().item())
                    )

                mb_advantages = b_advantages[mb_idx]
                if cfg.norm_adv:
                    mb_advantages = (mb_advantages - mb_advantages.mean()) / (
                        mb_advantages.std(unbiased=False) + 1e-8
                    )

                # クリッピング付き方策勾配損失
                pg_loss1 = -mb_advantages * ratio
                pg_loss2 = -mb_advantages * torch.clamp(
                    ratio, 1.0 - cfg.clip_coef, 1.0 + cfg.clip_coef
                )
                pg_loss = torch.max(pg_loss1, pg_loss2).mean()

                # 価値関数損失（オプションでクリッピング適用）
                new_value_flat = new_value.view(-1)
                if cfg.clip_vloss:
                    v_loss_unclipped = (new_value_flat - b_returns[mb_idx]) ** 2
                    v_clipped = b_values[mb_idx] + torch.clamp(
                        new_value_flat - b_values[mb_idx],
                        -cfg.clip_coef,
                        cfg.clip_coef,
                    )
                    v_loss_clipped = (v_clipped - b_returns[mb_idx]) ** 2
                    v_loss = 0.5 * torch.max(v_loss_unclipped, v_loss_clipped).mean()
                else:
                    v_loss = 0.5 * ((new_value_flat - b_returns[mb_idx]) ** 2).mean()

                entropy_loss = entropy.mean()
                loss = pg_loss - cfg.ent_coef * entropy_loss + cfg.vf_coef * v_loss

                self.optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(self.agent.parameters(), cfg.max_grad_norm)
                self.optimizer.step()

            if cfg.target_kl is not None and float(approx_kl.item()) > cfg.target_kl:
                break

        ev = compute_explained_variance(b_values, b_returns)
        mean_ret = float(np.mean(episodic_returns)) if episodic_returns else None
        mean_len = float(np.mean(episodic_lengths)) if episodic_lengths else None

        return UpdateMetrics(
            iteration=iteration,
            global_step=global_step,
            learning_rate=learning_rate,
            policy_loss=float(pg_loss.item()),
            value_loss=float(v_loss.item()),
            entropy=float(entropy_loss.item()),
            approx_kl=float(approx_kl.item()),
            clip_fraction=float(np.mean(clip_fracs)) if clip_fracs else 0.0,
            explained_variance=ev,
            mean_episodic_return=mean_ret,
            mean_episodic_length=mean_len,
        )

    def train(self) -> list[UpdateMetrics]:
        """設定された総ステップ数までPPO学習を実行し、各イテレーションの履歴を返す."""
        num_iterations = self.config.num_iterations
        next_obs_np, _ = self.envs.reset(seed=self.config.seed)
        next_obs = torch.as_tensor(next_obs_np, dtype=torch.float32, device=self.device)
        next_done = torch.zeros(self.config.env.num_envs, device=self.device)

        global_step = 0
        history: list[UpdateMetrics] = []

        for iteration in range(1, num_iterations + 1):
            lr_now = self._anneal_learning_rate(iteration, num_iterations)
            episodic_returns: list[float] = []
            episodic_lengths: list[float] = []

            # ロールアウト収集フェーズ
            for step in range(self.config.ppo.num_steps):
                global_step += self.config.env.num_envs
                with torch.no_grad():
                    action, logprob, _, value = self.agent.get_action_and_value(next_obs)

                obs_np, reward_np, terminations, truncations, infos = self.envs.step(
                    action.cpu().numpy()
                )
                done_np = np.logical_or(terminations, truncations)

                # 報酬クリッピングを適用して数値安定性を確保
                clipped_reward = np.clip(
                    reward_np,
                    -self.config.env.clip_reward,
                    self.config.env.clip_reward,
                )

                self.buffer.store(
                    step=step,
                    obs=next_obs,
                    action=action,
                    logprob=logprob,
                    reward=torch.as_tensor(
                        clipped_reward, dtype=torch.float32, device=self.device
                    ),
                    done=next_done,
                    value=value.flatten(),
                )

                next_obs = torch.as_tensor(obs_np, dtype=torch.float32, device=self.device)
                next_done = torch.as_tensor(done_np, dtype=torch.float32, device=self.device)

                # Gymnasium 1.x の SyncVectorEnv におけるエピソード統計の抽出
                if "episode" in infos:
                    ep_info = infos["episode"]
                    finished_mask = infos.get("_episode", np.ones_like(done_np, dtype=bool))
                    returns_arr = np.asarray(ep_info["r"], dtype=np.float64)
                    lengths_arr = np.asarray(ep_info["l"], dtype=np.float64)
                    for idx, is_done in enumerate(finished_mask):
                        if is_done:
                            episodic_returns.append(float(returns_arr[idx]))
                            episodic_lengths.append(float(lengths_arr[idx]))

            # ブートストラップ価値とGAE計算
            with torch.no_grad():
                next_value = self.agent.get_value(next_obs).reshape(-1)
                advantages, returns = compute_gae(
                    rewards=self.buffer.rewards,
                    dones=self.buffer.dones,
                    values=self.buffer.values,
                    next_value=next_value,
                    next_done=next_done,
                    gamma=self.config.env.gamma,
                    gae_lambda=self.config.ppo.gae_lambda,
                )

            # ミニバッチによる方策・価値関数更新
            metrics = self.update_from_buffer(
                advantages=advantages,
                returns=returns,
                iteration=iteration,
                global_step=global_step,
                learning_rate=lr_now,
                episodic_returns=episodic_returns,
                episodic_lengths=episodic_lengths,
            )
            history.append(metrics)

        return history
