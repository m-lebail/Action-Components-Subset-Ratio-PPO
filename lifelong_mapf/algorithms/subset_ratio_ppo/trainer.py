"""PPO trainer for the clean MAPF subset-ratio objectives."""

from dataclasses import dataclass

import numpy as np
import torch

from lifelong_mapf.algorithms.subset_ratio_ppo.buffer import (
    JointRolloutBuffer,
)
from lifelong_mapf.algorithms.subset_ratio_ppo.losses import (
    joint_approx_kl,
    subset_ratio_ppo_actor_objective,
)
from lifelong_mapf.algorithms.subset_ratio_ppo.partitions import (
    PartitionSpec,
    make_partition,
    partition_matrix,
)
from lifelong_mapf.envs import VectorizedMAPFEnv
from lifelong_mapf.utils.valuenorm import ValueNorm


FINAL_DIVERGENCE_METRICS = (
    "behavior_to_hybrid_approx_kl",
    "hybrid_to_deployed_approx_kl",
    "behavior_to_deployed_approx_kl",
)

MAX_PPO_EPOCHS = 50


@dataclass(frozen=True)
class PPOConfig:
    """Training hyperparameters for one fixed subset partition."""

    n_steps: int = 30
    ppo_epochs: int = 30
    target_kl: float | None = 0.03
    num_mini_batch: int = 1
    gamma: float = 0.99
    gae_lambda: float = 0.95
    clip_epsilon: float = 0.1
    value_clip_coef: float = 0.2
    value_coef: float = 1.0
    entropy_coef: float = 0.01
    learning_rate: float = 3e-4
    max_grad_norm: float = 10.0
    use_clipped_value_loss: bool = True
    use_huber_loss: bool = True
    huber_delta: float = 10.0
    use_valuenorm: bool = True
    normalize_advantages: bool = True
    partition_family: str = "singletons"
    subset_size: int | None = None
    use_mixture_transfer_weighting: bool = False


class PPOTrainer:
    """Collect joint transitions and perform repeated subset-ratio updates."""

    def __init__(
        self,
        env: VectorizedMAPFEnv,
        policy: torch.nn.Module,
        config: PPOConfig,
        device: torch.device | str,
    ) -> None:
        self.env = env
        self.policy = policy
        self.config = config
        self.device = torch.device(device)
        self._validate_config()

        self.policy.to(self.device)
        self.optimizer = torch.optim.Adam(
            policy.parameters(),
            lr=config.learning_rate,
            eps=1e-5,
        )
        self.value_normalizer = (
            ValueNorm().to(self.device)
            if config.use_valuenorm
            else None
        )
        partition = make_partition(
            env.num_agents,
            PartitionSpec(
                family=config.partition_family,
                subset_size=config.subset_size,
            ),
        )
        self.partition_matrix = partition_matrix(
            partition,
            env.num_agents,
            device=self.device,
        )

        self.current_obs: np.ndarray | None = None
        self.current_mask: np.ndarray | None = None
        self.current_features: dict[str, np.ndarray] | None = None
        self.current_episode_returns = np.zeros(
            env.num_envs, dtype=np.float32
        )
        self.current_episode_goals = np.zeros(
            env.num_envs, dtype=np.int32
        )
        self.current_episode_lengths = np.zeros(
            env.num_envs, dtype=np.int32
        )

    def _validate_config(self) -> None:
        if self.config.n_steps <= 0:
            raise ValueError("n_steps must be positive.")
        if not 1 <= self.config.ppo_epochs <= MAX_PPO_EPOCHS:
            raise ValueError(
                "ppo_epochs must lie in "
                f"[1, {MAX_PPO_EPOCHS}]; {MAX_PPO_EPOCHS} is the "
                "supported maximum."
            )
        if self.config.target_kl is not None:
            if self.config.target_kl <= 0.0:
                raise ValueError("target_kl must be positive.")
            if self.config.num_mini_batch != 1:
                raise ValueError(
                    "KL epoch early stopping requires num_mini_batch=1 "
                    "so the decision uses the complete rollout."
                )
        if self.config.num_mini_batch <= 0:
            raise ValueError("num_mini_batch must be positive.")
        if not 0.0 <= self.config.clip_epsilon < 1.0:
            raise ValueError("clip_epsilon must lie in [0, 1).")
        if self.config.max_grad_norm <= 0.0:
            raise ValueError("max_grad_norm must be positive.")

    def _feature_tensors(
        self,
        features: dict[str, np.ndarray],
    ) -> dict[str, torch.Tensor]:
        return {
            key: torch.as_tensor(
                value, dtype=torch.float32, device=self.device
            )
            for key, value in features.items()
        }

    @torch.no_grad()
    def _values(
        self,
        obs: np.ndarray,
        mask: np.ndarray,
        features: dict[str, np.ndarray],
    ) -> np.ndarray:
        values = self.policy.get_values(
            torch.as_tensor(
                obs, dtype=torch.float32, device=self.device
            ),
            torch.as_tensor(mask, dtype=torch.bool, device=self.device),
            self._feature_tensors(features),
        )
        return values.cpu().numpy()

    def collect_rollout(self) -> JointRolloutBuffer:
        """Collect one rollout and preserve complete-episode train metrics."""
        self.policy.eval()
        completed_returns: list[float] = []
        completed_goals: list[int] = []
        completed_lengths: list[int] = []

        if self.current_obs is None:
            reset = self.env.reset()
            self.current_obs = reset.obs
            self.current_mask = reset.action_mask
            self.current_features = reset.global_features
        assert self.current_mask is not None
        assert self.current_features is not None

        buffer = JointRolloutBuffer(
            n_steps=self.config.n_steps,
            num_envs=self.env.num_envs,
            num_agents=self.env.num_agents,
            obs_shape=self.current_obs.shape[2:],
            map_shape=self.current_features["global_map"].shape[1:],
            num_actions=self.current_mask.shape[-1],
            gamma=self.config.gamma,
            gae_lambda=self.config.gae_lambda,
        )
        buffer.set_initial(
            self.current_obs,
            self.current_mask,
            self.current_features,
            self._values(
                self.current_obs,
                self.current_mask,
                self.current_features,
            ),
        )

        obs = self.current_obs
        mask = self.current_mask
        features = self.current_features
        for _ in range(self.config.n_steps):
            with torch.no_grad():
                policy_step = self.policy.act(
                    torch.as_tensor(
                        obs, dtype=torch.float32, device=self.device
                    ),
                    torch.as_tensor(
                        mask, dtype=torch.bool, device=self.device
                    ),
                    self._feature_tensors(features),
                )
            env_step = self.env.step(
                policy_step.actions.cpu().numpy()
            )
            terminal_bootstrap = self._values(
                env_step.obs,
                env_step.action_mask,
                env_step.global_features,
            )
            done = env_step.terminated | env_step.truncated

            self.current_episode_returns += env_step.reward.astype(
                np.float32, copy=False
            )
            self.current_episode_goals += env_step.info[
                "goals_completed"
            ]
            self.current_episode_lengths += 1
            if np.any(done):
                for index in np.flatnonzero(done):
                    completed_returns.append(
                        float(self.current_episode_returns[index])
                    )
                    completed_goals.append(
                        int(self.current_episode_goals[index])
                    )
                    completed_lengths.append(
                        int(self.current_episode_lengths[index])
                    )
                self.current_episode_returns[done] = 0.0
                self.current_episode_goals[done] = 0
                self.current_episode_lengths[done] = 0
                reset = self.env.reset(indices=np.flatnonzero(done))
                next_obs = reset.obs
                next_mask = reset.action_mask
                next_features = reset.global_features
            else:
                next_obs = env_step.obs
                next_mask = env_step.action_mask
                next_features = env_step.global_features

            buffer.insert(
                obs=next_obs,
                action_mask=next_mask,
                features=next_features,
                actions=policy_step.actions.cpu().numpy(),
                log_probs=policy_step.log_probs.cpu().numpy(),
                values=self._values(
                    next_obs, next_mask, next_features
                ),
                bootstrap_values=terminal_bootstrap,
                rewards=env_step.reward,
                terminated=env_step.terminated,
                truncated=env_step.truncated,
            )
            obs, mask, features = (
                next_obs,
                next_mask,
                next_features,
            )

        buffer.compute_returns_and_advantages(self.value_normalizer)
        buffer.completed_episode_returns = completed_returns
        buffer.completed_episode_goal_completions = completed_goals
        buffer.completed_episode_lengths = completed_lengths
        self.current_obs = obs
        self.current_mask = mask
        self.current_features = features
        return buffer

    def train_iteration(self) -> dict[str, float]:
        """Collect a rollout and optimize until the epoch cap or KL stop."""
        buffer = self.collect_rollout()

        metric_values: dict[str, list[float]] = {}
        epochs_completed = 0
        early_stopped = False

        self.policy.train()
        for epoch_index in range(self.config.ppo_epochs):
            for batch in buffer.minibatches(
                self.config.num_mini_batch,
                self.device,
                self.config.normalize_advantages,
            ):
                new_log_probs, entropy, predicted_values = (
                    self.policy.evaluate_actions(
                        batch.obs,
                        batch.action_mask,
                        batch.actions,
                        {
                            "goal_coordinates": batch.goal_coordinates,
                            "global_map": batch.global_map,
                        },
                    )
                )
                log_ratio_components = (
                    new_log_probs - batch.old_log_probs
                )

                # Following OpenAI Spinning Up's PPO implementation (spinup/algos/pytorch/ppo/ppo.py), measure the current
                # policy's KL before the next optimizer step and stop when it exceeds 1.5 * target_kl. joint_approx_kl uses the
                # nonnegative Stable-Baselines3 estimator documented in losses.py.
                if self.config.target_kl is not None:
                    approx_kl = joint_approx_kl(
                        log_ratio_components
                    )
                    approx_kl_value = float(
                        approx_kl.detach().cpu()
                    )
                    if (
                        approx_kl_value
                        > 1.5 * self.config.target_kl
                    ):
                        early_stopped = True
                        break

                actor = subset_ratio_ppo_actor_objective(
                    log_ratio_components=log_ratio_components,
                    advantages=batch.advantages,
                    active_components=torch.ones_like(new_log_probs),
                    partition_matrix=self.partition_matrix,
                    clip_epsilon=self.config.clip_epsilon,
                    use_mixture_transfer_weighting=(
                        self.config.use_mixture_transfer_weighting
                    ),
                )
                policy_loss = -actor.actor_objective
                value_loss = self._value_loss(
                    predicted_values,
                    batch.old_values,
                    batch.returns,
                )
                entropy_mean = entropy.mean()
                loss = (
                    policy_loss
                    + self.config.value_coef * value_loss
                    - self.config.entropy_coef * entropy_mean
                )

                self.optimizer.zero_grad(set_to_none=True)
                loss.backward()
                grad_norm = torch.nn.utils.clip_grad_norm_(
                    self.policy.parameters(),
                    self.config.max_grad_norm,
                )
                self.optimizer.step()
                epochs_completed = epoch_index + 1

                scalars = {
                    "policy_loss": policy_loss,
                    "value_loss": value_loss,
                    "entropy": entropy_mean,
                    "grad_norm": grad_norm,
                    **actor.metrics,
                }
                for key, value in scalars.items():
                    scalar = float(value.detach().cpu())
                    self._record(metric_values, key, scalar)
            if early_stopped:
                break

        metrics = {
            key: float(np.mean(values))
            for key, values in metric_values.items()
        }
        metrics.update(
            ppo_epochs_completed=float(epochs_completed),
            ppo_early_stop=float(early_stopped),
        )
        metrics.update(self._final_policy_metrics(buffer))
        metrics.update(self._episode_metrics(buffer))
        return metrics

    @staticmethod
    def _record(
        values: dict[str, list[float]],
        key: str,
        value: float,
    ) -> None:
        values.setdefault(key, []).append(value)

    @torch.no_grad()
    def _final_policy_metrics(
        self,
        buffer: JointRolloutBuffer,
    ) -> dict[str, float]:
        """Measure all divergence quantities after the final PPO epoch."""
        was_training = self.policy.training
        self.policy.eval()
        numpy_rng_state = np.random.get_state()
        try:
            values = {key: [] for key in FINAL_DIVERGENCE_METRICS}
            for batch in buffer.minibatches(
                self.config.num_mini_batch,
                self.device,
                self.config.normalize_advantages,
            ):
                new_log_probs, _, _ = self.policy.evaluate_actions(
                    batch.obs,
                    batch.action_mask,
                    batch.actions,
                    {
                        "goal_coordinates": batch.goal_coordinates,
                        "global_map": batch.global_map,
                    },
                )
                output = subset_ratio_ppo_actor_objective(
                    log_ratio_components=(
                        new_log_probs - batch.old_log_probs
                    ),
                    advantages=batch.advantages,
                    active_components=torch.ones_like(new_log_probs),
                    partition_matrix=self.partition_matrix,
                    clip_epsilon=self.config.clip_epsilon,
                )
                for key in FINAL_DIVERGENCE_METRICS:
                    values[key].append(
                        float(output.metrics[key].cpu())
                    )
        finally:
            np.random.set_state(numpy_rng_state)
            if was_training:
                self.policy.train()
        return {
            key: float(np.mean(items))
            for key, items in values.items()
            if items
        }

    def _value_loss(
        self,
        predicted_values: torch.Tensor,
        old_values: torch.Tensor,
        returns: torch.Tensor,
    ) -> torch.Tensor:
        """Clipped Huber critic loss with optional ValueNorm targets."""
        if self.value_normalizer is None:
            targets = returns
        else:
            # Match the original Multi-Agent-Transformer trainer: update
            # ValueNorm for every critic-loss evaluation, then normalize the
            # same return batch with the updated statistics.
            self.value_normalizer.update(returns)
            targets = self.value_normalizer.normalize(returns)
        clipped_values = old_values + (
            predicted_values - old_values
        ).clamp(
            -self.config.value_clip_coef,
            self.config.value_clip_coef,
        )
        original_error = targets - predicted_values
        clipped_error = targets - clipped_values
        if self.config.use_huber_loss:
            original_loss = _huber_loss(
                original_error, self.config.huber_delta
            )
            clipped_loss = _huber_loss(
                clipped_error, self.config.huber_delta
            )
        else:
            original_loss = 0.5 * original_error.square()
            clipped_loss = 0.5 * clipped_error.square()
        if self.config.use_clipped_value_loss:
            return torch.maximum(
                original_loss, clipped_loss
            ).mean()
        return original_loss.mean()

    def _episode_metrics(
        self,
        buffer: JointRolloutBuffer,
    ) -> dict[str, float]:
        completed_returns = buffer.completed_episode_returns
        completed_goals = buffer.completed_episode_goal_completions
        completed_lengths = buffer.completed_episode_lengths
        if not completed_returns:
            return {
                "train_mean_episode_return": float("nan"),
                "train_completed_episode_count": 0.0,
            }
        metrics = {
            "train_mean_episode_return": float(
                np.mean(completed_returns)
            ),
            "train_completed_episode_count": float(
                len(completed_returns)
            ),
        }
        if self.env.task_mode == "lifelong":
            total_steps = sum(completed_lengths)
            metrics.update(
                train_mean_goals_completed_per_episode=float(
                    np.mean(completed_goals)
                ),
                train_goal_completion_throughput=float(
                    sum(completed_goals)
                    / (self.env.num_agents * total_steps)
                ),
            )
        return metrics


def _huber_loss(error: torch.Tensor, delta: float) -> torch.Tensor:
    absolute = error.abs()
    quadratic = torch.minimum(
        absolute, absolute.new_tensor(delta)
    )
    linear = absolute - quadratic
    return 0.5 * quadratic.square() + delta * linear
