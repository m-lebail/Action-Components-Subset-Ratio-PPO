"""Joint-transition rollout buffer for MAPF PPO."""

from dataclasses import dataclass
from typing import Iterator

import numpy as np
import torch


@dataclass(frozen=True)
class PPOBatch:
    """One flattened PPO minibatch."""

    obs: torch.Tensor
    action_mask: torch.Tensor
    goal_coordinates: torch.Tensor
    global_map: torch.Tensor
    actions: torch.Tensor
    old_log_probs: torch.Tensor
    old_values: torch.Tensor
    returns: torch.Tensor
    advantages: torch.Tensor


class JointRolloutBuffer:
    """Store rollouts while preserving per-component behavior log-probabilities."""

    def __init__(
        self,
        n_steps: int,
        num_envs: int,
        num_agents: int,
        obs_shape: tuple[int, ...],
        map_shape: tuple[int, ...],
        num_actions: int,
        gamma: float,
        gae_lambda: float,
    ) -> None:
        self.n_steps = int(n_steps)
        self.num_envs = int(num_envs)
        self.num_agents = int(num_agents)
        self.gamma = float(gamma)
        self.gae_lambda = float(gae_lambda)
        self.step = 0

        self.obs = np.empty(
            (n_steps + 1, num_envs, num_agents, *obs_shape),
            dtype=np.float32,
        )
        self.action_mask = np.empty(
            (n_steps + 1, num_envs, num_agents, num_actions),
            dtype=bool,
        )
        self.goal_coordinates = np.empty(
            (n_steps + 1, num_envs, num_agents, 2),
            dtype=np.float32,
        )
        self.global_map = np.empty(
            (n_steps + 1, num_envs, *map_shape),
            dtype=np.float32,
        )
        self.actions = np.empty(
            (n_steps, num_envs, num_agents), dtype=np.int64
        )
        self.log_probs = np.empty(
            (n_steps, num_envs, num_agents), dtype=np.float32
        )
        self.value_preds = np.empty(
            (n_steps + 1, num_envs), dtype=np.float32
        )
        self.bootstrap_value_preds = np.empty(
            (n_steps, num_envs), dtype=np.float32
        )
        self.rewards = np.empty((n_steps, num_envs), dtype=np.float32)
        self.terminated = np.empty((n_steps, num_envs), dtype=bool)
        self.truncated = np.empty((n_steps, num_envs), dtype=bool)
        self.returns = np.empty((n_steps, num_envs), dtype=np.float32)
        self.advantages = np.empty((n_steps, num_envs), dtype=np.float32)

        self.completed_episode_returns: list[float] = []
        self.completed_episode_goal_completions: list[int] = []
        self.completed_episode_lengths: list[int] = []

    def set_initial(
        self,
        obs: np.ndarray,
        action_mask: np.ndarray,
        features: dict[str, np.ndarray],
        values: np.ndarray,
    ) -> None:
        """
        Store the state from which the first rollout action is sampled.

        State-dependent arrays have ``n_steps + 1`` entries: index zero is the
        state before the first transition, and each call to ``insert`` writes
        the state reached by the corresponding transition at the next index.
        """
        # Preserve every policy input at time zero. During PPO, these entries
        # are paired with actions and behavior log-probabilities stored at
        # transition index zero.
        self.obs[0] = obs
        self.action_mask[0] = action_mask
        self.goal_coordinates[0] = features["goal_coordinates"]
        self.global_map[0] = features["global_map"]

        # V(s_0) is needed as the left endpoint of the first TD residual.
        # This initializes state only: no transition has been collected, so
        # the buffer's insertion cursor deliberately remains at zero.
        self.value_preds[0] = values

    def insert(
        self,
        obs: np.ndarray,
        action_mask: np.ndarray,
        features: dict[str, np.ndarray],
        actions: np.ndarray,
        log_probs: np.ndarray,
        values: np.ndarray,
        bootstrap_values: np.ndarray,
        rewards: np.ndarray,
        terminated: np.ndarray,
        truncated: np.ndarray,
    ) -> None:
        if self.step >= self.n_steps:
            raise RuntimeError("The rollout buffer is full.")
        t = self.step
        next_t = t + 1
        self.actions[t] = actions
        self.log_probs[t] = log_probs
        self.value_preds[next_t] = values
        self.bootstrap_value_preds[t] = bootstrap_values
        self.rewards[t] = rewards
        self.terminated[t] = terminated
        self.truncated[t] = truncated
        self.obs[next_t] = obs
        self.action_mask[next_t] = action_mask
        self.goal_coordinates[next_t] = features["goal_coordinates"]
        self.global_map[next_t] = features["global_map"]
        self.step = next_t

    def compute_returns_and_advantages(
        self,
        value_normalizer=None,
    ) -> None:
        """Compute classical GAE(lambda), with truncation-aware bootstrapping.

        The backward recursion is

            delta_t = r_t + gamma V(s_{t+1}) - V(s_t),
            A_t = delta_t + gamma lambda A_{t+1},
            R_t = A_t + V(s_t).

        Episode-boundary masks adapt these standard equations to distinguish
        true MDP termination from a time-limit truncation.
        """
        if self.step != self.n_steps:
            raise RuntimeError("Cannot compute an incomplete rollout.")

        # GAE is computed in the environment's reward scale. ValueNorm critic
        # predictions must therefore be converted back to that scale first.
        if value_normalizer is None:
            values = self.value_preds
            bootstrap_values = self.bootstrap_value_preds
        else:
            with torch.no_grad():
                normalizer_device = value_normalizer.running_mean.device
                values = value_normalizer.denormalize(
                    torch.as_tensor(
                        self.value_preds, device=normalizer_device
                    )
                ).cpu().numpy()
                bootstrap_values = value_normalizer.denormalize(
                    torch.as_tensor(
                        self.bootstrap_value_preds,
                        device=normalizer_device,
                    )
                ).cpu().numpy()

        gae = np.zeros(self.num_envs, dtype=np.float32)
        for t in reversed(range(self.n_steps)):
            # A terminal state has no future value. A truncated state still
            # bootstraps V(s_{t+1}), because the time limit is not an MDP
            # terminal condition.
            bootstrap = 1.0 - self.terminated[t].astype(np.float32)

            # Both kinds of episode boundary stop the recursive GAE trace so
            # advantages never propagate into the subsequently reset episode.
            continuation = 1.0 - (
                self.terminated[t] | self.truncated[t]
            ).astype(np.float32)
            delta = (
                self.rewards[t]
                + self.gamma * bootstrap_values[t] * bootstrap
                - values[t]
            )
            gae = (
                delta
                + self.gamma * self.gae_lambda * continuation * gae
            )
            self.advantages[t] = gae
            self.returns[t] = gae + values[t]

    def minibatches(
        self,
        num_mini_batch: int,
        device: torch.device,
        normalize_advantages: bool,
    ) -> Iterator[PPOBatch]:
        """Shuffled PPO minibatches of complete joint transitions.

        Time and environment axes are flattened into one rollout-sample axis.
        The agent axis is deliberately preserved so each sample still contains
        the complete joint action and all component behavior log-probabilities.
        """
        # There is one joint transition for each (time, environment) pair.
        # ``num_mini_batch`` denotes the requested number of equal minibatches,
        # not the number of transitions in one minibatch.
        size = self.n_steps * self.num_envs
        if num_mini_batch <= 0:
            raise ValueError("num_mini_batch must be positive.")

        # Equal-size minibatches simplify averaging and ensure every rollout
        # transition is used exactly once during each PPO epoch.
        if size % num_mini_batch:
            raise ValueError(
                f"Rollout size {size} is not divisible by "
                f"num_mini_batch={num_mini_batch}."
            )

        # Normalize once over the complete rollout rather than independently
        # inside each minibatch. Copying prevents modification of the stored
        # unnormalized GAE values.
        advantages = self.advantages.reshape(-1).copy()
        if normalize_advantages:
            advantages = (
                (advantages - advantages.mean())
                / (advantages.std() + 1e-8)
            )

        # ``minibatches`` is called again for every PPO epoch, so drawing a new
        # permutation here reshuffles the same rollout between epochs.
        indices = np.random.permutation(size)
        mini_batch_size = size // num_mini_batch
        for start in range(0, size, mini_batch_size):
            # _batch applies these flattened indices consistently to every
            # observation, action, behavior-policy, value, and return array.
            yield self._batch(
                indices[start : start + mini_batch_size],
                advantages,
                device,
            )

    def _batch(
        self,
        indices: np.ndarray,
        advantages: np.ndarray,
        device: torch.device,
    ) -> PPOBatch:
        size = self.n_steps * self.num_envs
        arrays_and_dtypes = (
            (
                self.obs[:-1].reshape(
                    size, self.num_agents, *self.obs.shape[3:]
                ),
                torch.float32,
            ),
            (
                self.action_mask[:-1].reshape(
                    size, self.num_agents, self.action_mask.shape[-1]
                ),
                torch.bool,
            ),
            (
                self.goal_coordinates[:-1].reshape(
                    size, self.num_agents, 2
                ),
                torch.float32,
            ),
            (
                self.global_map[:-1].reshape(
                    size, *self.global_map.shape[2:]
                ),
                torch.float32,
            ),
            (
                self.actions.reshape(size, self.num_agents),
                torch.int64,
            ),
            (
                self.log_probs.reshape(size, self.num_agents),
                torch.float32,
            ),
            (self.value_preds[:-1].reshape(size), torch.float32),
            (self.returns.reshape(size), torch.float32),
            (advantages, torch.float32),
        )
        tensors = [
            torch.as_tensor(
                array[indices], dtype=dtype, device=device
            )
            for array, dtype in arrays_and_dtypes
        ]
        return PPOBatch(*tensors)
