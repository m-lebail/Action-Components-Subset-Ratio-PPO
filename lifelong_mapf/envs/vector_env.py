"""High-throughput vectorized lifelong MAPF environment."""

from typing import Dict, Iterable, Literal, Optional, Sequence, Tuple

import numpy as np

from lifelong_mapf.envs.collisions import resolve_hard_blocking
from lifelong_mapf.envs.constants import ACTION_DELTAS, GLOBAL_FEATURES, OBS_CHANNELS
from lifelong_mapf.envs.cost_to_go import compute_all_cost_to_go, unreachable_distance
from lifelong_mapf.envs.generator import sample_instance
from lifelong_mapf.envs.types import MAPFReset, MAPFStep


class VectorizedMAPFEnv:
    """Vectorized hard-blocking MAPF environment.

    The environment owns a fixed-shape batch of independent MAPF instances.
    Resets generate fresh random connected maps with the configured dimensions
    and obstacle-density range.
    """

    def __init__(
        self,
        num_envs: int,
        num_agents: int,
        height: int,
        width: int,
        obstacle_density_range: Tuple[float, float] = (0.2, 0.21),
        fov_radius: int = 4,
        obs_channels: Sequence[str] = OBS_CHANNELS,
        max_episode_steps: int = 100,
        reward_distance_coef: float = 1.0,
        reward_success_bonus: float = 0.0,
        task_mode: Literal["episodic", "lifelong"] = "episodic",
        reward_goal_completion_bonus: float = 0.0,
        seed: Optional[int] = None,
        copy_observations: bool = False,
    ) -> None:
        self.num_envs = _positive_int(num_envs, "num_envs")
        self.num_agents = _positive_int(num_agents, "num_agents")
        self.height = _positive_int(height, "height")
        self.width = _positive_int(width, "width")
        self.fov_radius = _nonnegative_int(fov_radius, "fov_radius")
        self.max_episode_steps = _positive_int(max_episode_steps, "max_episode_steps")
        self.obstacle_density_range = _validate_density_range(obstacle_density_range)
        self.obs_channels = tuple(obs_channels)
        self.copy_observations = bool(copy_observations)
        self.reward_distance_coef = float(reward_distance_coef)
        self.reward_success_bonus = float(reward_success_bonus)
        self.task_mode = _validate_task_mode(task_mode)
        self.reward_goal_completion_bonus = float(reward_goal_completion_bonus)
        _validate_keys(self.obs_channels, OBS_CHANNELS, "obs_channels")

        self.rng = np.random.default_rng(seed)
        self._replacement_rngs: list[Optional[np.random.Generator]] = [
            None
        ] * self.num_envs
        self._unreachable = unreachable_distance(self.height, self.width)
        self._norm = float(self.height + self.width)

        self.obstacle_map: Optional[np.ndarray] = None
        self.obstacle_padded: Optional[np.ndarray] = None
        self.start_positions: Optional[np.ndarray] = None
        self.goal_positions: Optional[np.ndarray] = None
        self.agent_positions: Optional[np.ndarray] = None
        self.cost_to_go: Optional[np.ndarray] = None
        self.cost_to_go_padded: Optional[np.ndarray] = None
        self.occupancy: Optional[np.ndarray] = None
        self.occupancy_padded: Optional[np.ndarray] = None
        self._obs_buffer: Optional[np.ndarray] = None
        self.step_count: Optional[np.ndarray] = None
        self.done: Optional[np.ndarray] = None

        self._padded_width = self.width + 2 * self.fov_radius
        offsets = np.arange(-self.fov_radius, self.fov_radius + 1, dtype=np.int64)
        self._obs_offsets = (
            offsets[:, None] * self._padded_width + offsets[None, :]
        ).ravel()
        self._obs_center_offset = int(self._obs_offsets.size // 2)

    def reset(
        self,
        seed: Optional[int] = None,
        indices: Optional[Iterable[int]] = None,
    ) -> MAPFReset:
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        self._ensure_storage()
        reset_indices = self._normalize_indices(indices)
        for env_idx in reset_indices:
            self._reset_one(int(env_idx))
        self._refresh_occupancy()
        return MAPFReset(
            obs=self._get_obs_batch(),
            action_mask=self.action_mask(),
            global_features=self.global_features(),
            info=self._info(
                num_blocked_agents=None,
                num_conflict_pairs=None,
                goals_completed=np.zeros(self.num_envs, dtype=np.int32),
            ),
        )

    def step(self, actions: np.ndarray) -> MAPFStep:
        self._require_initialized()
        actions = np.asarray(actions, dtype=np.int64)
        if actions.shape != (self.num_envs, self.num_agents):
            actions = actions.reshape(self.num_envs, self.num_agents)
        if np.any(actions < 0) or np.any(actions >= ACTION_DELTAS.shape[0]):
            raise ValueError(f"actions must be integers in [0, {ACTION_DELTAS.shape[0] - 1}]")

        assert self.agent_positions is not None
        assert self.obstacle_map is not None
        assert self.step_count is not None
        assert self.done is not None

        old_positions = self.agent_positions.copy()
        raw_requested = old_positions + ACTION_DELTAS[actions]
        requested = raw_requested.copy()

        rows = raw_requested[..., 0]
        cols = raw_requested[..., 1]
        in_bounds = (rows >= 0) & (rows < self.height) & (cols >= 0) & (cols < self.width)
        safe_rows = np.clip(rows, 0, self.height - 1)
        safe_cols = np.clip(cols, 0, self.width - 1)
        env_ids = np.arange(self.num_envs)[:, None]
        obstacle_blocked = self.obstacle_map[env_ids, safe_rows, safe_cols]
        valid = in_bounds & (~obstacle_blocked)
        requested[~valid] = old_positions[~valid]

        final_positions = requested.copy()
        num_conflict_pairs = np.zeros(self.num_envs, dtype=np.int32)
        running = ~self.done
        conflict_envs = self._conflict_env_mask(old_positions, requested) & running
        for env_idx in np.flatnonzero(conflict_envs):
            resolution = resolve_hard_blocking(
                old_positions[env_idx],
                requested[env_idx],
                self.width,
            )
            final_positions[env_idx] = resolution.final_positions
            num_conflict_pairs[env_idx] = resolution.num_conflict_pairs

        num_blocked_agents = np.zeros(self.num_envs, dtype=np.int32)
        if self.num_agents > 0:
            blocked = np.any(final_positions != raw_requested, axis=2)
            blocked[~running] = False
            num_blocked_agents = blocked.sum(axis=1).astype(np.int32)

        self.agent_positions[running] = final_positions[running]
        self.step_count[running] += 1
        self._refresh_occupancy()

        reached_goals = np.all(
            self.agent_positions == self.goal_positions, axis=-1
        ) & running[:, None]
        goals_completed = reached_goals.sum(axis=1).astype(np.int32)
        all_reached = reached_goals.all(axis=1)
        terminated = all_reached & running if self.task_mode == "episodic" else np.zeros_like(running)
        truncated = (self.step_count >= self.max_episode_steps) & (~terminated) & running
        mean_distance = self._mean_distance_to_goal()
        reward = self._reward(mean_distance, terminated, goals_completed)
        reward[~running] = 0.0

        # Reassign completed lifelong targets before exposing the next state,
        # including at a time-limit truncation. PPO bootstraps truncations, so
        # that observation must be a valid continuation state. The info below
        # retains the pre-reassignment distance for terminal diagnostics.
        if self.task_mode == "lifelong":
            for env_idx in np.flatnonzero(running & (goals_completed > 0)):
                self._replace_completed_goals(int(env_idx), reached_goals[env_idx])
        self.done |= terminated | truncated

        return MAPFStep(
            obs=self._get_obs_batch(),
            reward=reward,
            terminated=terminated.astype(bool, copy=True),
            truncated=truncated.astype(bool, copy=True),
            action_mask=self.action_mask(),
            global_features=self.global_features(),
            info=self._info(
                num_blocked_agents,
                num_conflict_pairs,
                goals_completed,
                mean_distance_to_goal=mean_distance,
            ),
        )

    def action_mask(self) -> np.ndarray:
        self._require_initialized()
        assert self.agent_positions is not None
        assert self.obstacle_map is not None

        new_pos = self.agent_positions[:, :, None, :] + ACTION_DELTAS[None, None, :, :]
        rows = new_pos[..., 0]
        cols = new_pos[..., 1]
        in_bounds = (rows >= 0) & (rows < self.height) & (cols >= 0) & (cols < self.width)
        safe_rows = np.clip(rows, 0, self.height - 1)
        safe_cols = np.clip(cols, 0, self.width - 1)
        env_ids = np.arange(self.num_envs)[:, None, None]
        obstacle_blocked = self.obstacle_map[env_ids, safe_rows, safe_cols]
        return (in_bounds & (~obstacle_blocked)).astype(bool, copy=False)

    def global_features(self) -> Dict[str, np.ndarray]:
        self._require_initialized()
        assert self.obstacle_map is not None
        assert self.agent_positions is not None
        assert self.goal_positions is not None
        assert self.cost_to_go is not None

        # The policy receives exactly two global features. Coordinates use the
        # conventional (x, y) order, unlike the environment's internal
        # (row, column) representation.
        goal_coordinates = self.goal_positions[..., [1, 0]].astype(np.float32, copy=True)
        global_map = np.zeros((self.num_envs, 1, self.height, self.width), dtype=np.float32)
        global_map[:, 0][self.obstacle_map] = -1.0
        occupied = self.occupancy > 0.0
        global_map[:, 0][occupied] = 1.0
        return {
            "goal_coordinates": goal_coordinates,
            "global_map": global_map,
        }

    def close(self) -> None:
        pass

    def _ensure_storage(self) -> None:
        if self.obstacle_map is not None:
            return
        self.obstacle_map = np.zeros((self.num_envs, self.height, self.width), dtype=bool)
        self.obstacle_padded = np.ones(
            (
                self.num_envs,
                self.height + 2 * self.fov_radius,
                self.width + 2 * self.fov_radius,
            ),
            dtype=np.float32,
        )
        self.start_positions = np.zeros((self.num_envs, self.num_agents, 2), dtype=np.int32)
        self.goal_positions = np.zeros_like(self.start_positions)
        self.agent_positions = np.zeros_like(self.start_positions)
        self.cost_to_go = np.zeros(
            (self.num_envs, self.num_agents, self.height, self.width),
            dtype=np.int32,
        )
        self.cost_to_go_padded = np.full(
            (
                self.num_envs,
                self.num_agents,
                self.height + 2 * self.fov_radius,
                self.width + 2 * self.fov_radius,
            ),
            self._unreachable,
            dtype=np.int32,
        )
        self.occupancy = np.zeros((self.num_envs, self.height, self.width), dtype=np.float32)
        self.occupancy_padded = np.zeros(
            (
                self.num_envs,
                self.height + 2 * self.fov_radius,
                self.width + 2 * self.fov_radius,
            ),
            dtype=np.float32,
        )
        fov = 2 * self.fov_radius + 1
        self._obs_buffer = np.empty(
            (self.num_envs, self.num_agents, len(self.obs_channels), fov, fov),
            dtype=np.float32,
        )
        self.step_count = np.zeros(self.num_envs, dtype=np.int32)
        self.done = np.zeros(self.num_envs, dtype=bool)

    def _reset_one(self, env_idx: int) -> None:
        assert self.obstacle_map is not None
        assert self.obstacle_padded is not None
        assert self.start_positions is not None
        assert self.goal_positions is not None
        assert self.agent_positions is not None
        assert self.cost_to_go is not None
        assert self.cost_to_go_padded is not None
        assert self.step_count is not None
        assert self.done is not None

        instance = sample_instance(
            self.rng,
            self.height,
            self.width,
            self.num_agents,
            self.obstacle_density_range,
        )
        self.obstacle_map[env_idx] = instance.obstacle_map
        self.start_positions[env_idx] = instance.start_positions
        self.agent_positions[env_idx] = instance.start_positions
        if self.task_mode == "lifelong":
            self.goal_positions[env_idx] = self._sample_initial_lifelong_goals(env_idx)
            # Replacement randomness is local to this environment episode.
            # Drawing its seed from the reset-only RNG prevents a policy's
            # number of completed goals from changing future reset instances.
            replacement_seed = int(
                self.rng.integers(np.iinfo(np.int64).max)
            )
            self._replacement_rngs[env_idx] = np.random.default_rng(
                replacement_seed
            )
        else:
            self.goal_positions[env_idx] = instance.goal_positions
        self.cost_to_go[env_idx] = compute_all_cost_to_go(
            instance.obstacle_map,
            self.goal_positions[env_idx],
        )

        r = self.fov_radius
        self.obstacle_padded[env_idx].fill(1.0)
        self.obstacle_padded[env_idx, r : r + self.height, r : r + self.width] = (
            instance.obstacle_map.astype(np.float32)
        )
        self.cost_to_go_padded[env_idx].fill(self._unreachable)
        self.cost_to_go_padded[
            env_idx,
            :,
            r : r + self.height,
            r : r + self.width,
        ] = self.cost_to_go[env_idx]
        self.step_count[env_idx] = 0
        self.done[env_idx] = (
            False
            if self.task_mode == "lifelong"
            else bool(np.all(self.agent_positions[env_idx] == self.goal_positions[env_idx]))
        )

    def _sample_initial_lifelong_goals(self, env_idx: int) -> np.ndarray:
        """Sample one distinct, initially unoccupied target per agent."""
        assert self.obstacle_map is not None
        assert self.agent_positions is not None
        free = np.argwhere(~self.obstacle_map[env_idx])
        occupied = self.agent_positions[env_idx]
        occupied_flat = occupied[:, 0] * self.width + occupied[:, 1]
        free_flat = free[:, 0] * self.width + free[:, 1]
        candidates = free[~np.isin(free_flat, occupied_flat)]
        if candidates.shape[0] < self.num_agents:
            raise RuntimeError("not enough unoccupied free cells for lifelong goals")
        selected = self.rng.choice(candidates.shape[0], size=self.num_agents, replace=False)
        return candidates[selected].astype(np.int32, copy=True)

    def _replace_completed_goals(self, env_idx: int, completed: np.ndarray) -> None:
        """Assign distinct, unoccupied targets and refresh their cost maps."""
        assert self.obstacle_map is not None
        assert self.goal_positions is not None
        assert self.agent_positions is not None
        assert self.cost_to_go is not None
        assert self.cost_to_go_padded is not None
        replacement_rng = self._replacement_rngs[env_idx]
        if replacement_rng is None:
            raise RuntimeError(
                "lifelong replacement RNG is unavailable; reset the "
                "environment before replacing goals"
            )
        indices = np.flatnonzero(completed)
        free = np.argwhere(~self.obstacle_map[env_idx])
        free_flat = free[:, 0] * self.width + free[:, 1]
        occupied = self.agent_positions[env_idx]
        occupied_flat = occupied[:, 0] * self.width + occupied[:, 1]
        remaining_goals = self.goal_positions[env_idx, ~completed]
        remaining_flat = remaining_goals[:, 0] * self.width + remaining_goals[:, 1]
        available = free[
            ~np.isin(free_flat, np.concatenate((occupied_flat, remaining_flat)))
        ]
        if available.shape[0] < indices.size:
            raise RuntimeError("not enough free cells to replace lifelong goals")
        selected = replacement_rng.choice(
            available.shape[0],
            size=indices.size,
            replace=False,
        )
        goals = available[selected].astype(np.int32, copy=True)
        costs = compute_all_cost_to_go(self.obstacle_map[env_idx], goals)
        self.goal_positions[env_idx, indices] = goals
        self.cost_to_go[env_idx, indices] = costs
        r = self.fov_radius
        self.cost_to_go_padded[
            env_idx, indices, r : r + self.height, r : r + self.width
        ] = costs

    def _refresh_occupancy(self) -> None:
        self._require_initialized()
        assert self.agent_positions is not None
        assert self.occupancy is not None
        assert self.occupancy_padded is not None

        flat = (
            np.arange(self.num_envs, dtype=np.int64)[:, None] * (self.height * self.width)
            + self.agent_positions[..., 0].astype(np.int64) * self.width
            + self.agent_positions[..., 1].astype(np.int64)
        )
        counts = np.bincount(
            flat.ravel(),
            minlength=self.num_envs * self.height * self.width,
        ).astype(np.float32)
        self.occupancy[:] = counts.reshape(self.num_envs, self.height, self.width)

        r = self.fov_radius
        self.occupancy_padded.fill(0.0)
        self.occupancy_padded[:, r : r + self.height, r : r + self.width] = self.occupancy

    def _get_obs_batch(self) -> np.ndarray:
        self._require_initialized()
        assert self.agent_positions is not None
        assert self.obstacle_padded is not None
        assert self.cost_to_go_padded is not None
        assert self.occupancy_padded is not None
        assert self._obs_buffer is not None

        fov = 2 * self.fov_radius + 1
        obs = self._obs_buffer
        base_rows = self.agent_positions[..., 0] + self.fov_radius
        base_cols = self.agent_positions[..., 1] + self.fov_radius
        centers = base_rows * self._padded_width + base_cols
        indices = centers[..., None] + self._obs_offsets[None, None, :]

        for channel_idx, channel in enumerate(self.obs_channels):
            if channel == "obstacles":
                flat = self.obstacle_padded.reshape(self.num_envs, -1)
                gathered = np.take_along_axis(flat[:, None, :], indices, axis=2)
                obs[:, :, channel_idx] = gathered.reshape(self.num_envs, self.num_agents, fov, fov)
            elif channel == "agents":
                flat = self.occupancy_padded.reshape(self.num_envs, -1)
                gathered = np.take_along_axis(flat[:, None, :], indices, axis=2)
                gathered[..., self._obs_center_offset] = np.maximum(
                    gathered[..., self._obs_center_offset] - 1.0,
                    0.0,
                )
                obs[:, :, channel_idx] = gathered.reshape(self.num_envs, self.num_agents, fov, fov)
            elif channel == "cost_to_go":
                flat = self.cost_to_go_padded.reshape(self.num_envs, self.num_agents, -1)
                gathered = np.take_along_axis(flat, indices, axis=2)
                gathered = gathered.reshape(self.num_envs, self.num_agents, fov, fov)
                obs[:, :, channel_idx] = gathered.astype(np.float32) / self._norm
        if self.copy_observations:
            return obs.copy()
        return obs

    def _mean_distance_to_goal(self) -> np.ndarray:
        self._require_initialized()
        assert self.cost_to_go is not None
        assert self.agent_positions is not None

        if self.num_agents == 0:
            return np.zeros(self.num_envs, dtype=np.float32)
        env_ids = np.arange(self.num_envs)[:, None]
        agent_ids = np.arange(self.num_agents)[None, :]
        rows = self.agent_positions[..., 0]
        cols = self.agent_positions[..., 1]
        distances = self.cost_to_go[env_ids, agent_ids, rows, cols]
        return distances.mean(axis=1).astype(np.float32)

    def _all_reached(self) -> np.ndarray:
        self._require_initialized()
        assert self.agent_positions is not None
        assert self.goal_positions is not None
        return np.all(self.agent_positions == self.goal_positions, axis=(1, 2))

    def _reward(
        self,
        mean_distance: np.ndarray,
        terminated: np.ndarray,
        goals_completed: np.ndarray,
    ) -> np.ndarray:
        distance = mean_distance / self._norm
        reward = -self.reward_distance_coef * distance
        reward = reward.astype(np.float32, copy=False)
        reward += self.reward_success_bonus * terminated.astype(np.float32)
        if self.task_mode == "lifelong":
            reward += self.reward_goal_completion_bonus * goals_completed.astype(np.float32)
        return reward

    def _conflict_env_mask(self, old_positions: np.ndarray, positions: np.ndarray) -> np.ndarray:
        if self.num_agents <= 1:
            return np.zeros(self.num_envs, dtype=bool)

        old_flat = old_positions[..., 0].astype(np.int64) * self.width + old_positions[..., 1]
        new_flat = positions[..., 0].astype(np.int64) * self.width + positions[..., 1]

        sorted_new = np.sort(new_flat, axis=1)
        vertex_conflict = np.any(sorted_new[:, 1:] == sorted_new[:, :-1], axis=1)

        edge_swap = np.zeros(self.num_envs, dtype=bool)
        moving = old_flat != new_flat
        for env_idx in np.flatnonzero(np.count_nonzero(moving, axis=1) > 1):
            mover_old = old_flat[env_idx, moving[env_idx]]
            mover_new = new_flat[env_idx, moving[env_idx]]
            forward = (mover_old.astype(np.uint64) << np.uint64(32)) | mover_new.astype(np.uint64)
            reverse = (mover_new.astype(np.uint64) << np.uint64(32)) | mover_old.astype(np.uint64)
            forward.sort()
            search_idx = np.searchsorted(forward, reverse)
            valid = search_idx < forward.size
            if np.any(valid & (forward[np.minimum(search_idx, forward.size - 1)] == reverse)):
                edge_swap[env_idx] = True

        return vertex_conflict | edge_swap

    def _info(
        self,
        num_blocked_agents: Optional[np.ndarray],
        num_conflict_pairs: Optional[np.ndarray],
        goals_completed: np.ndarray,
        mean_distance_to_goal: Optional[np.ndarray] = None,
    ) -> Dict[str, np.ndarray]:
        if mean_distance_to_goal is None:
            mean_distance_to_goal = self._mean_distance_to_goal()
        info = {
            "mean_distance_to_goal": mean_distance_to_goal.astype(
                np.float32,
                copy=True,
            ),
            "goals_completed": goals_completed.astype(np.int32, copy=True),
        }
        if num_blocked_agents is not None:
            info["num_blocked_agents"] = num_blocked_agents.astype(np.int32, copy=True)
        if num_conflict_pairs is not None:
            info["num_conflict_pairs"] = num_conflict_pairs.astype(np.int32, copy=True)
        return info

    def _normalize_indices(self, indices: Optional[Iterable[int]]) -> np.ndarray:
        if indices is None:
            return np.arange(self.num_envs, dtype=np.int64)
        arr = np.asarray(list(indices), dtype=np.int64)
        if arr.ndim != 1:
            raise ValueError("indices must be a one-dimensional iterable")
        if np.any(arr < 0) or np.any(arr >= self.num_envs):
            raise IndexError("reset indices are outside the vectorized env batch")
        return arr

    def _require_initialized(self) -> None:
        if self.obstacle_map is None:
            raise RuntimeError("Environment is not initialized. Call reset() first.")


def _positive_int(value: int, name: str) -> int:
    value = int(value)
    if value <= 0:
        raise ValueError(f"{name} must be positive")
    return value


def _nonnegative_int(value: int, name: str) -> int:
    value = int(value)
    if value < 0:
        raise ValueError(f"{name} must be non-negative")
    return value


def _validate_density_range(value: Tuple[float, float]) -> Tuple[float, float]:
    if len(value) != 2:
        raise ValueError("obstacle_density_range must contain two values")
    low, high = float(value[0]), float(value[1])
    if low < 0.0 or high > 1.0 or low > high:
        raise ValueError("obstacle_density_range must satisfy 0 <= low <= high <= 1")
    return low, high


def _validate_task_mode(value: str) -> Literal["episodic", "lifelong"]:
    if value not in {"episodic", "lifelong"}:
        raise ValueError("task_mode must be 'episodic' or 'lifelong'")
    return value  # type: ignore[return-value]


def _validate_keys(keys: Sequence[str], allowed: Sequence[str], name: str) -> None:
    invalid = sorted(set(keys) - set(allowed))
    if invalid:
        raise ValueError(f"Unknown {name}: {invalid}")
