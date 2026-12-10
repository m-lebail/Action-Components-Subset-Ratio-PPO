"""Random connected MAPF instance generation."""

from collections import deque
from dataclasses import dataclass
from typing import Tuple

import numpy as np


@dataclass(frozen=True)
class MAPFInstance:
    obstacle_map: np.ndarray
    start_positions: np.ndarray
    goal_positions: np.ndarray


def sample_instance(
    rng: np.random.Generator,
    height: int,
    width: int,
    num_agents: int,
    obstacle_density_range: Tuple[float, float],
    max_attempts: int = 10_000,
) -> MAPFInstance:
    """Sample one random MAPF instance with connected free space."""
    _validate_generation_args(height, width, num_agents, obstacle_density_range)

    low, high = obstacle_density_range
    for _ in range(max_attempts):
        density = float(rng.uniform(low, high))
        obstacle_map = rng.random((height, width)) < density
        if not is_connected_free_space(obstacle_map, min_free_cells=num_agents):
            continue

        free_cells = np.argwhere(~obstacle_map).astype(np.int32, copy=False)
        start_idx = rng.choice(free_cells.shape[0], size=num_agents, replace=False)
        goal_idx = rng.choice(free_cells.shape[0], size=num_agents, replace=False)
        return MAPFInstance(
            obstacle_map=obstacle_map.astype(bool, copy=False),
            start_positions=free_cells[start_idx].copy(),
            goal_positions=free_cells[goal_idx].copy(),
        )

    raise RuntimeError(
        "Failed to sample a connected MAPF instance after "
        f"{max_attempts} attempts. Check map size, agent count, and density."
    )


def is_connected_free_space(obstacle_map: np.ndarray, min_free_cells: int = 1) -> bool:
    """Return True when all non-obstacle cells form one 4-connected component."""
    obstacle_map = np.asarray(obstacle_map, dtype=bool)
    if obstacle_map.ndim != 2:
        raise ValueError("obstacle_map must have shape (height, width)")

    free = ~obstacle_map
    free_count = int(free.sum())
    if free_count < int(min_free_cells) or free_count == 0:
        return False

    start = np.argwhere(free)[0]
    visited = np.zeros_like(free, dtype=bool)
    queue = deque([(int(start[0]), int(start[1]))])
    visited[start[0], start[1]] = True
    height, width = free.shape
    seen = 1

    while queue:
        row, col = queue.popleft()
        for dr, dc in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            nr = row + dr
            nc = col + dc
            if nr < 0 or nr >= height or nc < 0 or nc >= width:
                continue
            if visited[nr, nc] or not free[nr, nc]:
                continue
            visited[nr, nc] = True
            seen += 1
            queue.append((nr, nc))

    return seen == free_count


def _validate_generation_args(
    height: int,
    width: int,
    num_agents: int,
    obstacle_density_range: Tuple[float, float],
) -> None:
    if int(height) <= 0 or int(width) <= 0:
        raise ValueError("height and width must be positive")
    if int(num_agents) < 0:
        raise ValueError("num_agents must be non-negative")
    if int(num_agents) > int(height) * int(width):
        raise ValueError("num_agents cannot exceed the number of grid cells")
    if len(obstacle_density_range) != 2:
        raise ValueError("obstacle_density_range must be a pair")
    low, high = map(float, obstacle_density_range)
    if low < 0.0 or high > 1.0 or low > high:
        raise ValueError("obstacle_density_range must satisfy 0 <= low <= high <= 1")
