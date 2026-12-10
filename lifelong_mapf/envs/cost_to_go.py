"""BFS cost-to-go computation for MAPF instances."""

import numpy as np


def unreachable_distance(height: int, width: int) -> int:
    return int(height) * int(width)


def compute_cost_to_go(obstacle_map: np.ndarray, goal: np.ndarray) -> np.ndarray:
    """Compute 4-neighbor BFS distances from every cell to one goal."""
    return compute_all_cost_to_go(obstacle_map, np.asarray(goal, dtype=np.int32)[None, :])[0]


def compute_all_cost_to_go(obstacle_map: np.ndarray, goal_positions: np.ndarray) -> np.ndarray:
    """Compute per-agent BFS cost-to-go maps."""
    goal_positions = np.asarray(goal_positions, dtype=np.int32)
    if goal_positions.ndim != 2 or goal_positions.shape[1] != 2:
        raise ValueError("goal_positions must have shape (num_agents, 2)")

    obstacle_map = np.asarray(obstacle_map, dtype=bool)
    if obstacle_map.ndim != 2:
        raise ValueError("obstacle_map must have shape (height, width)")
    height, width = obstacle_map.shape
    num_agents = goal_positions.shape[0]
    unreachable = unreachable_distance(height, width)

    rows = goal_positions[:, 0].astype(np.int64, copy=False)
    cols = goal_positions[:, 1].astype(np.int64, copy=False)
    if np.any(rows < 0) or np.any(rows >= height) or np.any(cols < 0) or np.any(cols >= width):
        raise ValueError("goal is outside the map")

    dist = np.full((num_agents, height, width), unreachable, dtype=np.int32)
    frontier = np.zeros((num_agents, height, width), dtype=bool)
    agent_ids = np.arange(num_agents)
    valid_goals = ~obstacle_map[rows, cols]
    if not np.any(valid_goals):
        return dist

    valid_agent_ids = agent_ids[valid_goals]
    valid_rows = rows[valid_goals]
    valid_cols = cols[valid_goals]
    dist[valid_agent_ids, valid_rows, valid_cols] = 0
    frontier[valid_agent_ids, valid_rows, valid_cols] = True

    free = (~obstacle_map)[None, :, :]
    unseen = np.ones((num_agents, height, width), dtype=bool)
    unseen[valid_agent_ids, valid_rows, valid_cols] = False

    distance = 0
    while np.any(frontier):
        distance += 1
        next_frontier = np.zeros_like(frontier)
        next_frontier[:, 1:, :] |= frontier[:, :-1, :]
        next_frontier[:, :-1, :] |= frontier[:, 1:, :]
        next_frontier[:, :, 1:] |= frontier[:, :, :-1]
        next_frontier[:, :, :-1] |= frontier[:, :, 1:]
        next_frontier &= free
        next_frontier &= unseen
        if not np.any(next_frontier):
            break
        dist[next_frontier] = distance
        unseen[next_frontier] = False
        frontier = next_frontier

    return dist
