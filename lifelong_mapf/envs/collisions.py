"""Hard-blocking conflict resolution for joint MAPF actions."""

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class ConflictResolution:
    final_positions: np.ndarray
    num_conflict_pairs: int


def resolve_hard_blocking(
    old_positions: np.ndarray,
    requested_positions: np.ndarray,
    width: int,
) -> ConflictResolution:
    """Resolve vertex and edge-swap conflicts by forcing movers to wait.

    ``requested_positions`` should already have obstacle/bounds-invalid moves
    converted to waits. The function iterates because blocking one move can
    make another requested move conflict with the newly waiting agent.
    """
    old_positions = np.asarray(old_positions, dtype=np.int32)
    positions = np.asarray(requested_positions, dtype=np.int32).copy()
    if old_positions.shape != positions.shape or old_positions.ndim != 2 or old_positions.shape[1] != 2:
        raise ValueError("old_positions and requested_positions must both be (num_agents, 2)")

    total_conflict_pairs = 0
    while True:
        blockers = np.zeros(old_positions.shape[0], dtype=bool)
        vertex_pairs = _mark_vertex_blockers(old_positions, positions, int(width), blockers)
        edge_pairs = _mark_edge_swap_blockers(old_positions, positions, int(width), blockers)
        if not np.any(blockers):
            break

        total_conflict_pairs += vertex_pairs + edge_pairs
        next_positions = positions.copy()
        next_positions[blockers] = old_positions[blockers]
        if np.array_equal(next_positions, positions):
            break
        positions = next_positions

    return ConflictResolution(
        final_positions=positions.astype(np.int32, copy=False),
        num_conflict_pairs=int(total_conflict_pairs),
    )


def _mark_vertex_blockers(
    old_positions: np.ndarray,
    positions: np.ndarray,
    width: int,
    blockers: np.ndarray,
) -> int:
    num_agents = positions.shape[0]
    if num_agents <= 1:
        return 0

    flat = (positions[:, 0] * width + positions[:, 1]).astype(np.int64, copy=False)
    unique_cells, inverse, counts = np.unique(flat, return_inverse=True, return_counts=True)
    total_pairs = 0

    for subset_id, count in enumerate(counts):
        if count <= 1:
            continue
        members = np.nonzero(inverse == subset_id)[0]
        total_pairs += int(count * (count - 1) // 2)

        cell = unique_cells[subset_id]
        old_flat = (old_positions[members, 0] * width + old_positions[members, 1]).astype(
            np.int64,
            copy=False,
        )
        staying = old_flat == cell
        if np.any(staying):
            blockers[members[~staying]] = True
        else:
            blockers[members] = True

    return total_pairs


def _mark_edge_swap_blockers(
    old_positions: np.ndarray,
    positions: np.ndarray,
    width: int,
    blockers: np.ndarray,
) -> int:
    num_agents = positions.shape[0]
    if num_agents <= 1:
        return 0

    old_flat = (old_positions[:, 0] * width + old_positions[:, 1]).astype(np.int64, copy=False)
    new_flat = (positions[:, 0] * width + positions[:, 1]).astype(np.int64, copy=False)
    moving = old_flat != new_flat
    movers = np.nonzero(moving)[0]
    if movers.size <= 1:
        return 0

    edge_to_agent = {
        (int(old_flat[agent]), int(new_flat[agent])): int(agent)
        for agent in movers
    }
    num_pairs = 0
    seen = set()
    for (src, dst), agent in edge_to_agent.items():
        if (dst, src) not in edge_to_agent:
            continue
        other = edge_to_agent[(dst, src)]
        pair = tuple(sorted((agent, other)))
        if agent == other or pair in seen:
            continue
        seen.add(pair)
        blockers[agent] = True
        blockers[other] = True
        num_pairs += 1
    return num_pairs
