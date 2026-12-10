"""Fixed complete action-component partitions used in Secs. 5 and 8."""

from dataclasses import dataclass
from typing import Literal

import torch


PartitionFamily = Literal["joint", "singletons", "adjacent_subsets"]


@dataclass(frozen=True)
class PartitionSpec:
    """Describe one fixed partition of the action components."""

    family: PartitionFamily
    subset_size: int | None = None


@dataclass(frozen=True)
class ComponentSubset:
    """One named subset of component indices."""

    name: str
    indices: tuple[int, ...]


def _resolve_subset_size(
    num_components: int,
    spec: PartitionSpec,
) -> int:
    """Validate a partition specification and return its subset size."""
    fixed_sizes = {
        "joint": num_components,
        "singletons": 1,
    }
    if spec.family in fixed_sizes:
        if spec.subset_size is not None:
            raise ValueError(
                f"The {spec.family} partition does not accept subset_size."
            )
        return fixed_sizes[spec.family]

    if spec.family != "adjacent_subsets":
        raise ValueError(f"Unknown partition family {spec.family!r}.")
    if spec.subset_size is None or spec.subset_size <= 0:
        raise ValueError(
            "adjacent_subsets requires a positive subset_size."
        )
    if num_components % spec.subset_size:
        raise ValueError(
            "adjacent_subsets requires subset_size to divide the number "
            f"of components exactly; got {num_components} and "
            f"{spec.subset_size}."
        )
    return spec.subset_size


def make_partition(
    num_components: int,
    spec: PartitionSpec,
) -> tuple[ComponentSubset, ...]:
    """Build a joint, singleton, or consecutive equal-size partition."""
    if num_components <= 0:
        raise ValueError("num_components must be positive.")

    subset_size = _resolve_subset_size(num_components, spec)
    return tuple(
        ComponentSubset(
            f"subset_{subset_index}",
            tuple(range(start, start + subset_size)),
        )
        for subset_index, start in enumerate(
            range(0, num_components, subset_size)
        )
    )


def partition_matrix(
    partition: tuple[ComponentSubset, ...],
    num_components: int,
    device: torch.device | str | None = None,
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Encode a partition as a subset-component incidence matrix.

    Rows represent subsets and columns represent action components. A valid
    partition therefore has exactly one nonzero entry in every column.
    """
    if not partition:
        raise ValueError("A partition must contain at least one subset.")

    # The resulting matrix lets the losses aggregate per-component quantities
    # into per-subset quantities with a single matrix operation.
    matrix = torch.zeros(
        len(partition),
        num_components,
        device=device,
        dtype=dtype,
    )

    for subset_index, subset in enumerate(partition):
        if not subset.indices:
            raise ValueError("Partition subsets cannot be empty.")
        for component_index in subset.indices:
            if not 0 <= component_index < num_components:
                raise ValueError("Partition component index is out of range.")

            # Increment rather than assign so a duplicated component remains visible.
            matrix[subset_index, component_index] += 1.0

    # A column sum different from one means that a component is either absent
    # or occurs more than once, within one subset or across several subsets.
    # The experiments use only disjoint complete partitions.
    if not torch.all(matrix.sum(dim=0) == 1.0):
        raise ValueError(
            "Subsets must form a disjoint complete partition."
        )
    return matrix
