"""MAPF policy architectures."""

from lifelong_mapf.policies.mat_policy import IndependentMATMAPFPolicy, MATMAPFPolicy


def build_lifelong_mapf_policy(
    in_channels: int,
    height: int,
    width: int,
    *,
    model_dim: int = 96,
    num_blocks: int = 2,
    num_heads: int = 4,
    goal_dim: int = 16,
    local_grid_size: int = 9,
    actor_factorization: str = "autoregressive",
):
    """Construct a MAPF policy with a shared encoder and selected actor."""
    policy_kwargs = dict(
        model_dim=model_dim,
        num_blocks=num_blocks,
        num_heads=num_heads,
        goal_dim=goal_dim,
        local_grid_size=local_grid_size,
    )
    if actor_factorization == "autoregressive":
        return MATMAPFPolicy(in_channels, height, width, **policy_kwargs)
    if actor_factorization == "independent":
        return IndependentMATMAPFPolicy(in_channels, height, width, **policy_kwargs)
    raise ValueError(
        "actor_factorization must be 'autoregressive' or 'independent', "
        f"got {actor_factorization!r}."
    )


__all__ = [
    "IndependentMATMAPFPolicy",
    "MATMAPFPolicy",
    "build_lifelong_mapf_policy",
]
