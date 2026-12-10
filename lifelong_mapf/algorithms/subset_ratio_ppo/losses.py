"""Subset-ratio PPO and Mixture-Transfer Weighting.

This module implements the actor objectives developed in the paper. The
hybrid-mixture interpretation is given in Sec. 5, MTW in Sec. 6, and the
partition-comparability conventions in Sec. 7.

The actor objective is shared by all retained methods.  The partition controls
whether its ratios are joint, singleton or adjacent-component ratios.  Local
PPO bounds use the multiplicative square-root convention

    [(1 - epsilon)**sqrt(|G|), (1 + epsilon)**sqrt(|G|)].

Mixture-Transfer Weighting (MTW) is an optional detached modifier of each
subset surrogate. Its transfer bounds are inherited from the subset's local
PPO interval, so it introduces no additional coefficient.
"""

from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class SubsetRatioPPOLossOutput:
    """The maximized actor objective and metrics."""

    actor_objective: torch.Tensor
    metrics: dict[str, torch.Tensor]


def subset_ratio_ppo_actor_objective(
    log_ratio_components: torch.Tensor,
    advantages: torch.Tensor,
    active_components: torch.Tensor,
    partition_matrix: torch.Tensor,
    clip_epsilon: float,
    *,
    use_mixture_transfer_weighting: bool = False,
) -> SubsetRatioPPOLossOutput:
    """Compute subset-ratio PPO for one fixed complete partition.

    ``log_ratio_components`` contains the sampled component log ratios
    ``log pi_theta(a_i|h_i) - log mu(a_i|h_i)``.  The partition rows define
    the subsets ``G`` whose ratios are used by the actor objective. This is
    the clipped component-subset objective from Sec. 5, with the size-aware
    clipping and expected-subset-size normalization defined in Sec. 7.
    """
    # Validate inputs and move them to a common device and dtype.
    _validate_inputs(
        log_ratio_components,
        advantages,
        active_components,
        partition_matrix,
        clip_epsilon,
    )
    dtype = log_ratio_components.dtype
    device = log_ratio_components.device
    advantages = advantages.reshape(-1)

    active = active_components.to(device=device, dtype=dtype)
    partition = partition_matrix.to(device=device, dtype=dtype)

    # Compute subset log ratios and sizes, then identify valid subsets and
    # transitions containing at least one active component.
    component_log_ratios = log_ratio_components * active
    subset_log_ratios = component_log_ratios @ partition.T
    active_subset_sizes = active @ partition.T
    valid_subsets = active_subset_sizes > 0.0
    live_samples = active.sum(dim=-1) > 0.0

    # Every valid subset receives the same actor-loss weight
    # w_G = 1 / |G_t|, making equal subset importance the general convention.
    subset_weights = valid_subsets.to(dtype)
    subset_weights = subset_weights / subset_weights.sum(
        dim=-1, keepdim=True
    ).clamp_min(torch.finfo(dtype).eps)

    expected_subset_size = (
        subset_weights * active_subset_sizes
    ).sum(dim=-1)

    # Scale the PPO bounds by the square root of the active subset size.
    clip_exponents = active_subset_sizes.clamp_min(1.0).sqrt()
    lower_log = (
        subset_log_ratios.new_tensor(1.0 - clip_epsilon).log()
        * clip_exponents
    )
    upper_log = (
        subset_log_ratios.new_tensor(1.0 + clip_epsilon).log()
        * clip_exponents
    )
    # Advantages are defined per transition. Add a subset dimension so the
    # same advantage is broadcast over every subset ratio of that transition.
    expanded_advantages = advantages.unsqueeze(-1)

    # Form the ordinary importance-weighted surrogate rho^G * A.
    raw_surrogate = subset_log_ratios.exp() * expanded_advantages

    # Clipping in log space is equivalent to clipping rho^G to its
    # size-aware multiplicative interval, while avoiding an unnecessary
    # exp -> clamp -> log round trip.
    clipped_surrogate = (
        subset_log_ratios.clamp(min=lower_log, max=upper_log).exp()
        * expanded_advantages
    )

    # Standard PPO clipping is applied to each subset surrogate.
    ppo_surrogate = torch.minimum(raw_surrogate, clipped_surrogate)
    ppo_gradient_mask = (
        torch.where(
            expanded_advantages >= 0.0,
            subset_log_ratios <= upper_log,
            subset_log_ratios >= lower_log,
        )
        & valid_subsets
    )

    # These are the detached directional weights alpha_G. They remain one
    # when Mixture-Transfer Weighting is disabled.
    directional_weights = torch.where(
        valid_subsets,
        torch.ones_like(subset_log_ratios),
        torch.zeros_like(subset_log_ratios),
    )
    transfer_metrics: dict[str, torch.Tensor] = {}

    if use_mixture_transfer_weighting:
        # Replace the unit weights with detached directional attenuations
        # alpha_{t,G} derived from the complement transfer ratios T^{-G}.
        # This rescales surviving subset surrogates without changing PPO's
        # own directional clipping decisions.
        directional_weights, transfer_metrics = (
            _mixture_transfer_weights(
                subset_log_ratios=subset_log_ratios,
                subset_weights=subset_weights,
                valid_subsets=valid_subsets,
                advantages=advantages,
                lower_log=lower_log,
                upper_log=upper_log,
            )
        )

    # Expected-subset-size normalization makes the first-order actor gradient
    # at pi_theta=mu identical for joint, adjacent, and singleton partitions.
    # The directional weights alpha_G are detached by construction.
    per_sample_objective = (
        subset_weights.detach() * directional_weights * ppo_surrogate
    ).sum(dim=-1) / expected_subset_size.detach().clamp_min(
        torch.finfo(dtype).eps
    )
    actor_objective = (
        per_sample_objective[live_samples].mean()
        if bool(live_samples.any())
        else per_sample_objective.sum() * 0.0
    )

    # This diagnostic mask intersects PPO's clipping decision with nonzero
    # advantages. It does not participate in the actor objective.
    gradient_mask = (
        ppo_gradient_mask & (expanded_advantages != 0.0)
    )

    # Summarize the reported metrics
    metrics = _core_metrics(
        subset_log_ratios=subset_log_ratios,
        subset_weights=subset_weights,
        valid_subsets=valid_subsets,
        live_samples=live_samples,
        gradient_mask=gradient_mask,
        directional_weights=directional_weights,
    )
    metrics.update(transfer_metrics)
    
    # Return the maximized actor objective and metrics.
    return SubsetRatioPPOLossOutput(actor_objective, metrics)


def joint_approx_kl(
    log_ratio_components: torch.Tensor,
) -> torch.Tensor:
    """Estimate the behavior-to-deployed reverse KL on the rollout batch.

    Each input entry is a sampled component log-ratio

        ell_i = log pi_theta(a_i | context_i)
                - log mu(a_i | context_i).

    With the independent actor, the joint policies factor as products over
    components, so ``sum_i ell_i`` is exactly ``log(pi_theta(a | s) / mu(a | s))``. 
    
    With the autoregressive actor, both policies factor by the same fixed decoding order,

        pi(a | s) = product_i pi_i(a_i | s, a_{<i}),

    and every component log-probability is evaluated using the same sampled
    action prefix. The sum is therefore the exact joint log-ratio in this case as well. 


    Let ``x`` denote this joint log-ratio and ``rho = exp(x)``. For actions
    sampled from the behavior policy,

        E_mu[rho - 1 - log(rho)]
        = E_mu[rho] - 1 + E_mu[log(mu / pi_theta)]
        = D_KL(mu || pi_theta),

    because ``E_mu[rho] = sum_a pi_theta(a | s) = 1``. Thus the population
    identity is exact when the two policies have the same action support. The
    word "approx" refers to estimating its state-action expectation with the
    finite rollout batch. The per-sample expression is nonnegative because
    ``exp(x) >= 1 + x``, which makes it a stable signal for PPO epoch stopping.

    This is the nonnegative estimator used by Stable-Baselines3 in ``stable_baselines3/ppo/ppo.py``. 
    """
    
    joint_log_ratio = log_ratio_components.sum(dim=-1).to(torch.float64)
    return (
        joint_log_ratio.exp() - 1.0 - joint_log_ratio
    ).mean()


@torch.no_grad()
def _mixture_transfer_weights(
    subset_log_ratios: torch.Tensor,
    subset_weights: torch.Tensor,
    valid_subsets: torch.Tensor,
    advantages: torch.Tensor,
    lower_log: torch.Tensor,
    upper_log: torch.Tensor,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Compute detached directional Mixture-Transfer Weights from Sec. 6.

    For subset ``G``,

        T^{-G} = (1 / (1-w_G))
                 sum_{H != G} w_H rho^H / rho_joint.

    Positive-advantage terms are attenuated only below ``1/u_G``.
    Negative-advantage terms are attenuated only above ``1/l_G``.
    """

    # MTW changes the magnitude of each subset surrogate, but the actor cannot
    # optimize through alpha itself.
    logs = subset_log_ratios.detach().to(torch.float64)

    # These are the actor-loss weights w_G, already renormalized over the
    # valid subsets of each transition by the caller.
    w = subset_weights.detach().to(torch.float64)
    valid = valid_subsets
    tiny = torch.finfo(torch.float64).tiny

    # Since the subsets form a complete partition,
    #
    #   log rho_joint = sum_G log rho^G.
    #
    # Each branch transfer is rho^G / rho_joint. Their weighted sum is the
    # global mixture-to-deployed transfer ratio
    #
    #   T = (sum_G w_G rho^G) / rho_joint.
    log_joint_ratio = logs.sum(dim=-1, keepdim=True)
    branch_transfer = (logs - log_joint_ratio).exp()
    weighted_transfer = w * branch_transfer
    global_transfer = weighted_transfer.sum(dim=-1, keepdim=True)

    # Remove G's contribution from T and renormalize the remaining weights.
    # Broadcasting computes one complement ratio T^{-G} for every (t, G)
    # without explicitly constructing a different mixture for each subset.
    remaining_subset_weight = 1.0 - w
    subset_transfer = (
        (global_transfer - weighted_transfer).clamp_min(tiny)
        / remaining_subset_weight.clamp_min(tiny)
    )

    # A local PPO interval [l_G, u_G] induces the reciprocal transfer interval
    # [1/u_G, 1/l_G].
    lower_transfer = (-upper_log.detach().to(torch.float64)).exp()
    upper_transfer = (-lower_log.detach().to(torch.float64)).exp()
    positive_advantage = advantages.detach().unsqueeze(-1) >= 0.0

    # Directional attenuation is
    #
    #   alpha = min(1, T^{-G} / (1/u_G))  when A >= 0,
    #   alpha = min(1, (1/l_G) / T^{-G})  when A < 0.
    #
    # Computing it in log space is numerically stable. Clamping log(alpha) at
    # zero guarantees 0 < alpha <= 1, so MTW can attenuate but never amplify.
    log_alpha = torch.where(
        positive_advantage,
        subset_transfer.log() - lower_transfer.log(),
        upper_transfer.log() - subset_transfer.log(),
    ).clamp_max(0.0)
    alpha = log_alpha.exp()

    # With one valid subset, the mixture is the deployed joint policy, so
    # there is no transfer mismatch. MTW must therefore be the identity.
    # Invalid subsets receive zero because they never enter the actor loss.
    multiple_subsets = valid.sum(dim=-1, keepdim=True) > 1
    alpha = torch.where(
        multiple_subsets,
        alpha,
        torch.ones_like(alpha),
    )
    alpha = torch.where(
        valid,
        alpha,
        torch.zeros_like(alpha),
    )

    # Report only valid pairs. The alpha mean describes average retained
    # weight, q05 exposes its strongly attenuated tail, and the transfer
    # quantiles summarize the empirical distribution of T^{-G}.
    valid_alpha = alpha[valid]
    valid_subset_transfer = subset_transfer[valid]
    if valid_alpha.numel():
        alpha_mean = valid_alpha.mean()
        alpha_q05 = torch.quantile(valid_alpha, 0.05)
        transfer_q05 = torch.quantile(
            valid_subset_transfer, 0.05
        )
        transfer_q95 = torch.quantile(
            valid_subset_transfer, 0.95
        )
    else:
        zero = logs.sum() * 0.0
        alpha_mean = alpha_q05 = zero
        transfer_q05 = transfer_q95 = zero

    # The activation fraction measures how often MTW changes a valid pair. It
    # is intentionally independent of whether ordinary PPO also clips it.
    attenuated = (alpha < 1.0) & valid
    valid_count = valid.sum().clamp_min(1).to(torch.float64)
    metrics = {
        "mixture_transfer_alpha_mean": alpha_mean,
        "mixture_transfer_alpha_q05": alpha_q05,
        "mixture_transfer_alpha_attenuated_pair_fraction": (
            attenuated.sum().to(torch.float64) / valid_count
        ),
        "subset_mixture_transfer_ratio_q05": transfer_q05,
        "subset_mixture_transfer_ratio_q95": transfer_q95,
    }

    # Match the actor's original dtype before multiplying alpha by the
    # surrogate and before returning scalar metrics to the trainer.
    return alpha.to(dtype=subset_log_ratios.dtype), {
        key: value.to(dtype=subset_log_ratios.dtype)
        for key, value in metrics.items()
    }


@torch.no_grad()
def _core_metrics(
    subset_log_ratios: torch.Tensor,
    subset_weights: torch.Tensor,
    valid_subsets: torch.Tensor,
    live_samples: torch.Tensor,
    gradient_mask: torch.Tensor,
    directional_weights: torch.Tensor,
) -> dict[str, torch.Tensor]:
    """Summarize clipping, ratio variance, and the divergence decomposition."""

    # Metrics must not retain the actor graph. 
    logs = subset_log_ratios.detach().to(torch.float64)

    # These are the actor-loss mixture weights w_G. Valid ratios include every
    # usable (transition, subset) pair, whereas gradient ratios include only
    # pairs that survive directional PPO clipping and have nonzero advantage.
    w = subset_weights.detach().to(torch.float64)
    valid_count = valid_subsets.sum().clamp_min(1).to(torch.float64)
    valid_ratios = logs[valid_subsets].exp()
    gradient_ratios = logs[gradient_mask].exp()

    # Fallback for an empty set of live transitions or PPO-surviving pairs.
    zero = logs.sum() * 0.0

    # Compute the mixture importance ratio
    #
    #   rho_bar = sum_G w_G rho^G
    #
    # with log-sum-exp. Invalid subsets have w_G=0 and therefore contribute -infinity before 
    # the reduction. Since the subsets form a partition, summing their log-ratios gives the deployed joint log-ratio exactly.
    log_w = torch.where(
        w > 0.0,
        w.log(),
        torch.full_like(w, -torch.inf),
    )
    log_mixture_ratio = torch.logsumexp(
        log_w + logs, dim=-1
    )
    log_joint_ratio = logs.sum(dim=-1)
    mixture_ratio = log_mixture_ratio.exp()
    joint_ratio = log_joint_ratio.exp()

    # Transitions without an active action component do not define a useful policy ratio and are excluded from transition-level statistics.
    live_mixture = mixture_ratio[live_samples]
    live_log_mixture = log_mixture_ratio[live_samples]
    live_joint = joint_ratio[live_samples]
    live_log_joint = log_joint_ratio[live_samples]
    
    # If there are any live transitions, compute the three terms in the transfer-divergence decomposition. Otherwise, return zero for all three.
    if live_mixture.numel():
        # Behavior -> mixture:
        # E_mu[rho_bar - 1 - log(rho_bar)] = KL(mu || q_bar).
        behavior_to_hybrid = (
            live_mixture - 1.0 - live_log_mixture
        ).mean()

        # Behavior -> deployed:
        # E_mu[rho_joint - 1 - log(rho_joint)] = KL(mu || pi_theta).
        behavior_to_deployed = (
            live_joint - 1.0 - live_log_joint
        ).mean()

        # Mixture -> deployed:
        # E_mu[rho_bar log(rho_bar/rho_joint) - rho_bar + rho_joint]
        # = KL(q_bar || pi_theta). The two linear terms make the sampled
        # integrand nonnegative without changing its population expectation.
        hybrid_to_deployed = (
            live_mixture * (live_log_mixture - live_log_joint)
            - live_mixture
            + live_joint
        ).mean()

        # Use the empirical population variance of the rollout batch 
        importance_ratio_variance = live_mixture.var(unbiased=False)
        joint_ratio_variance = live_joint.var(unbiased=False)
    else:
        behavior_to_hybrid = behavior_to_deployed = zero
        hybrid_to_deployed = zero
        importance_ratio_variance = joint_ratio_variance = zero

    # alpha_{t,G}=1 without MTW. With MTW, multiplying alpha by PPO's binary
    # mask measures the softly retained gradient-pair mass.
    valid_directional_weights = directional_weights[valid_subsets].to(
        torch.float64
    )
    return {
        # Hard fraction of valid pairs that survive ordinary PPO clipping.
        "nonzero_gradient_pair_fraction": (
            gradient_mask.sum().to(torch.float64) / valid_count
        ),
        # Mean retained pair weight after both PPO clipping and MTW.
        "effective_gradient_pair_weight_mean": (
            (
                valid_directional_weights
                * gradient_mask[valid_subsets].to(torch.float64)
            ).sum()
            / valid_count
        ),
        # Pooled variance of rho^G over every valid (transition, subset) pair.
        "subset_ratio_variance": valid_ratios.var(unbiased=False),
        # The same pooled variance restricted to PPO-surviving pairs. MTW
        # attenuation is intentionally not used as another binary mask.
        "unmasked_subset_ratio_variance": (
            gradient_ratios.var(unbiased=False)
            if gradient_ratios.numel()
            else zero
        ),
        # Transition-level variances of rho_bar and rho_joint, respectively.
        "variance_importance_ratio": importance_ratio_variance,
        "joint_importance_ratio_variance": joint_ratio_variance,
        # The three quantities in the transfer-divergence decomposition.
        "behavior_to_hybrid_approx_kl": behavior_to_hybrid,
        "hybrid_to_deployed_approx_kl": hybrid_to_deployed,
        "behavior_to_deployed_approx_kl": behavior_to_deployed,
    }


def _validate_inputs(
    log_ratio_components: torch.Tensor,
    advantages: torch.Tensor,
    active_components: torch.Tensor,
    partition_matrix: torch.Tensor,
    clip_epsilon: float,
) -> None:
    if log_ratio_components.ndim != 2:
        raise ValueError(
            "log_ratio_components must have shape [batch, components]."
        )
    if active_components.shape != log_ratio_components.shape:
        raise ValueError(
            "active_components must match log_ratio_components."
        )
    if advantages.reshape(-1).shape[0] != log_ratio_components.shape[0]:
        raise ValueError("advantages must contain one value per transition.")
    if partition_matrix.ndim != 2:
        raise ValueError(
            "partition_matrix must have shape [subsets, components]."
        )
    if partition_matrix.shape[-1] != log_ratio_components.shape[-1]:
        raise ValueError("partition_matrix has the wrong component count.")
    if not 0.0 <= float(clip_epsilon) < 1.0:
        raise ValueError("clip_epsilon must lie in [0, 1).")

    partition = partition_matrix.detach()
    if not bool(torch.all((partition == 0.0) | (partition == 1.0))):
        raise ValueError("partition_matrix must be binary.")
    if not bool(torch.all(partition.sum(dim=-1) > 0.0)):
        raise ValueError("Partition subsets cannot be empty.")
    if not bool(torch.all(partition.sum(dim=0) == 1.0)):
        raise ValueError(
            "partition_matrix must be a disjoint complete partition."
        )
