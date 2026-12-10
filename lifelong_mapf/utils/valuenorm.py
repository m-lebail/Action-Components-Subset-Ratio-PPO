"""Running value normalization for PPO critic targets."""

import torch
from torch import nn


class ValueNorm(nn.Module):
    """Debiased exponential-moving normalization for scalar critic targets."""

    def __init__(self, beta: float = 0.99999, epsilon: float = 1e-5) -> None:
        super().__init__()
        self.beta, self.epsilon = float(beta), float(epsilon)
        self.register_buffer("running_mean", torch.zeros(1))
        self.register_buffer("running_mean_sq", torch.zeros(1))
        self.register_buffer("debiasing_term", torch.zeros(1))

    def _statistics(self) -> tuple[torch.Tensor, torch.Tensor]:
        mean = self.running_mean / self.debiasing_term.clamp_min(self.epsilon)
        mean_sq = self.running_mean_sq / self.debiasing_term.clamp_min(self.epsilon)
        return mean, (mean_sq - mean.square()).clamp_min(1e-2)

    @torch.no_grad()
    def update(self, values: torch.Tensor) -> None:
        values = values.detach().to(device=self.running_mean.device, dtype=self.running_mean.dtype)
        batch_mean, batch_mean_sq = values.mean(), values.square().mean()
        weight = self.beta
        self.running_mean.mul_(weight).add_(batch_mean * (1.0 - weight))
        self.running_mean_sq.mul_(weight).add_(batch_mean_sq * (1.0 - weight))
        self.debiasing_term.mul_(weight).add_(1.0 - weight)

    def normalize(self, values: torch.Tensor) -> torch.Tensor:
        mean, variance = self._statistics()
        return (values - mean) / variance.sqrt()

    def denormalize(self, values: torch.Tensor) -> torch.Tensor:
        mean, variance = self._statistics()
        return values * variance.sqrt() + mean
