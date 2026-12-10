"""Torch policy output contract used by MAPF PPO."""

from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class TorchPolicyStep:
    actions: torch.Tensor
    log_probs: torch.Tensor
    values: torch.Tensor
