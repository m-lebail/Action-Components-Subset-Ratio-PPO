"""Reproducibility controls for MAPF experiments."""

import os
import random

import numpy as np
import torch


def configure_reproducibility(seed: int, deterministic: bool = True) -> None:
    """Seed Python, NumPy, and Torch, with the settled MAPF CUDA settings."""
    seed = int(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    if not deterministic:
        torch.use_deterministic_algorithms(False)
        return

    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    if hasattr(torch.backends.cuda.matmul, "allow_tf32"):
        torch.backends.cuda.matmul.allow_tf32 = True
    if hasattr(torch.backends.cudnn, "allow_tf32"):
        torch.backends.cudnn.allow_tf32 = True
    # Fail immediately if a future code change introduces a CUDA operation
    # without a deterministic implementation.
    torch.use_deterministic_algorithms(True)
