"""Public dataclasses for the vectorized MAPF API."""

from dataclasses import dataclass
from typing import Dict

import numpy as np


@dataclass(frozen=True)
class MAPFReset:
    obs: np.ndarray
    action_mask: np.ndarray
    global_features: Dict[str, np.ndarray]
    info: Dict[str, np.ndarray]


@dataclass(frozen=True)
class MAPFStep:
    obs: np.ndarray
    reward: np.ndarray
    terminated: np.ndarray
    truncated: np.ndarray
    action_mask: np.ndarray
    global_features: Dict[str, np.ndarray]
    info: Dict[str, np.ndarray]
