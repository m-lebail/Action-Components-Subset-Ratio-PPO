"""Constants shared by MAPF environment modules."""

import numpy as np

ACTION_DELTAS = np.array(
    [
        [0, 0],   # stay
        [-1, 0],  # up
        [1, 0],   # down
        [0, -1],  # left
        [0, 1],   # right
    ],
    dtype=np.int32,
)

OBS_CHANNELS = ("agents", "obstacles", "cost_to_go")
GLOBAL_FEATURES = ("goal_coordinates", "global_map")
