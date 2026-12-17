import numpy as np


MODES = ["walk", "cycle", "pt", "car"]

FEATURE_NAMES = [
    "ASC_cycle",
    "ASC_pt",
    "ASC_car",
    "beta_time_walk_per_hour",
    "beta_time_cycle_per_hour",
    "beta_time_pt_per_hour",
    "beta_time_car_per_hour",
    "beta_cost",
    "beta_log_time",
]


def build_features(rows):
    """
    Return an array with shape:
    observations × alternatives × parameters.

    Alternative order: walk, cycle, pt, car.
    """
    n = len(rows)
    x = np.zeros((n, 4, len(FEATURE_NAMES)), dtype=float)

    # Alternative-specific constants; ASC_walk is fixed to zero.
    x[:, 1, 0] = 1.0
    x[:, 2, 1] = 1.0
    x[:, 3, 2] = 1.0

    # Mode-specific linear time effects, shared log-time curvature, and cost.
    for alternative, mode in enumerate(MODES):
        hours = np.array(
            [float(row[f"time_{mode}_min"]) / 60.0 for row in rows],
            dtype=float,
        )
        x[:, alternative, 3 + alternative] = hours
        x[:, alternative, 7] = [
            float(row[f"cost_{mode}"])
            for row in rows
        ]
        x[:, alternative, 8] = np.log1p(np.maximum(hours, 0.0))

    return x