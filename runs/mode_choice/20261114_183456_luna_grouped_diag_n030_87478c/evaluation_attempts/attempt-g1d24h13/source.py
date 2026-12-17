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
    "beta_cost_pt_car",
    "beta_pt_access_hour",
]


def build_features(rows):
    """
    Return an array with shape:
    observations × alternatives × parameters.

    Alternative order: walk, cycle, pt, car.
    """
    n = len(rows)
    x = np.zeros((n, 4, len(FEATURE_NAMES)), dtype=float)

    # Alternative-specific constants; walk is the reference.
    x[:, 1, 0] = 1.0
    x[:, 2, 1] = 1.0
    x[:, 3, 2] = 1.0

    # Alternative-specific linear time effects.
    for alternative, mode in enumerate(MODES):
        x[:, alternative, 3 + alternative] = [
            float(row[f"time_{mode}_min"]) / 60.0 for row in rows
        ]

    # Shared monetary sensitivity for the observed PT and car costs.
    for i, row in enumerate(rows):
        x[i, 2, 7] = float(row["cost_pt"])
        x[i, 3, 7] = float(row["cost_car"])
        x[i, 2, 8] = float(row["pt_access_time_min"]) / 60.0

    return x