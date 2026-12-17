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
    "beta_time_squared_log",
    "beta_cost_pt_car",
    "beta_pt_access_hour",
    "beta_pt_wait_hour",
    "car_license",
    "car_ownership_any",
    "car_ownership_two_plus",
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

    # Mode-specific linear time effects; placeholder walk/cycle costs are omitted.
    for alternative, mode in enumerate(MODES):
        hours = np.array(
            [float(row[f"time_{mode}_min"]) / 60.0 for row in rows],
            dtype=float,
        )
        x[:, alternative, 3 + alternative] = hours
        x[:, alternative, 7] = np.log1p(hours) ** 2

    for alternative, mode in ((2, "pt"), (3, "car")):
        x[:, alternative, 7] = [
            float(row[f"cost_{mode}"])
            for row in rows
        ]

    for i, row in enumerate(rows):
        x[i, 2, 8] = float(row["pt_access_time_min"]) / 60.0
        x[i, 2, 9] = float(row["pt_waiting_time_min"]) / 60.0
        x[i, 3, 10] = float(row["driving_license"])
        ownership = float(row["car_ownership"])
        x[i, 3, 11] = float(ownership >= 1)
        x[i, 3, 12] = float(ownership >= 2)

    return x