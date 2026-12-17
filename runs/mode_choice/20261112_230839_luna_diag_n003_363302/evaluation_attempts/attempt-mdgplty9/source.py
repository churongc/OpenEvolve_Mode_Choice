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
    "car_driving_license",
    "car_ownership_category_1",
    "car_ownership_category_2",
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

    # Mode-specific time coefficients and a shared cost coefficient.
    for alternative, mode in enumerate(MODES):
        x[:, alternative, 3 + alternative] = [
            float(row[f"time_{mode}_min"]) / 60.0
            for row in rows
        ]
        x[:, alternative, 7] = [
            float(row[f"cost_{mode}"])
            for row in rows
        ]

    # Car-specific license and categorical ownership associations.
    x[:, 3, 8] = [float(row["driving_license"]) for row in rows]
    x[:, 3, 9] = [float(row["car_ownership"]) == 1.0 for row in rows]
    x[:, 3, 10] = [float(row["car_ownership"]) == 2.0 for row in rows]

    return x