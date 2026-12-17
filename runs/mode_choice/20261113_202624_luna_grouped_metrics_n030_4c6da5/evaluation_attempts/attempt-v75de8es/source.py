import numpy as np


MODES = ["walk", "cycle", "pt", "car"]

FEATURE_NAMES = [
    "ASC_cycle",
    "ASC_pt",
    "ASC_car",
    "beta_time_per_hour",
    "beta_cost",
    "cycle_time_deviation",
    "pt_time_deviation",
    "car_time_deviation",
    "log_time_hours",
    "pt_access_time",
    "pt_wait_time",
    "pt_interchanges",
    "car_license",
    "car_ownership",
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

    # Shared time and cost coefficients.
    for alternative, mode in enumerate(MODES):
        x[:, alternative, 3] = [
            float(row[f"time_{mode}_min"]) / 60.0
            for row in rows
        ]
        x[:, alternative, 4] = [
            float(row[f"cost_{mode}"])
            for row in rows
        ]

    # Mode-specific deviations from the shared time sensitivity.
    for alternative, mode, column in (
        (1, "cycle", 5),
        (2, "pt", 6),
        (3, "car", 7),
    ):
        x[:, alternative, column] = [
            float(row[f"time_{mode}_min"]) / 60.0
            for row in rows
        ]

    # Shared concave time transform permits diminishing marginal disutility.
    for alternative, mode in enumerate(MODES):
        x[:, alternative, 8] = [
            np.log1p(float(row[f"time_{mode}_min"]) / 60.0)
            for row in rows
        ]

    # PT-specific service components, measured in hours except interchanges.
    x[:, 2, 9] = [float(row["pt_access_time_min"]) / 60.0 for row in rows]
    x[:, 2, 10] = [float(row["pt_waiting_time_min"]) / 60.0 for row in rows]
    x[:, 2, 11] = [float(row["pt_n_interchanges"]) for row in rows]

    # Car availability shifts car utility; ownership is an ordinal access proxy.
    x[:, 3, 12] = [float(row["driving_license"]) for row in rows]
    x[:, 3, 13] = [float(row["car_ownership"]) for row in rows]

    return x