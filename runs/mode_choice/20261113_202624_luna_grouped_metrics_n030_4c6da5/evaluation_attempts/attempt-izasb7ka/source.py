import numpy as np


MODES = ["walk", "cycle", "pt", "car"]

FEATURE_NAMES = [
    "ASC_cycle",
    "ASC_pt",
    "ASC_car",
    "beta_time_per_hour",
    "beta_cost",
    "log_time_hours",
    "pt_access_time",
    "pt_waiting_time",
    "pt_interchanges",
    "pt_transfer_walking_time",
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

    # Shared concave time transform permits diminishing marginal disutility.
    for alternative, mode in enumerate(MODES):
        x[:, alternative, 5] = [
            np.log1p(float(row[f"time_{mode}_min"]) / 60.0)
            for row in rows
        ]

    # PT-specific service burdens beyond total journey time.
    for column, field, scale in (
        (6, "pt_access_time_min", 60.0),
        (7, "pt_waiting_time_min", 60.0),
        (8, "pt_n_interchanges", 1.0),
        (9, "pt_transfer_walking_time_min", 60.0),
    ):
        x[:, 2, column] = [
            float(row[field]) / scale for row in rows
        ]

    return x