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
    "beta_log_time",
    "beta_cost_pt_car",
    "pt_access_time_hours",
    "pt_waiting_time_hours",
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

    # Mode-specific linear and log time effects; cost placeholders are omitted.
    for alternative, mode in enumerate(MODES):
        hours = [
            float(row[f"time_{mode}_min"]) / 60.0
            for row in rows
        ]
        x[:, alternative, 3 + alternative] = hours
        x[:, alternative, 7] = np.log1p(hours)
        if mode == "pt":
            x[:, alternative, 8] = [
                float(row["cost_pt"])
                for row in rows
            ]
        elif mode == "car":
            x[:, alternative, 8] = [
                float(row["cost_car"])
                for row in rows
            ]

    x[:, 2, 9] = [
        float(row["pt_access_time_min"]) / 60.0
        for row in rows
    ]
    x[:, 2, 10] = [
        float(row["pt_waiting_time_min"]) / 60.0
        for row in rows
    ]

    return x