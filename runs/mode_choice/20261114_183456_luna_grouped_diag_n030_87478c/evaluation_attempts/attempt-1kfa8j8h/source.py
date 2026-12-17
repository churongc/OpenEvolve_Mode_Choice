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
    "beta_cost_pt",
    "beta_cost_car",
    "pt_rail_time_hours",
    "pt_access_time_hours",
    "pt_waiting_time_hours",
    "pt_interchanges",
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
        if mode == "pt":
            x[:, alternative, 7] = [
                float(row["cost_pt"])
                for row in rows
            ]
        elif mode == "car":
            x[:, alternative, 8] = [
                float(row["cost_car"])
                for row in rows
            ]

    # PT components refine total time sensitivity.
    x[:, 2, 9] = [
        float(row["pt_rail_time_min"]) / 60.0
        for row in rows
    ]
    x[:, 2, 10] = [
        float(row["pt_access_time_min"]) / 60.0
        for row in rows
    ]
    x[:, 2, 11] = [
        float(row["pt_waiting_time_min"]) / 60.0
        for row in rows
    ]
    x[:, 2, 12] = [
        float(row["pt_n_interchanges"])
        for row in rows
    ]

    return x