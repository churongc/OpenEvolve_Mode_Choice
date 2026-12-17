import numpy as np


MODES = ["walk", "cycle", "pt", "car"]

FEATURE_NAMES = [
    "ASC_cycle",
    "ASC_pt",
    "ASC_car",
    "time_walk_hours",
    "time_cycle_hours",
    "time_pt_hours",
    "time_car_hours",
    "cost_pt",
    "cost_car",
    "car_license",
    "car_ownership_1",
    "car_ownership_2",
    "car_purpose_HBW",
]


def build_features(rows):
    """
    Return an array with shape:
    observations × alternatives × parameters.

    Alternative order: walk, cycle, pt, car.
    """
    n = len(rows)
    columns = {name: i for i, name in enumerate(FEATURE_NAMES)}
    x = np.zeros((n, 4, len(FEATURE_NAMES)), dtype=float)

    # Alternative-specific constants; ASC_walk is fixed to zero.
    x[:, 1, columns["ASC_cycle"]] = 1.0
    x[:, 2, columns["ASC_pt"]] = 1.0
    x[:, 3, columns["ASC_car"]] = 1.0

    # Mode-specific time slopes allow distinct sensitivities.
    for alternative, mode in enumerate(MODES):
        x[:, alternative, columns[f"time_{mode}_hours"]] = [
            float(row[f"time_{mode}_min"]) / 60.0 for row in rows
        ]

    # Monetary costs are available only for PT and car.
    x[:, 2, columns["cost_pt"]] = [float(row["cost_pt"]) for row in rows]
    x[:, 3, columns["cost_car"]] = [float(row["cost_car"]) for row in rows]

    # Car availability and commute-purpose utility terms.
    x[:, 3, columns["car_license"]] = [
        float(row["driving_license"]) for row in rows
    ]
    x[:, 3, columns["car_ownership_1"]] = [
        float(float(row["car_ownership"]) == 1.0) for row in rows
    ]
    x[:, 3, columns["car_ownership_2"]] = [
        float(float(row["car_ownership"]) == 2.0) for row in rows
    ]
    x[:, 3, columns["car_purpose_HBW"]] = [
        float(row["purpose_HBW"]) for row in rows
    ]

    return x