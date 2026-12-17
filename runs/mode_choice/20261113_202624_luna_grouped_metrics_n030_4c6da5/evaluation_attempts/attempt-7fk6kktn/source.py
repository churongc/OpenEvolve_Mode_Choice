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
    "cycle_distance",
    "car_license",
    "car_ownership_car",
    "car_ownership_pt",
    "female_cycle",
    "age_car",
    "business_car",
    "commute_car",
    "peak_pt",
    "peak_car",
    "license_pt",
    "license_cycle",
]


def build_features(rows):
    """
    Return an array with shape:
    observations × alternatives × parameters.

    Alternative order: walk, cycle, pt, car.
    """
    n = len(rows)
    k = len(FEATURE_NAMES)
    x = np.zeros((n, 4, k), dtype=float)
    col = {name: i for i, name in enumerate(FEATURE_NAMES)}

    # Alternative-specific constants; ASC_walk is fixed to zero.
    x[:, 1, col["ASC_cycle"]] = 1.0
    x[:, 2, col["ASC_pt"]] = 1.0
    x[:, 3, col["ASC_car"]] = 1.0

    # Shared time and cost coefficients.
    for alternative, mode in enumerate(MODES):
        x[:, alternative, col["beta_time_per_hour"]] = [
            float(row[f"time_{mode}_min"]) / 60.0
            for row in rows
        ]
        x[:, alternative, col["beta_cost"]] = [
            float(row[f"cost_{mode}"])
            for row in rows
        ]

    # Mode-specific time deviations from the shared time sensitivity.
    for alternative, mode, column in (
        (1, "cycle", col["cycle_time_deviation"]),
        (2, "pt", col["pt_time_deviation"]),
        (3, "car", col["car_time_deviation"]),
    ):
        x[:, alternative, column] = [
            float(row[f"time_{mode}_min"]) / 60.0
            for row in rows
        ]

    # Shared concave time transform permits diminishing marginal disutility.
    for alternative, mode in enumerate(MODES):
        x[:, alternative, col["log_time_hours"]] = [
            np.log1p(float(row[f"time_{mode}_min"]) / 60.0)
            for row in rows
        ]

    # Transit service components and interchange penalty.
    x[:, 2, col["pt_access_time"]] = [
        float(row["pt_access_time_min"]) / 60.0 for row in rows
    ]
    x[:, 2, col["pt_wait_time"]] = [
        float(row["pt_waiting_time_min"]) / 60.0 for row in rows
    ]
    x[:, 2, col["pt_interchanges"]] = [
        float(row["pt_n_interchanges"]) for row in rows
    ]

    # Mode access and observed preference heterogeneity.
    x[:, 1, col["cycle_distance"]] = [
        float(row["distance"]) / 1000.0 for row in rows
    ]
    x[:, 3, col["car_license"]] = [
        float(row["driving_license"]) for row in rows
    ]
    x[:, 3, col["car_ownership_car"]] = [
        float(row["car_ownership"]) for row in rows
    ]
    x[:, 2, col["car_ownership_pt"]] = [
        float(row["car_ownership"]) for row in rows
    ]
    x[:, 1, col["female_cycle"]] = [
        float(row["female"]) for row in rows
    ]
    x[:, 3, col["age_car"]] = [
        float(row["age"]) / 50.0 for row in rows
    ]
    x[:, 3, col["business_car"]] = [
        float(row["purpose_B"]) for row in rows
    ]
    x[:, 3, col["commute_car"]] = [
        float(row["purpose_HBW"]) for row in rows
    ]

    # A broad commute-period indicator from the supplied clock field.
    x[:, 2, col["peak_pt"]] = [
        float(6.0 <= float(row["start_time_linear"]) < 10.0)
        for row in rows
    ]
    x[:, 3, col["peak_car"]] = [
        float(6.0 <= float(row["start_time_linear"]) < 10.0)
        for row in rows
    ]
    x[:, 2, col["license_pt"]] = [
        float(row["driving_license"]) for row in rows
    ]
    x[:, 1, col["license_cycle"]] = [
        float(row["driving_license"]) for row in rows
    ]

    return x