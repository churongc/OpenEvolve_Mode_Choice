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
    "pt_access_time",
    "pt_wait_time",
    "pt_interchanges",
    "car_time_squared",
    "time_squared_shared",
    "cycling_distance",
    "car_licensed",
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
    "cycle_time_squared",
    "pt_time_squared",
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

    # Mode-specific time deviations from the shared time sensitivity.
    for alternative, mode, column in (
        (1, "cycle", 5),
        (2, "pt", 6),
        (3, "car", 7),
    ):
        x[:, alternative, column] = [
            float(row[f"time_{mode}_min"]) / 60.0
            for row in rows
        ]

    # PT access and waiting are service burdens; interchanges are a transfer penalty.
    x[:, 2, 8] = [
        float(row["pt_access_time_min"]) / 60.0 for row in rows
    ]
    x[:, 2, 9] = [
        float(row["pt_waiting_time_min"]) / 60.0 for row in rows
    ]
    x[:, 2, 10] = [
        float(row["pt_n_interchanges"]) for row in rows
    ]

    # Shared curvature permits diminishing disutility for longer journeys.
    x[:, :, 11] = np.column_stack([
        (float(row[f"time_{mode}_min"]) / 60.0) ** 2
        for mode in MODES
        for row in rows
    ]).reshape(4, n).T

    # Alternative-specific time curvature complements the shared curve.
    x[:, 1, 24] = [
        (float(row["time_cycle_min"]) / 60.0) ** 2 for row in rows
    ]
    x[:, 2, 25] = [
        (float(row["time_pt_min"]) / 60.0) ** 2 for row in rows
    ]

    # Distance can make cycling relatively less attractive.
    x[:, 1, 12] = [
        float(row["distance"]) / 1000.0 for row in rows
    ]

    # Household car access and license are alternative-specific utility shifts.
    x[:, 3, 13] = [
        float(row["driving_license"]) for row in rows
    ]
    x[:, 3, 14] = [
        float(row["car_ownership"]) for row in rows
    ]
    x[:, 2, 15] = [
        float(row["car_ownership"]) for row in rows
    ]

    # Basic demographic and purpose-specific heterogeneity.
    x[:, 1, 16] = [
        float(row["female"]) for row in rows
    ]
    x[:, 3, 17] = [
        float(row["age"]) / 50.0 for row in rows
    ]
    x[:, 3, 18] = [
        float(row["purpose_B"]) for row in rows
    ]
    x[:, 3, 19] = [
        float(row["purpose_HBW"]) for row in rows
    ]

    # Time-of-day indicators are derived from the supplied linear clock field.
    x[:, 2, 20] = [
        float(6.0 <= float(row["start_time_linear"]) < 10.0)
        for row in rows
    ]
    x[:, 3, 21] = [
        float(6.0 <= float(row["start_time_linear"]) < 10.0)
        for row in rows
    ]

    # License may affect the relative appeal of transit and cycling.
    x[:, 2, 22] = [
        float(row["driving_license"]) for row in rows
    ]
    x[:, 1, 23] = [
        float(row["driving_license"]) for row in rows
    ]

    return x