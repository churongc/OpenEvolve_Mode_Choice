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
    "PT_rail_time",
    "PT_bus_time",
    "PT_transfer_walk_time",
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

    # A modest curvature basis lets the car time penalty flatten on long trips.
    x[:, 3, 11] = [
        (float(row["time_car_min"]) / 60.0) ** 2 for row in rows
    ]

    # PT time composition: distinguish in-vehicle rail/bus and transfer walking.
    x[:, 2, 12] = [
        float(row["pt_rail_time_min"]) / 60.0 for row in rows
    ]
    x[:, 2, 13] = [
        float(row["pt_bus_time_min"]) / 60.0 for row in rows
    ]
    x[:, 2, 14] = [
        float(row["pt_transfer_walking_time_min"]) / 60.0 for row in rows
    ]

    # Distance can make cycling relatively less attractive.
    x[:, 1, 15] = [
        float(row["distance"]) / 1000.0 for row in rows
    ]

    # Household car access and license are alternative-specific utility shifts.
    x[:, 3, 16] = [
        float(row["driving_license"]) for row in rows
    ]
    x[:, 3, 17] = [
        float(row["car_ownership"]) for row in rows
    ]
    x[:, 2, 18] = [
        float(row["car_ownership"]) for row in rows
    ]

    # Basic demographic and purpose-specific heterogeneity.
    x[:, 1, 19] = [
        float(row["female"]) for row in rows
    ]
    x[:, 3, 20] = [
        float(row["age"]) / 50.0 for row in rows
    ]
    x[:, 3, 21] = [
        float(row["purpose_B"]) for row in rows
    ]
    x[:, 3, 22] = [
        float(row["purpose_HBW"]) for row in rows
    ]

    # Time-of-day indicators are derived from the supplied linear clock field.
    x[:, 2, 23] = [
        float(6.0 <= float(row["start_time_linear"]) < 10.0)
        for row in rows
    ]
    x[:, 3, 24] = [
        float(6.0 <= float(row["start_time_linear"]) < 10.0)
        for row in rows
    ]

    return x