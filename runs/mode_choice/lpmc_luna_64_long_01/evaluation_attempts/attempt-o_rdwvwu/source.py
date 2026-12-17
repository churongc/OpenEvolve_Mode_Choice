import math
import numpy as np


FEATURE_NAMES = [
    "constant_cycle",
    "constant_pt",
    "constant_car",
    "walk_time_hours",
    "cycle_time_hours",
    "pt_access_time_hours",
    "pt_rail_time_hours",
    "pt_bus_time_hours",
    "pt_waiting_time_hours",
    "pt_transfer_walking_time_hours",
    "pt_interchanges",
    "car_time_hours",
    "cycle_cost",
    "pt_cost",
    "car_cost",
    "walk_distance_tens",
    "cycle_distance_tens",
    "purpose_B_cycle",
    "purpose_HBE_cycle",
    "purpose_HBO_cycle",
    "purpose_HBW_cycle",
    "purpose_B_pt",
    "purpose_HBE_pt",
    "purpose_HBO_pt",
    "purpose_HBW_pt",
    "purpose_B_car",
    "purpose_HBE_car",
    "purpose_HBO_car",
    "purpose_HBW_car",
    "female_cycle",
    "female_pt",
    "female_car",
    "driving_license_car",
    "car_ownership_car",
    "start_time_pt",
    "start_time_car",
    "age_car",
    "fueltype_Diesel_car",
    "fueltype_Hybrid_car",
    "fueltype_Petrol_car",
    "pt_total_time_hours",
]


def build_features(rows):
    """Build MNL utility features in walk, cycle, PT, car order."""
    n = len(rows)
    k = len(FEATURE_NAMES)
    out = np.zeros((n, 4, k), dtype=float)

    def number(row, key):
        try:
            value = float(row.get(key, 0))
        except (TypeError, ValueError, OverflowError):
            return 0.0
        if not math.isfinite(value):
            return 0.0
        return max(-1_000_000.0, min(1_000_000.0, value))

    for i, row in enumerate(rows):
        # Alternative-specific constants; walk is the reference.
        out[i, 1, 0] = 1.0
        out[i, 2, 1] = 1.0
        out[i, 3, 2] = 1.0

        # Travel-time disutility, expressed in hours.
        for alt, key, col in (
            (0, "time_walk_min", 3),
            (1, "time_cycle_min", 4),
            (3, "time_car_min", 6),
        ):
            out[i, alt, col] = -number(row, key) / 60.0

        # Overall PT time may capture disutility beyond individual components.
        out[i, 2, 40] = -number(row, "time_pt_min") / 60.0

        # PT components can have distinct time disutilities.
        for col, key in enumerate(
            (
                "pt_access_time_min",
                "pt_rail_time_min",
                "pt_bus_time_min",
                "pt_waiting_time_min",
                "pt_transfer_walking_time_min",
            ),
            start=5,
        ):
            out[i, 2, col] = -number(row, key) / 60.0
        out[i, 2, 10] = -number(row, "pt_n_interchanges")

        # Cost disutility for the modes with reported costs.
        for alt, key, col in (
            (1, "cost_cycle", 7),
            (2, "cost_pt", 8),
            (3, "cost_car", 9),
        ):
            out[i, alt, col] = -number(row, key)

        # Distance terms allow distance effects beyond reported travel time.
        distance = number(row, "distance") / 10.0
        out[i, 0, 15] = -distance
        out[i, 1, 16] = -distance

        # Purpose indicators; NHBO is the omitted reference category.
        purpose_keys = ("purpose_B", "purpose_HBE", "purpose_HBO", "purpose_HBW")
        for j, key in enumerate(purpose_keys):
            value = number(row, key)
            out[i, 1, 17 + j] = value
            out[i, 2, 21 + j] = value
            out[i, 3, 25 + j] = value

        female = number(row, "female")
        out[i, 1, 29] = female
        out[i, 2, 30] = female
        out[i, 3, 31] = female
        out[i, 3, 32] = number(row, "driving_license")
        out[i, 3, 33] = number(row, "car_ownership")
        out[i, 2, 34] = number(row, "start_time_linear")
        out[i, 3, 35] = number(row, "start_time_linear")
        out[i, 3, 36] = number(row, "age") / 100.0
        out[i, 3, 37] = number(row, "fueltype_Diesel")
        out[i, 3, 38] = number(row, "fueltype_Hybrid")
        out[i, 3, 39] = number(row, "fueltype_Petrol")

    np.clip(out, -1_000_000.0, 1_000_000.0, out=out)
    return out
