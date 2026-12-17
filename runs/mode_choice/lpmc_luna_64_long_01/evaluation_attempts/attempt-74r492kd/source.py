import math
import numpy as np


FEATURE_NAMES = [
    "constant_cycle",
    "constant_pt",
    "constant_car",
    "walk_time_hours",
    "cycle_time_hours",
    "pt_time_hours",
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
    "fueltype_Average_car",
    "fueltype_Diesel_car",
    "fueltype_Hybrid_car",
    "fueltype_Petrol_car",
    "age_cycle",
    "age_pt",
    "pt_interchanges",
    "pt_access_time_hours",
    "pt_waiting_time_hours",
    "pt_rail_time_hours",
    "pt_bus_time_hours",
    "pt_transfer_walk_hours",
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
            (2, "time_pt_min", 5),
            (3, "time_car_min", 6),
        ):
            out[i, alt, col] = -number(row, key) / 60.0

        # Cost disutility for the modes with reported costs.
        for alt, key, col in (
            (1, "cost_cycle", 7),
            (2, "cost_pt", 8),
            (3, "cost_car", 9),
        ):
            out[i, alt, col] = -number(row, key)

        # Distance terms allow distance effects beyond reported travel time.
        distance = number(row, "distance") / 10.0
        out[i, 0, 10] = -distance
        out[i, 1, 11] = -distance

        # Purpose indicators; NHBO is the omitted reference category.
        purpose_keys = ("purpose_B", "purpose_HBE", "purpose_HBO", "purpose_HBW")
        for j, key in enumerate(purpose_keys):
            value = number(row, key)
            out[i, 1, 12 + j] = value
            out[i, 2, 16 + j] = value
            out[i, 3, 20 + j] = value

        female = number(row, "female")
        out[i, 1, 24] = female
        out[i, 2, 25] = female
        out[i, 3, 26] = female
        out[i, 3, 27] = number(row, "driving_license")
        out[i, 3, 28] = number(row, "car_ownership")
        out[i, 2, 29] = number(row, "start_time_linear")
        out[i, 3, 30] = number(row, "start_time_linear")
        age = number(row, "age") / 100.0
        out[i, 3, 31] = age
        out[i, 1, 36] = age
        out[i, 2, 37] = age
        out[i, 2, 38] = -number(row, "pt_n_interchanges")
        # PT components may capture sensitivity differences beyond total duration.
        for col, key in enumerate(
            (
                "pt_access_time_min",
                "pt_waiting_time_min",
                "pt_rail_time_min",
                "pt_bus_time_min",
                "pt_transfer_walking_time_min",
            ),
            start=39,
        ):
            out[i, 2, col] = -number(row, key) / 60.0
        for col, key in enumerate(
            ("fueltype_Average", "fueltype_Diesel", "fueltype_Hybrid", "fueltype_Petrol"),
            start=32,
        ):
            out[i, 3, col] = number(row, key)

    np.clip(out, -1_000_000.0, 1_000_000.0, out=out)
    return out
