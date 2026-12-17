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
    "pt_access_hours",
    "pt_rail_hours",
    "pt_bus_hours",
    "pt_wait_hours",
    "pt_transfer_walk_hours",
    "pt_interchanges",
    "license_cycle",
    "license_pt",
    "ownership_cycle",
    "ownership_pt",
    "morning_pt",
    "morning_car",
    "evening_pt",
    "evening_car",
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
        out[i, 3, 31] = number(row, "age") / 100.0

        # PT journey components share a common disutility coefficient.
        for col, key in enumerate((
            "pt_access_time_min",
            "pt_rail_time_min",
            "pt_bus_time_min",
            "pt_waiting_time_min",
            "pt_transfer_walking_time_min",
        ), start=32):
            out[i, 2, col] = -number(row, key) / 60.0
        out[i, 2, 37] = -number(row, "pt_n_interchanges")
        license_value = number(row, "driving_license")
        ownership_value = number(row, "car_ownership")
        out[i, 1, 38] = license_value
        out[i, 2, 39] = license_value
        out[i, 1, 40] = ownership_value
        out[i, 2, 41] = ownership_value

        # Piecewise clock periods allow distinct peak-period preferences.
        clock = number(row, "start_time_linear") % 24.0
        morning = max(0.0, 1.0 - abs(clock - 8.0) / 2.0)
        evening = max(0.0, 1.0 - abs(clock - 17.0) / 2.0)
        out[i, 2, 42] = morning
        out[i, 3, 43] = morning
        out[i, 2, 44] = evening
        out[i, 3, 45] = evening

    np.clip(out, -1_000_000.0, 1_000_000.0, out=out)
    return out
