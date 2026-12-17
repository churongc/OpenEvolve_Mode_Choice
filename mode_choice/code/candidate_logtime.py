import numpy as np

from candidate_features import (
    FEATURE_NAMES as BASE_FEATURE_NAMES,
    build_features as build_base_features,
)


FEATURE_NAMES = [
    *BASE_FEATURE_NAMES,
    "beta_log_time",
]


def build_features(rows):
    # Original five features.
    base = build_base_features(rows)

    # Column 3 contains each alternative's time in hours.
    time_hours = base[:, :, 3]

    if np.any(time_hours < 0):
        raise ValueError("Travel time must be nonnegative")

    log_time = np.log1p(time_hours)

    # Add one feature with a shared coefficient across alternatives.
    return np.concatenate(
        [base, log_time[:, :, None]],
        axis=2,
    )