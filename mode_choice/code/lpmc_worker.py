import importlib.util
import json

import numpy as np


def main():
    with open("/input.json", encoding="utf-8") as file:
        records = json.load(file)

    spec = importlib.util.spec_from_file_location(
        "candidate", "/candidate.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    names = list(module.FEATURE_NAMES)

    if (
        not 1 <= len(names) <= 32
        or any(
            not isinstance(name, str)
            or not name
            or len(name) > 64
            for name in names
        )
        or len(set(names)) != len(names)
    ):
        raise ValueError("Invalid feature names")

    x = np.asarray(module.build_features(records), dtype=float)

    expected = (len(records), 4, len(names))
    if x.shape != expected:
        raise ValueError(
            f"Expected feature shape {expected}, got {x.shape}"
        )

    if not np.isfinite(x).all():
        raise ValueError("Non-finite feature values")

    with open("/output/result.json", "w", encoding="utf-8") as file:
        json.dump(
            {"names": names, "X": x.tolist()},
            file,
            allow_nan=False,
        )


if __name__ == "__main__":
    main()