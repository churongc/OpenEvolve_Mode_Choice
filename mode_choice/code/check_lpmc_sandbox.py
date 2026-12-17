import csv
import json
from pathlib import Path

import numpy as np

from candidate_features import FEATURE_NAMES, build_features
from evolve_harness.sandbox import SandboxLimits, map_records


CODE_DIR = Path(__file__).resolve().parent
ROOT = CODE_DIR.parent

DATA_PATH = ROOT / "data" / "lpmc_for_llm_mode.csv"
SPLIT_PATH = ROOT / "data" / "splits_pilot.json"

WORKER_PATH = CODE_DIR / "lpmc_worker.py"
CANDIDATE_PATH = CODE_DIR / "candidate_features.py"


def validate(names, x, rows):
    if (
        not isinstance(names, list)
        or not 1 <= len(names) <= 32
        or any(
            not isinstance(name, str)
            or not name
            or len(name) > 64
            for name in names
        )
        or len(set(names)) != len(names)
    ):
        raise ValueError("Invalid feature names")

    expected = (rows, 4, len(names))
    if x.shape != expected:
        raise ValueError(
            f"Expected shape {expected}, got {x.shape}"
        )

    if not np.isfinite(x).all():
        raise ValueError("Non-finite features")

    if np.max(np.abs(x)) > 1e6:
        raise ValueError("Feature magnitude exceeds limit")


def main():
    split_info = json.loads(
        SPLIT_PATH.read_text(encoding="utf-8")
    )
    selected_ids = {
        str(value)
        for value in split_info["splits"]["train"][:8]
    }

    excluded = {
        "travel_mode",
        "true_choice",
        "obs_id",
        "source_split",
    }

    records = []
    with DATA_PATH.open(newline="", encoding="utf-8-sig") as file:
        for row in csv.DictReader(file):
            if row["obs_id"] in selected_ids:
                records.append({
                    key: value
                    for key, value in row.items()
                    if key not in excluded
                })

    if len(records) != len(selected_ids):
        raise ValueError("Could not find all selected training rows")

    expected = build_features(records)
    code = CANDIDATE_PATH.read_text(encoding="utf-8")

    try:
        names, isolated = map_records(
            WORKER_PATH,
            code,
            records,
            validate=validate,
            workers=1,
            chunk_rows=32,
            limits=SandboxLimits(
                cpu_seconds=60,
                wall_seconds=120,
                address_bytes=2 * 1024**3,
            ),
            max_source_bytes=16_000,
        )
    except Exception as error:
        print(f"Sandbox failed: {error}")
        worker_output = getattr(error, "worker_output", None)
        if worker_output:
            print("\nWorker output:")
            print(worker_output)
        raise

    if names != list(FEATURE_NAMES):
        raise ValueError("Feature names differ")

    np.testing.assert_allclose(
        isolated, expected, rtol=1e-7, atol=1e-8
    )

    print(f"Records checked: {len(records)}")
    print(f"Feature shape: {isolated.shape}")
    print("Local and isolated features match.")
    print("Sandbox check passed.")


if __name__ == "__main__":
    main()