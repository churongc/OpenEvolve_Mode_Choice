import csv
import json
import random
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = ROOT / "data" / "lpmc_for_llm_mode.csv"
OUTPUT_PATH = ROOT / "data" / "splits_pilot.json"

SEED = 42
VALIDATION_FRACTION = 0.2


def main():
    groups = defaultdict(list)
    test_ids = []

    with DATA_PATH.open(newline="", encoding="utf-8-sig") as file:
        for row in csv.DictReader(file):
            if row["source_split"] == "train":
                groups[row["travel_mode"]].append(row["obs_id"])
            elif row["source_split"] == "test":
                test_ids.append(row["obs_id"])
            else:
                raise ValueError("Unexpected source_split")

    rng = random.Random(SEED)
    train_ids, validation_ids = [], []

    for mode in sorted(groups):
        ids = sorted(groups[mode])
        rng.shuffle(ids)
        n_validation = round(len(ids) * VALIDATION_FRACTION)
        validation_ids.extend(ids[:n_validation])
        train_ids.extend(ids[n_validation:])

    splits = {
        "train": sorted(train_ids),
        "validation": sorted(validation_ids),
        "test": sorted(test_ids),
    }

    all_ids = [obs_id for ids in splits.values() for obs_id in ids]
    assert len(all_ids) == len(set(all_ids)), "Overlapping or duplicate IDs"

    result = {
        "seed": SEED,
        "method": "pilot_row_stratified_by_mode",
        "validation_fraction": VALIDATION_FRACTION,
        "splits": splits,
    }

    OUTPUT_PATH.write_text(
        json.dumps(result, indent=2),
        encoding="utf-8",
    )

    print("Split sizes:")
    print({name: len(ids) for name, ids in splits.items()})
    print(f"Saved: {OUTPUT_PATH}")


if __name__ == "__main__":
    main()