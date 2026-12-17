"""Audit or prepare household splits from an explicitly supplied verified ID mapping."""
import argparse
import csv
import json
import random
from collections import defaultdict
from pathlib import Path
from .core import DEFAULT_DATA, DEFAULT_SPLITS, file_hash


def mapped_data(data_path, mapping_path):
    with Path(data_path).open(newline="", encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    ids = [row["obs_id"] for row in rows]
    if len(ids) != len(set(ids)):
        raise ValueError("CSV observation IDs must be unique")
    mapping = {}
    with Path(mapping_path).open(newline="", encoding="utf-8-sig") as f:
        for row in csv.DictReader(f):
            obs = row["obs_id"].strip()
            group = row["household_id"].strip()
            if not obs or not group or obs in mapping:
                raise ValueError("Mapping must have one nonempty household_id per unique obs_id")
            mapping[obs] = group
    if set(mapping) != set(ids):
        raise ValueError("Mapping must match all CSV obs_id values exactly; verify original/processed ID correspondence")
    return rows, mapping


def audit(mapping, split_info):
    sets = {name: {mapping[str(obs)] for obs in values}
            for name, values in split_info["splits"].items()}
    names = ("train", "validation", "test")
    return {f"{names[i]}__{names[j]}": len(sets[names[i]] & sets[names[j]])
            for i in range(3) for j in range(i+1, 3)}


def prepare(rows, mapping, policy, seed):
    groups = defaultdict(list)
    source_sets = defaultdict(set)
    for row in rows:
        groups[mapping[row["obs_id"]]].append(row["obs_id"])
        source_sets[mapping[row["obs_id"]]].add(row["source_split"])
    rng = random.Random(seed)
    if policy == "preserve-test":
        if any(len(value) > 1 for value in source_sets.values()):
            raise ValueError("A household crosses original source train/test. Preserve-test cannot ensure isolation. "
                             "Do not silently repair IDs; discuss a full repartition before using --policy full.")
        test_groups = sorted(g for g in groups if source_sets[g] == {"test"})
        pool = sorted(g for g in groups if source_sets[g] == {"train"})
        if len(pool)+len(test_groups) != len(groups):
            raise ValueError("Unexpected source_split values")
    else:
        order = sorted(groups)
        if len(order) < 5:
            raise ValueError("Need at least five households for full repartition")
        rng.shuffle(order)
        n_test = max(1, round(.2*len(order)))
        test_groups, pool = order[:n_test], order[n_test:]
    if len(pool) < 2 or not test_groups:
        raise ValueError("Insufficient development/test groups")
    pool = list(pool)
    rng.shuffle(pool)
    n_valid = min(len(pool)-1, max(1, round(.2*len(pool))))
    partitions = {"train": pool[n_valid:], "validation": pool[:n_valid], "test": test_groups}
    result = {"seed": seed, "method": "household_grouped_"+policy,
              "preserve_source_test": policy == "preserve-test",
              "fractions": "20% of groups to validation within development; full policy uses 20% of all groups for test",
              "splits": {name: sorted(obs for g in group_ids for obs in groups[g])
                         for name, group_ids in partitions.items()}}
    if any(audit(mapping, result).values()):
        raise AssertionError("Household leakage in constructed split")
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mapping", type=Path, required=True,
                        help="Verified CSV mapping with columns obs_id,household_id")
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--splits", type=Path, default=DEFAULT_SPLITS)
    parser.add_argument("--output", type=Path, help="Omit to audit only; new path required")
    parser.add_argument("--policy", choices=("preserve-test", "full"), default="preserve-test")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    rows, mapping = mapped_data(args.data, args.mapping)
    current = json.loads(args.splits.read_text(encoding="utf-8"))
    print("Current shared-household counts:", json.dumps(audit(mapping, current)))
    if args.output is None:
        print("Audit only; no splits changed.")
        return
    if args.output.exists():
        raise ValueError("Choose a new output path; old splits are preserved")
    result = prepare(rows, mapping, args.policy, args.seed)
    result["mapping_sha256"] = file_hash(args.mapping)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print("Saved new grouped splits:", args.output)
    print("Sizes:", {name: len(ids) for name, ids in result["splits"].items()})
    print("No model fitting or test performance evaluation was performed.")


if __name__ == "__main__":
    main()
