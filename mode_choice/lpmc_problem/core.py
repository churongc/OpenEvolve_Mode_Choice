"""Trusted data handling, sandbox extraction, and MNL fitting."""
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.special import logsumexp

from evolve_harness.problem import InvalidCandidate
from evolve_harness.sandbox import SandboxLimits, map_records

PACKAGE = Path(__file__).resolve().parent
ROOT = PACKAGE.parent
DEFAULT_DATA = ROOT / "data" / "lpmc_for_llm_mode.csv"
DEFAULT_SPLITS = ROOT / "data" / "splits_pilot.json"
MAX_FEATURES = 64
LIMITS = SandboxLimits(cpu_seconds=120, wall_seconds=180,
                       address_bytes=4 * 1024**3, result_bytes=256 * 1024**2)
EXCLUDED = {"obs_id", "source_split", "true_choice", "travel_mode",
            "household_id", "person_id", "person_n", "trip_id", "trip_n"}
INPUT_FIELDS = (
    "time_walk_min", "time_cycle_min", "time_pt_min", "time_car_min",
    "cost_walk", "cost_cycle", "cost_pt", "cost_car",
    "pt_access_time_min", "pt_rail_time_min", "pt_bus_time_min", "pt_waiting_time_min",
    "pt_transfer_walking_time_min", "pt_n_interchanges", "distance", "day_of_week",
    "start_time_linear", "age", "female", "driving_license", "car_ownership",
    "purpose_B", "purpose_HBE", "purpose_HBO", "purpose_HBW", "purpose_NHBO", "purpose_label",
    "fueltype_Average", "fueltype_Diesel", "fueltype_Hybrid", "fueltype_Petrol", "fueltype_label",
)


def file_hash(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load_partitions(data_path, split_path, include_test=False):
    split_info = json.loads(Path(split_path).read_text(encoding="utf-8"))
    ids = {key: [str(value) for value in split_info["splits"][key]]
           for key in ("train", "validation", "test")}
    combined = [value for part in ids.values() for value in part]
    if len(combined) != len(set(combined)) or any(not part for part in ids.values()):
        raise ValueError("Split IDs overlap, are duplicated, or are empty")
    requested = ("train", "validation", "test") if include_test else ("train", "validation")
    wanted = {value for key in requested for value in ids[key]}
    by_id = {}
    seen = set()
    with Path(data_path).open(newline="", encoding="utf-8-sig") as handle:
        for row in csv.DictReader(handle):
            key = row["obs_id"]
            if key in seen:
                raise ValueError("Duplicate observation ID in CSV")
            seen.add(key)
            if key in wanted:
                by_id[key] = row
    if seen != set(combined):
        raise ValueError("CSV and split IDs do not match exactly")
    result = {}
    for key in requested:
        rows = [by_id[value] for value in ids[key]]
        expected_source = "test" if key == "test" else "train"
        if split_info.get("preserve_source_test", True) and any(row["source_split"] != expected_source for row in rows):
            raise ValueError("Original train/test assignment changed")
        labels = np.array([int(row["travel_mode"]) for row in rows], dtype=int)
        if not np.isin(labels, np.arange(4)).all():
            raise ValueError("Unexpected choice coding")
        records = [{field: row[field] for field in INPUT_FIELDS} for row in rows]
        result[key] = (records, labels)
    return result


def validate(names, x, rows):
    if (not isinstance(names, list) or not 1 <= len(names) <= MAX_FEATURES
            or any(not isinstance(name, str) or not name or len(name) > 64 for name in names)
            or len(set(names)) != len(names)
            or x.shape != (rows, 4, len(names))
            or not np.isfinite(x).all() or np.max(np.abs(x)) > 1e6):
        raise ValueError("Invalid feature schema or values")


def extract(code, records):
    return map_records(PACKAGE / "worker.py", code, records,
                       validate=validate, workers=1, chunk_rows=1024,
                       limits=LIMITS, max_source_bytes=16000)


from .numerics import fit, fit_with_diagnostics, objective


def metrics(theta, x, y):
    utility = (x - x[:, :1, :]) @ theta
    log_p = utility - logsumexp(utility, axis=1, keepdims=True)
    loss = float(-log_p[np.arange(len(y)), y].mean())
    if not np.isfinite(loss):
        raise InvalidCandidate("Non-finite NLL", stage="fit")
    return {"n": len(y), "mean_nll": loss,
            "accuracy": float((utility.argmax(axis=1) == y).mean())}
