"""LPMC experiment launcher: preview by default; --run consumes model quota."""

import argparse
import csv
from datetime import datetime
import hashlib
import io
import json
import os
from pathlib import Path
import re
import shlex
import subprocess
import sys
import tempfile
import uuid


ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT / "runs" / "mode_choice"

FIELDS = [
    "directory",
    "started_at",
    "stage",
    "launcher_exit_code",
    "model",
    "feedback",
    "initial_from",
    "planned_proposals",
    "completed_proposals",
    "selected_score",
    "best_saved_validation_nll",
    "best_saved_validation_accuracy",
    "best_saved_feature_count",
    "best_saved_evidence",
    "note",
    "split_file",
    "data_sha256",
    "split_sha256",
    "initial_sha256",
    "config_sha256",
    "task_sha256",
    "search_seed_rule",
]


def read_json(path):
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
        return value if isinstance(value, dict) else {}
    except (OSError, ValueError):
        return {}


def atomic_text(path, content):
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(
        dir=path.parent,
        prefix=".launcher-",
    )
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="") as stream:
            stream.write(content)
        os.replace(temporary, path)
    finally:
        Path(temporary).unlink(missing_ok=True)


def resolve_path(value):
    path = Path(value).expanduser()
    if not path.is_absolute():
        path = ROOT / path
    return path.resolve()


def file_hash(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def collect(directory):
    launch = (
        read_json(directory / "launcher.json")
        or read_json(
            RUNS / ".launcher-metadata" / f"{directory.name}.json"
        )
    )
    manifest = read_json(directory / "manifest.json")
    status = read_json(directory / "status.json")
    selection = read_json(directory / "selection.json")
    settings = manifest.get("problem_settings", {})

    best = None
    best_path = ""

    for path in sorted((directory / "evidence").glob("*/result.json")):
        result = read_json(path)
        loss = result.get("validation", {}).get("mean_nll")
        if isinstance(loss, (int, float)):
            if best is None or loss < best["validation"]["mean_nll"]:
                best = result
                best_path = str(path.relative_to(ROOT))

    model = launch.get("model") or ",".join(
        manifest.get("llm_models", [])
    )

    if launch.get("exit_code") not in (None, 0):
        fallback_stage = "startup_failed"
    elif launch.get("state") == "launcher_exited":
        fallback_stage = "exited_without_status"
    elif launch:
        fallback_stage = "launch_recorded_status_unavailable"
    else:
        fallback_stage = "unknown"

    row = {
        "directory": directory.name,
        "started_at": launch.get("started_at", ""),
        "stage": status.get("stage", fallback_stage),
        "launcher_exit_code": launch.get("exit_code", ""),
        "model": model,
        "feedback": launch.get(
            "feedback",
            settings.get("lpmc_feedback", "legacy/unknown"),
        ),
        "initial_from": launch.get("initial_from", ""),
        "planned_proposals": launch.get(
            "iterations",
            manifest.get("evaluation_schedule", {}).get("iterations", ""),
        ),
        "completed_proposals": status.get("completed_proposals", ""),
        "selected_score": selection.get("combined_score", ""),
        "best_saved_validation_nll": (
            best["validation"]["mean_nll"] if best else ""
        ),
        "best_saved_validation_accuracy": (
            best["validation"].get("accuracy", "") if best else ""
        ),
        "best_saved_feature_count": (
            len(best.get("feature_names", [])) if best else ""
        ),
        "best_saved_evidence": best_path,
        "note": (
            "Saved validation evidence only; best saved result "
            "is not necessarily the published selection."
        ),
        "split_file": launch.get(
            "split_file",
            settings.get("lpmc_splits", ""),
        ),
        "search_seed_rule": launch.get("search_seed_rule", ""),
    }

    hashes = launch.get("hashes", {})
    for key in ("data", "split", "initial", "config", "task"):
        row[f"{key}_sha256"] = hashes.get(key, "")

    return row


def refresh_index():
    import fcntl

    RUNS.mkdir(parents=True, exist_ok=True)

    with (RUNS / ".launcher-index.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)

        names = {
            path.name
            for path in RUNS.iterdir()
            if path.is_dir()
            and not path.name.startswith(".")
            and any(
                (path / name).is_file()
                for name in ("manifest.json", "status.json", "launcher.json")
            )
        }

        names.update(
            path.stem
            for path in (RUNS / ".launcher-metadata").glob("*.json")
        )

        rows = [collect(RUNS / name) for name in sorted(names)]

        output = io.StringIO(newline="")
        writer = csv.DictWriter(output, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)
        atomic_text(RUNS / "experiments.csv", output.getvalue())

    print(
        "\nDirectory | stage | completed/planned "
        "| best saved validation accuracy",
        flush=True,
    )

    for row in rows:
        accuracy = row["best_saved_validation_accuracy"]
        shown = (
            f"{accuracy:.2%}"
            if isinstance(accuracy, (int, float))
            else "unknown"
        )
        print(
            f"{row['directory']} | {row['stage']} | "
            f"{row['completed_proposals']}/{row['planned_proposals']} "
            f"| {shown}",
            flush=True,
        )

    print("Index:", RUNS / "experiments.csv", flush=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--iterations", type=int, default=3)
    parser.add_argument(
        "--feedback",
        choices=("off", "metrics", "diagnostic"),
        default="diagnostic",
    )
    parser.add_argument(
        "--initial-from",
        default="mode_choice/results/simple_start_grouped_v4_01",
    )
    parser.add_argument(
        "--llm-config",
        default="mode_choice/luna_subscription_long.yaml",
    )
    parser.add_argument(
        "--lpmc-data",
        default="mode_choice/data/lpmc_for_llm_mode.csv",
    )
    parser.add_argument(
        "--lpmc-splits",
        default="mode_choice/data/splits_grouped_v4.json",
    )
    parser.add_argument(
        "--run",
        action="store_true",
        help="Send real model requests; consumes quota.",
    )
    parser.add_argument(
        "--list",
        action="store_true",
        help="Refresh the local index without model requests.",
    )
    args = parser.parse_args(argv)

    if args.list:
        if args.run:
            parser.error("--list and --run cannot be combined")
        refresh_index()
        return 0

    if args.iterations < 1:
        parser.error("--iterations must be positive")

    if not (ROOT / "evolve_harness").is_dir():
        parser.error(
            "Install this file at the repository's "
            "mode_choice/run_experiment.py"
        )

    config = resolve_path(args.llm_config)
    initial = resolve_path(args.initial_from)
    data_path = resolve_path(args.lpmc_data)
    split_path = resolve_path(args.lpmc_splits)

    required = [
        config,
        data_path,
        split_path,
        initial / "initial_policy.py",
        initial / "result_1.json",
    ]
    for path in required:
        if not path.is_file():
            parser.error(f"Required file not found: {path}")

    split = read_json(split_path)
    if not str(split.get("method", "")).startswith("household_grouped_"):
        parser.error(
            "This comparison launcher requires "
            "the household-grouped split."
        )

    import yaml

    config_data = yaml.safe_load(config.read_text(encoding="utf-8"))
    llm = config_data.get("llm", {})
    names = [
        item.get("name", item.get("model", "unknown"))
        if isinstance(item, dict)
        else str(item)
        for item in llm.get("models", [])
    ]
    model = ",".join(names) or "unknown"
    model_label = (
        "luna"
        if names == ["gpt-6-luna"]
        else re.sub(r"[^a-zA-Z0-9_-]", "-", model)[:36]
    )

    task_files = sorted((ROOT / "mode_choice/lpmc_problem").glob("*.py"))
    if not task_files:
        parser.error("LPMC task Python files not found")

    task_hash = hashlib.sha256(
        json.dumps(
            {path.name: file_hash(path) for path in task_files},
            sort_keys=True,
        ).encode()
    ).hexdigest()

    hashes = {
        "data": file_hash(data_path),
        "split": file_hash(split_path),
        "initial": file_hash(initial / "initial_policy.py"),
        "config": file_hash(config),
        "task": task_hash,
    }

    timestamp = datetime.now().astimezone()
    feedback_label = {
        "diagnostic": "diag",
        "metrics": "metrics",
        "off": "off",
    }[args.feedback]

    directory = RUNS / (
        f"{timestamp:%Y%m%d_%H%M%S}_{model_label}_grouped_"
        f"{feedback_label}_n{args.iterations:03d}_"
        f"{uuid.uuid4().hex[:6]}"
    )

    command = [
        sys.executable,
        "-m",
        "evolve_harness",
        "--problem",
        "mode_choice.lpmc_problem.problem:PROBLEM",
        "--output",
        str(directory),
        "--llm-config",
        str(config),
        "--initial-from",
        str(initial),
        "--lpmc-feedback",
        args.feedback,
        "--iterations",
        str(args.iterations),
        "--lpmc-data",
        str(data_path),
        "--lpmc-splits",
        str(split_path),
    ]

    print("Output:", directory, flush=True)
    print("Initialization:", initial, flush=True)
    print("Split:", split_path, flush=True)
    print("Model:", model, flush=True)
    print("Feedback:", args.feedback, flush=True)
    print("Fixed-input SHA256:", json.dumps(hashes), flush=True)
    print(
        "Seeds: native harness rule 42 + proposal index; "
        "no custom seed override.",
        flush=True,
    )
    print(
        "Command:",
        shlex.join(command + (["--run"] if args.run else [])),
        flush=True,
    )

    if not args.run:
        print(
            "PREVIEW ONLY: no model requests. A later --run "
            "creates its own newly dated directory.",
            flush=True,
        )
        return subprocess.call(command, cwd=ROOT)

    print(
        "REAL RUN: consumes model quota. Billing follows the "
        "selected configuration; retries may add requests.",
        flush=True,
    )

    # The harness must create the output directory itself.
    if directory.exists():
        parser.error("Output already exists; nothing was launched")

    metadata = {
        "started_at": timestamp.isoformat(),
        "model": model,
        "feedback": args.feedback,
        "iterations": args.iterations,
        "initial_from": str(initial),
        "config": str(config),
        "split_file": str(split_path),
        "data_file": str(data_path),
        "hashes": hashes,
        "search_seed_rule": (
            "native harness: 42 + proposal index (initial 42)"
        ),
        "command": command + ["--run"],
        "state": "launched",
    }

    metadata_path = (
        RUNS / ".launcher-metadata" / f"{directory.name}.json"
    )
    atomic_text(metadata_path, json.dumps(metadata, indent=2))

    exit_code = 1
    try:
        exit_code = subprocess.call(command + ["--run"], cwd=ROOT)
        return exit_code
    except KeyboardInterrupt:
        exit_code = 130
        print(
            "\nInterrupted. Existing evidence/checkpoints remain; "
            "a completed final selection is not guaranteed.",
            flush=True,
        )
        return exit_code
    finally:
        metadata.update(
            ended_at=datetime.now().astimezone().isoformat(),
            exit_code=exit_code,
            state="launcher_exited",
        )
        atomic_text(metadata_path, json.dumps(metadata, indent=2))

        if directory.is_dir():
            atomic_text(
                directory / "launcher.json",
                json.dumps(metadata, indent=2),
            )

        try:
            refresh_index()
        except Exception as error:
            print(
                f"Index refresh failed ({type(error).__name__}); "
                "run --list later. Campaign files were retained.",
                flush=True,
            )


if __name__ == "__main__":
    sys.exit(main())