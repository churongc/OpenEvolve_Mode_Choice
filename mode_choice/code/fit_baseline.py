import csv
import json
from pathlib import Path

import numpy as np
from scipy.optimize import minimize
from scipy.special import logsumexp

from candidate_features import FEATURE_NAMES, build_features


ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = ROOT / "data" / "lpmc_for_llm_mode.csv"
SPLIT_PATH = ROOT / "data" / "splits_pilot.json"
OUTPUT_PATH = ROOT / "results" / "baseline_mnl_pilot.json"


def load_data(
    feature_builder=build_features,
    feature_names=FEATURE_NAMES,
):
    with DATA_PATH.open(newline="", encoding="utf-8-sig") as file:
        rows = list(csv.DictReader(file))

    row_by_id = {row["obs_id"]: row for row in rows}
    if len(row_by_id) != len(rows):
        raise ValueError("Duplicate obs_id values")

    split_info = json.loads(
        SPLIT_PATH.read_text(encoding="utf-8")
    )

    def build_arrays(split_name):
        selected = [
            row_by_id[str(obs_id)]
            for obs_id in split_info["splits"][split_name]
        ]

        # Labels are kept separate from candidate inputs.
        y = np.array(
            [int(row["travel_mode"]) for row in selected],
            dtype=int,
        )

        excluded = {
            "travel_mode", "true_choice", "obs_id", "source_split"
        }
        feature_rows = [
            {
                key: value
                for key, value in row.items()
                if key not in excluded
            }
            for row in selected
        ]

        x = np.asarray(
            feature_builder(feature_rows),
            dtype=float,
        )

        expected = (len(selected), 4, len(feature_names))
        if x.shape != expected:
            raise ValueError(
                f"Expected feature shape {expected}, got {x.shape}"
            )
        if not np.isfinite(x).all():
            raise ValueError("Non-finite feature values")
        if not np.isin(y, np.arange(4)).all():
            raise ValueError("Unexpected choice coding")

        return x, y

    return build_arrays("train"), build_arrays("validation")


def loss_and_gradient(theta, x, y):
    utilities = x @ theta
    log_probabilities = (
        utilities - logsumexp(utilities, axis=1, keepdims=True)
    )
    indices = np.arange(len(y))

    mean_nll = -log_probabilities[indices, y].mean()
    probabilities = np.exp(log_probabilities)

    gradient = (
        np.einsum("ni,nik->k", probabilities, x)
        - x[indices, y].sum(axis=0)
    ) / len(y)

    return mean_nll, gradient


def evaluate(theta, x, y):
    utilities = x @ theta
    log_probabilities = (
        utilities - logsumexp(utilities, axis=1, keepdims=True)
    )

    return {
        "n": len(y),
        "mean_nll": float(
            -log_probabilities[np.arange(len(y)), y].mean()
        ),
        "accuracy": float(
            (utilities.argmax(axis=1) == y).mean()
        ),
    }


def main():
    (x_train, y_train), (x_validation, y_validation) = load_data()
    names = list(FEATURE_NAMES)

    result = minimize(
        loss_and_gradient,
        x0=np.zeros(len(names)),
        args=(x_train, y_train),
        jac=True,
        method="L-BFGS-B",
        options={
            "maxiter": 500,
            "ftol": 1e-12,
            "gtol": 1e-7,
        },
    )

    print(f"Number of parameters: {len(names)}")
    print(f"Converged: {result.success}")
    print(f"Message: {result.message}")
    print(f"Iterations: {result.nit}")

    if not result.success:
        raise RuntimeError("Optimization did not converge")

    parameters = {
        name: float(value)
        for name, value in zip(names, result.x)
    }
    train = evaluate(result.x, x_train, y_train)
    validation = evaluate(
        result.x, x_validation, y_validation
    )

    print("\nParameters:")
    for name, value in parameters.items():
        print(f"  {name}: {value:.6f}")

    for label, metrics in [
        ("Train", train),
        ("Validation", validation),
    ]:
        print(f"\n{label}:")
        print(f"  Rows: {metrics['n']}")
        print(f"  Mean NLL: {metrics['mean_nll']:.6f}")
        print(f"  Accuracy: {metrics['accuracy']:.2%}")

    output = {
        "model": "linear_mnl_shared_time_cost",
        "feature_module": "candidate_features",
        "feature_names": names,
        "n_parameters": len(names),
        "split_file": SPLIT_PATH.name,
        "time_unit": "hour",
        "cost_unit": "unchanged_from_csv",
        "availability": "all_four_alternatives",
        "parameters": parameters,
        "converged": bool(result.success),
        "iterations": int(result.nit),
        "train": train,
        "validation": validation,
    }

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT_PATH.write_text(
        json.dumps(output, indent=2, allow_nan=False),
        encoding="utf-8",
    )
    print(f"\nSaved: {OUTPUT_PATH}")


if __name__ == "__main__":
    main()