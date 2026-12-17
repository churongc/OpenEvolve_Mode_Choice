import argparse
import importlib
import json

import numpy as np
from scipy.optimize import minimize

from fit_baseline import (
    ROOT,
    SPLIT_PATH,
    evaluate,
    load_data,
    loss_and_gradient,
)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "candidate",
        choices=["candidate_features", "candidate_logtime"],
    )
    args = parser.parse_args()

    candidate = importlib.import_module(args.candidate)
    names = list(candidate.FEATURE_NAMES)

    if len(names) != len(set(names)):
        raise ValueError("Feature names must be unique")

    (x_train, y_train), (x_validation, y_validation) = load_data(
        feature_builder=candidate.build_features,
        feature_names=names,
    )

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

    print(f"Candidate: {args.candidate}")
    print(f"Parameters: {len(names)}")
    print(f"Converged: {result.success}")
    print(f"Message: {result.message}")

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

    print("\nEstimated coefficients:")
    for name, value in parameters.items():
        print(f"  {name}: {value:.6f}")

    for label, metrics in [
        ("Train", train),
        ("Validation", validation),
    ]:
        print(f"\n{label}:")
        print(f"  Mean NLL: {metrics['mean_nll']:.6f}")
        print(f"  Accuracy: {metrics['accuracy']:.2%}")

    output = {
        "candidate": args.candidate,
        "split_file": SPLIT_PATH.name,
        "feature_names": names,
        "n_parameters": len(names),
        "parameters": parameters,
        "converged": bool(result.success),
        "iterations": int(result.nit),
        "train": train,
        "validation": validation,
    }

    path = ROOT / "results" / f"{args.candidate}_pilot.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(output, indent=2, allow_nan=False),
        encoding="utf-8",
    )

    print(f"\nSaved: {path}")


if __name__ == "__main__":
    main()