"""Offline check; no LLM calls and no final test evaluation."""
import argparse
import json

import numpy as np

from . import baseline, seed_logtime
from .core import (DEFAULT_DATA, DEFAULT_SPLITS, PACKAGE, fit,
                   load_partitions, metrics, validate)
from .problem import LPMCEvaluator


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--trusted-only", action="store_true",
                        help="Only check bundled hand-written features and trusted MNL; skips isolation")
    args = parser.parse_args()
    settings = {"lpmc_data": str(DEFAULT_DATA), "lpmc_splits": str(DEFAULT_SPLITS)}
    output = PACKAGE.parent / "results" / "lpmc_offline_check"
    if args.trusted_only:
        parts = load_partitions(DEFAULT_DATA, DEFAULT_SPLITS)
        losses = []
        for module in (baseline, seed_logtime):
            train_x = module.build_features(parts["train"][0])
            valid_x = module.build_features(parts["validation"][0])
            validate(module.FEATURE_NAMES, train_x, len(parts["train"][1]))
            validate(module.FEATURE_NAMES, valid_x, len(parts["validation"][1]))
            theta, _ = fit(train_x, parts["train"][1])
            result = metrics(theta, valid_x, parts["validation"][1])
            print(module.__name__, json.dumps(result))
            losses.append(result["mean_nll"])
        np.testing.assert_allclose(losses, [0.914881, 0.895084], atol=2e-6, rtol=0)
        print("Trusted numerical checks passed. Isolation was NOT checked.")
        return
    evaluator = LPMCEvaluator(settings, output)
    scores = []
    for name in ("baseline", "seed_logtime"):
        code = (PACKAGE / f"{name}.py").read_text(encoding="utf-8")
        measured, details = evaluator.evaluate(code, [42])
        print(name, json.dumps(measured))
        path = output / details["evaluation"] / "result.json"
        print("Evidence:", path)
        record = json.loads(path.read_text(encoding="utf-8"))
        print("Fit:", json.dumps(record["fit"]))
        if not isinstance(details.get("feedback"), str):
            raise AssertionError("Expected task diagnostic feedback")
        if record["behavior_diagnostics"]["status"] != "complete":
            raise AssertionError("Behavior probe unavailable; inspect diagnostics")
        print("Task feedback and training-only probes: passed")
        scores.append(measured["combined_score"])
    np.testing.assert_allclose(scores[0], 0.5, atol=1e-7, rtol=0)
    if not scores[1] > scores[0]:
        raise AssertionError("Expected the log-time pilot to improve NLL")
    print("Offline evaluator checks passed. No LLM calls; test was not evaluated.")


if __name__ == "__main__":
    try:
        main()
    except Exception as error:
        worker_output = getattr(error, "worker_output", None)
        if worker_output:
            print("Private worker diagnostics:")
            print(worker_output)
        raise
