"""Create a scored simple-MNL initialization for --initial-from, without an LLM."""
import argparse
from pathlib import Path
from evolve_harness.records import digest, save_json
from .core import DEFAULT_DATA, DEFAULT_SPLITS, PACKAGE
from .problem import LPMCEvaluator


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--lpmc-data", default=str(DEFAULT_DATA))
    parser.add_argument("--lpmc-splits", default=str(DEFAULT_SPLITS))
    args = parser.parse_args()
    if args.output.exists():
        raise ValueError("Choose a new output directory; existing results are preserved")
    code = (PACKAGE / "baseline.py").read_text(encoding="utf-8")
    settings = {"lpmc_data": args.lpmc_data, "lpmc_splits": args.lpmc_splits,
                "lpmc_feedback": "diagnostic"}
    evaluator = LPMCEvaluator(settings, args.output / "evidence")
    measured, details = evaluator.evaluate(code, [42])
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "initial_policy.py").write_text(code, encoding="utf-8")
    save_json(args.output / "result_1.json", {
        "valid": True, "metrics": measured, "evaluation": details["evaluation"],
        "code_sha256": digest(code),
        "design_rationale": "Simple MNL: three alternative constants, one shared time coefficient and one shared cost coefficient.",
    })
    print("Saved trusted simple-MNL start:", args.output)
    print("No model calls; test was not evaluated.")


if __name__ == "__main__":
    main()
