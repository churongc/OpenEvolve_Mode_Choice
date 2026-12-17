"""Re-evaluate one existing candidate offline with the current task implementation."""
import argparse
import json
from pathlib import Path
from .core import DEFAULT_DATA, DEFAULT_SPLITS
from .problem import LPMCEvaluator


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--candidate", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--lpmc-data", default=str(DEFAULT_DATA))
    parser.add_argument("--lpmc-splits", default=str(DEFAULT_SPLITS))
    parser.add_argument("--lpmc-feedback", choices=("off", "metrics", "diagnostic"), default="diagnostic")
    args = parser.parse_args()
    if args.output.exists():
        raise ValueError("Choose a new review output directory; existing experiment records are preserved")
    code = args.candidate.read_text(encoding="utf-8")
    evaluator = LPMCEvaluator(vars(args), args.output)
    measured, details = evaluator.evaluate(code, [42])
    path = args.output / details["evaluation"] / "result.json"
    data = json.loads(path.read_text())
    print("Metrics:", json.dumps(measured))
    print("Validation:", json.dumps(data["validation"]))
    print("Fit diagnostics:", json.dumps(data["fit"]))
    print("Feedback:")
    print(details.get("feedback", "disabled"))
    print("Result:", path)
    print("No model calls; test was not evaluated. Old run files were not modified.")


if __name__ == "__main__":
    try:
        main()
    except Exception as error:
        if getattr(error, "worker_output", None):
            print("Private worker diagnostics:")
            print(error.worker_output)
        raise
