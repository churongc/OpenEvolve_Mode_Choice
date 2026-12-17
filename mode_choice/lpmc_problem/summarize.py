"""Summarize existing campaign evidence without fitting or model requests."""
import argparse
import csv
import json
from collections import Counter
from pathlib import Path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise ValueError("Choose a new summary CSV path")
    rows = []
    for request_path in sorted((args.run/"evaluation_attempts").glob("*/request.json")):
        request = json.loads(request_path.read_text())
        outcome_path = request_path.with_name("outcome.json")
        outcome = json.loads(outcome_path.read_text()) if outcome_path.exists() else {"status": "unfinished"}
        context = request.get("context", {})
        row = {"attempt": request.get("attempt_id"), "phase": request.get("phase"),
               "proposal_index": context.get("proposal_index"), "status": outcome.get("status"),
               "code_sha256": request.get("code_sha256"), "validation_nll": None,
               "validation_accuracy": None, "declared_features": None, "effective_rank": None,
               "fit_status": None, "prediction_fingerprint": None}
        evidence = outcome.get("result", {}).get("details", {}).get("evaluation")
        if evidence:
            path = args.run/"evidence"/evidence/"result.json"
            if path.is_file():
                result = json.loads(path.read_text())
                row.update(validation_nll=result.get("validation", {}).get("mean_nll"),
                           validation_accuracy=result.get("validation", {}).get("accuracy"),
                           declared_features=len(result.get("feature_names", [])),
                           effective_rank=result.get("fit", {}).get("effective_rank"),
                           fit_status=result.get("fit", {}).get("fit_status"),
                           prediction_fingerprint=result.get("training_prediction_fingerprint"))
        rows.append(row)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    fields = list(rows[0]) if rows else ["attempt", "status"]
    with args.output.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    proposals = [r for r in rows if r["phase"] == "proposal"]
    print("Proposal evaluation attempt statuses:", dict(Counter(r["status"] for r in proposals)))
    print("Retries, initialization and final selection must be distinguished when counting candidates.")
    hashes = [r["prediction_fingerprint"] for r in rows if r["prediction_fingerprint"]]
    print("Distinct available rounded training-prediction fingerprints:", len(set(hashes)))
    print("Fingerprint equality applies only to these training rows, not global functional equivalence.")
    print("Saved:", args.output)


if __name__ == "__main__":
    main()
