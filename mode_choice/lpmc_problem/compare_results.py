"""Compare two explicitly supplied evaluation results; never guess a parent by time."""
import argparse
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--parent-result", type=Path, required=True)
    parser.add_argument("--candidate-result", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise ValueError("Choose a new comparison output path")
    parent = json.loads(args.parent_result.read_text())
    child = json.loads(args.candidate_result.read_text())
    if not parent.get("data_identity") or parent["data_identity"] != child.get("data_identity"):
        raise ValueError("Cannot verify matching data/splits; review both structures under the current task first")
    if parent.get("fit", {}).get("solver_version") != child.get("fit", {}).get("solver_version"):
        raise ValueError("Compare results from the same numerical solver protocol")
    pn = set(parent["feature_names"]); cn = set(child["feature_names"])
    result = {"comparison": "explicitly supplied parent versus candidate; lineage not inferred",
              "parent_code": parent["code_sha256"], "candidate_code": child["code_sha256"],
              "validation_nll_change": child["validation"]["mean_nll"]-parent["validation"]["mean_nll"],
              "validation_accuracy_change": child["validation"]["accuracy"]-parent["validation"]["accuracy"],
              "added_feature_names": sorted(cn-pn), "removed_feature_names": sorted(pn-cn),
              "same_named_features_may_have_changed_formulas": True,
              "parent_fit_status": parent["fit"]["fit_status"],
              "candidate_fit_status": child["fit"]["fit_status"],
              "parent_behavior": parent.get("behavior_diagnostics"),
              "candidate_behavior": child.get("behavior_diagnostics"),
              "data_identity": parent["data_identity"]}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print("Saved offline comparison:", args.output)
    print("NLL change (negative is improvement):", result["validation_nll_change"])
    print("This helper does not inject an automatic parent-comparison prompt or call an LLM.")


if __name__ == "__main__":
    main()
