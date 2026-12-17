"""Fixed-split pilot: search utility features, fit a trusted MNL."""
import json
import hashlib
import uuid
from pathlib import Path

import numpy as np
from scipy.special import softmax

from evolve_harness.problem import InvalidCandidate, Problem
from evolve_harness.records import digest, save_json
from . import baseline
from .core import (DEFAULT_DATA, DEFAULT_SPLITS, PACKAGE, extract,
                   file_hash, fit, fit_with_diagnostics, load_partitions, metrics, validate)
from .feedback import probe_behavior, make_feedback


class LPMCEvaluator:
    def __init__(self, settings, evidence):
        self.evidence = Path(evidence)
        self.feedback_mode = settings.get("lpmc_feedback", "diagnostic")
        self.data_identity = {"data_sha256": file_hash(settings["lpmc_data"]),
                              "splits_sha256": file_hash(settings["lpmc_splits"])}
        self.parts = load_partitions(settings["lpmc_data"], settings["lpmc_splits"])
        train_rows, train_y = self.parts["train"]
        valid_rows, valid_y = self.parts["validation"]
        x_train = baseline.build_features(train_rows)
        x_valid = baseline.build_features(valid_rows)
        theta, _ = fit(x_train, train_y)
        self.reference = metrics(theta, x_valid, valid_y)

    def evaluate(self, code, seeds):
        seeds = list(seeds)
        if not seeds or len(seeds) != len(set(seeds)):
            raise ValueError("Need distinct nonempty seeds")
        key = digest(code)[:16] + "-" + uuid.uuid4().hex
        train_rows, train_y = self.parts["train"]
        valid_rows, valid_y = self.parts["validation"]
        try:
            names, x_train = extract(code, train_rows)
            valid_names, x_valid = extract(code, valid_rows)
            if names != valid_names:
                raise InvalidCandidate("Feature schema differs across partitions")
            theta, fit_info = fit_with_diagnostics(x_train, train_y)
            train = metrics(theta, x_train, train_y)
            validation = metrics(theta, x_valid, valid_y)
        except InvalidCandidate as error:
            save_json(self.evidence / key / "failure.json", {
                "code_sha256": digest(code), "seeds": seeds,
                "stage": error.stage, "reason": str(error), "details": error.details,
            })
            raise
        score = 1.0 / (1.0 + validation["mean_nll"] / self.reference["mean_nll"])
        behavior = {"status": "disabled"}
        feedback = None
        if self.feedback_mode == "diagnostic":
            behavior = probe_behavior(code, train_rows, x_train, theta, names, extract)
        if self.feedback_mode in ("metrics", "diagnostic"):
            feedback = make_feedback(train, validation, self.reference, fit_info, behavior,
                                     mode=self.feedback_mode)
        train_probabilities = softmax((x_train-x_train[:, :1]) @ theta, axis=1)
        fingerprint = hashlib.sha256(np.round(train_probabilities, 8).astype("<f8").tobytes()).hexdigest()
        save_json(self.evidence / key / "result.json", {
            "code_sha256": digest(code), "seeds": seeds,
            "seed_semantics": "fixed_split_no_independent_repetitions",
            "feature_names": names, "parameters": theta.tolist(),
            "iterations": fit_info["iterations"], "fit": fit_info,
            "behavior_diagnostics": behavior, "feedback": feedback,
            "feedback_mode": self.feedback_mode,
            "data_identity": self.data_identity,
            "training_prediction_fingerprint": fingerprint,
            "fingerprint_rule": "SHA256 of training probabilities rounded to 8 decimals; equality on these rows only",
            "train": train, "validation": validation,
            "reference_validation": self.reference, "combined_score": score,
        })
        details = {"evaluation": key}
        if feedback is not None:
            details["feedback"] = feedback
        return {"combined_score": score, "feature_count": float(len(names))}, details


class LPMCProblem(Problem):
    name = "lpmc"
    entrypoint = "build_features(rows)"
    candidate_noun = "MNL utility feature program"
    max_source_bytes = 16000
    archive_dimensions = {"feature_count": 8}
    reference_score = 0.5
    reference_label = "linear_shared_time_cost"
    evaluation_timeout = 2100

    def add_arguments(self, parser):
        parser.add_argument("--lpmc-data", default=str(DEFAULT_DATA))
        parser.add_argument("--lpmc-splits", default=str(DEFAULT_SPLITS))
        parser.add_argument("--lpmc-feedback", choices=("off", "metrics", "diagnostic"), default="diagnostic")

    def check_settings(self, settings):
        if settings.get("lpmc_feedback", "diagnostic") not in ("off", "metrics", "diagnostic"):
            raise ValueError("Unknown LPMC feedback mode")
        for name in ("lpmc_data", "lpmc_splits"):
            if not Path(settings[name]).is_file():
                raise ValueError(f"Missing input file: {settings[name]}")

    def describe(self, settings, seeds):
        split = json.loads(Path(settings["lpmc_splits"]).read_text())
        return {
            "sizes": {name: len(ids) for name, ids in split["splits"].items()},
            "score": "1 / (1 + validation_mean_NLL / baseline_validation_mean_NLL)",
            "model": "unregularized MNL; all four alternatives available",
            "max_features": 64,
            "feedback_mode": settings.get("lpmc_feedback", "diagnostic"),
            "split_method": split.get("method"),
            "seed_semantics": "fixed split; final-selection seeds reuse validation, not new held-out data",
            "limitations": ("household split supplied; mapping provenance must be verified; no monotonicity constraint"
                            if str(split.get("method", "")).startswith("household_grouped_") else
                            "pilot row split; household separation not verified; no monotonicity constraint"),
        }

    def execution_protocol(self, settings):
        split = json.loads(Path(settings["lpmc_splits"]).read_text())
        return {"max_features": 64, "max_magnitude": 1e6,
                "split": "fixed_partition", "split_method": split.get("method"),
                "preserve_source_test": split.get("preserve_source_test", True),
                "mapping_sha256": split.get("mapping_sha256"), "availability": "all_four",
                "fit": "unregularized_mnl_train_only_qr_newton_lbfgs_v4",
                "gradient_tolerance": 1e-6, "rank_relative_tolerance": 1e-10,
                "fit_seconds": 300,
                "stability": "8_step_continuation_curvature_and_prediction_checks_advisory",
                "feedback_mode": settings.get("lpmc_feedback", "diagnostic"),
                "behavior_probe": "training_only_p05_p95_tail_and_extrapolation_v4"}

    def provenance(self, settings):
        import scipy
        return {"data_sha256": file_hash(settings["lpmc_data"]),
                "splits_sha256": file_hash(settings["lpmc_splits"]),
                "numpy_version": np.__version__, "scipy_version": scipy.__version__}

    def system_message(self, currency):
        return f"""Design interpretable MNL utility features for London travel-mode choice.
The mode order is walk, cycle, pt, car. The candidate is one self-contained Python module
with a module-level FEATURE_NAMES list of 1..64 unique nonempty strings (<=64 characters),
and def build_features(rows) returning a finite numpy array of shape (len(rows), 4, K).
Each feature column has ONE fitted coefficient shared wherever that column is nonzero.
Use zero entries to create alternative-specific terms. Include three alternative constants
with walk as reference; avoid redundant columns and terms equal across all alternatives.
Trusted code fits coefficients by maximum likelihood on train and scores validation NLL.
You cannot change fitting, labels, partitions, or scoring. Lower NLL gives higher score.

rows is a list of dictionaries with STRING values. Numeric fields:
time_walk_min,time_cycle_min,time_pt_min,time_car_min,cost_walk,cost_cycle,cost_pt,cost_car,
pt_access_time_min,pt_rail_time_min,pt_bus_time_min,pt_waiting_time_min,
pt_transfer_walking_time_min,pt_n_interchanges,distance,day_of_week,start_time_linear,
age,female,driving_license,car_ownership,purpose_B,purpose_HBE,purpose_HBO,purpose_HBW,
purpose_NHBO,fueltype_Average,fueltype_Diesel,fueltype_Hybrid,fueltype_Petrol.
Categorical strings: purpose_label,fueltype_label. Convert numeric strings explicitly.
Time fields are minutes; divide by 60 for hours if desired. Distance is metres; costs are GBP.
The input's cost_walk and cost_cycle are zero-filled placeholders: the original dataset does
not provide those monetary cost fields. Do not create separate coefficients for those zero columns.
car_ownership is an ordinal household category (0,1,2), not a literal number of vehicles.
The trusted fitter removes alternative-invariant and numerically dependent columns using
training data only; declared feature count still counts every submitted column.
Evaluation feedback may summarize NLL, fit diagnostics and training-only local sensitivity.
A small gradient is not a proof of stable/identified parameters; heed any stability warnings.
Diagnostic samples intentionally cover ranges; their counts are not population prevalence.
Typical-range, tail-range and outside-range findings are reported separately.
Read this feedback alongside the parent and alternatives. Diminishing marginal time disutility
is allowed. Consider data-supported ranges before interpreting a time curve. Local probability
increases are advisory findings, not hard exclusions or score penalties. Retain, simplify or
revise the structure with a short design rationale; feedback is not proof of a causal mechanism.
Labels, IDs and split fields are never passed. The final test is inaccessible.
Use only numpy and the Python standard library; no local project imports, I/O, network,
randomness, stored answers, or batch-dependent calculations such as batch normalization.
The same row must yield identical features regardless of order or surrounding rows.
When editing, update FEATURE_NAMES and all column assignments together. Set K=len(FEATURE_NAMES),
allocate exactly (len(rows),4,K), and never assign a column index >=K. There is a HARD cap
of 64 features, including constants. If an edit would exceed 64, remove or replace existing
terms first. Prefer named column lookup to manually renumbering many numeric indices.
Check that the entire resulting module is internally consistent after applying your patch.
Feature magnitudes must be <=1e6; source must be <=16000 UTF-8 bytes.
This pilot has fixed train/validation partitions; seeds do not produce new samples.
{currency}"""

    def make_evaluator(self, settings, evidence, *, attempts=None):
        return LPMCEvaluator(settings, evidence)

    def assess(self, output, manifest, code):
        settings = manifest["problem_settings"]
        parts = load_partitions(settings["lpmc_data"], settings["lpmc_splits"], include_test=True)
        train_rows = parts["train"][0] + parts["validation"][0]
        train_y = np.concatenate([parts["train"][1], parts["validation"][1]])
        test_rows, test_y = parts["test"]
        base_train = baseline.build_features(train_rows)
        base_test = baseline.build_features(test_rows)
        theta, base_fit = fit_with_diagnostics(base_train, train_y)
        reference = metrics(theta, base_test, test_y)
        if code is None:
            names = list(baseline.FEATURE_NAMES)
            test = reference
            selected_fit = base_fit
        else:
            names, x_train = extract(code, train_rows)
            test_names, x_test = extract(code, test_rows)
            if names != test_names:
                raise InvalidCandidate("Test feature schema differs")
            theta, selected_fit = fit_with_diagnostics(x_train, train_y)
            test = metrics(theta, x_test, test_y)
        return {"refit": "train_plus_validation", "feature_names": names,
                "parameters": theta.tolist(), "fit": selected_fit, "reference_fit": base_fit, "test": test, "reference_test": reference,
                "combined_score": 1 / (1 + test["mean_nll"] / reference["mean_nll"])}


PROBLEM = LPMCProblem()
