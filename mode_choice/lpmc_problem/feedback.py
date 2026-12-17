"""Advisory, domain-labelled sensitivity checks using training predictors only."""
import numpy as np
from scipy.special import softmax
from evolve_harness.problem import InvalidCandidate

MODES = ("walk", "cycle", "pt", "car")
PT_COMPONENTS = ("pt_access_time_min", "pt_rail_time_min", "pt_bus_time_min",
                 "pt_waiting_time_min", "pt_transfer_walking_time_min")
SPECS = [(f"time_{m}", i, f"time_{m}_min", 1.) for i, m in enumerate(MODES)] + [
    ("cost_pt", 2, "cost_pt", .1), ("cost_car", 3, "cost_car", .1),
    ("pt_access", 2, "pt_access_time_min", 1.),
    ("pt_waiting", 2, "pt_waiting_time_min", 1.)]


def _select(indices, count):
    if len(indices) <= count:
        return indices.tolist()
    return indices[np.linspace(0, len(indices)-1, count, dtype=int)].tolist()


def _change(row, field, delta):
    updated = dict(row)
    updated[field] = str(float(row[field]) + delta)
    if field == "time_pt_min":
        # Change the largest existing component, not an arbitrary bus leg.
        component = max(PT_COMPONENTS, key=lambda k: float(row[k]))
        if float(row[component]) + delta < 0:
            return None, None
        updated[component] = str(float(row[component]) + delta)
        note = "PT total and largest existing duration component changed together"
    elif field in PT_COMPONENTS:
        updated["time_pt_min"] = str(float(row["time_pt_min"]) + delta)
        note = "PT component and total time changed together"
    else:
        note = "Other input fields held fixed; conditional model sensitivity only"
    return updated, note


def build_probes(records):
    values = {field: np.array([float(r[field]) for r in records]) for _, _, field, _ in SPECS}
    for field in PT_COMPONENTS + ("time_pt_min",):
        values[field] = np.array([float(r[field]) for r in records])
    ranges = {}
    cases, changed = [], []
    for label, alt, field, increment in SPECS:
        vector = values[field]
        lo, q05, q95, hi = np.quantile(vector, [0, .05, .95, 1])
        ranges[label] = {"unit": "GBP" if label.startswith("cost") else "minutes",
                         "min": float(lo), "p05": float(q05), "p95": float(q95), "max": float(hi)}
        order = np.argsort(vector, kind="stable")
        typical = order[(vector[order] >= q05) & (vector[order] <= q95)]
        tail = order[(vector[order] < q05) | (vector[order] > q95)]
        tail_selected = set(_select(tail, 8))
        for index in (int(order[0]), int(order[-1])):
            if vector[index] < q05 or vector[index] > q95:
                tail_selected.add(index)
        for region, selection in (("typical", _select(typical, 16)),
                                  ("tail", sorted(tail_selected))):
            for index in selection:
                row = records[index]
                base = float(row[field])
                # Forward difference inside support; backward at the upper edge.
                candidates = (increment, -increment)
                chosen = None
                for delta in candidates:
                    new_value = base + delta
                    if new_value < max(0., lo)-1e-12 or new_value > hi+1e-12:
                        continue
                    new_row, note = _change(row, field, delta)
                    if new_row is None:
                        continue
                    if field in PT_COMPONENTS or field == "time_pt_min":
                        changed_fields = [f for f in PT_COMPONENTS + ("time_pt_min",)
                                          if new_row[f] != row[f]]
                        if any(not values[f].min()-1e-12 <= float(new_row[f]) <= values[f].max()+1e-12
                               for f in changed_fields):
                            continue
                    chosen = (new_row, note, delta)
                    break
                if chosen is None:
                    continue
                new_row, note, delta = chosen
                cases.append({"intervention": label, "alternative": alt, "row_index": index,
                              "domain": "in_range", "region": region, "increment": delta,
                              "base_value": base, "new_value": base+delta, "note": note})
                changed.append(new_row)
        # Extrapolation probes are explicitly separate, never pooled with in-range probes.
        for index, delta in ((int(order[-1]), increment), (int(order[0]), -increment)):
            base = float(records[index][field])
            if base+delta < 0:
                continue
            new_row, note = _change(records[index], field, delta)
            if new_row is None:
                continue
            cases.append({"intervention": label, "alternative": alt, "row_index": index,
                          "domain": "extrapolation", "region": "outside_training_range",
                          "increment": delta, "base_value": base, "new_value": base+delta, "note": note})
            changed.append(new_row)
    return cases, changed, ranges


def probe_behavior(code, records, x_train, theta, names, extractor):
    cases, changed, ranges = build_probes(records)
    if not changed:
        return {"status": "unavailable", "reason": "no_probe_rows", "ranges": ranges}
    try:
        new_names, x_changed = extractor(code, changed)
        if new_names != names:
            return {"status": "unavailable", "reason": "probe_schema_changed", "ranges": ranges}
    except InvalidCandidate:
        return {"status": "unavailable", "reason": "probe_execution_failed", "ranges": ranges}
    ids = [case["row_index"] for case in cases]
    base_x = x_train[ids]
    base_p = softmax((base_x-base_x[:, :1]) @ theta, axis=1)
    new_p = softmax((x_changed-x_changed[:, :1]) @ theta, axis=1)
    groups = {}
    for index, case in enumerate(cases):
        key = (case["intervention"], case["domain"], case["region"])
        result = groups.setdefault(key, {"intervention": key[0], "domain": key[1], "region": key[2],
                                        "tested_rows": 0, "own_probability_increases": 0,
                                        "max_probability_increase": 0., "increase_intervals": [],
                                        "note": case["note"]})
        # Orient both forward/backward differences toward increasing the attribute.
        effect = float((new_p[index, case["alternative"]]-base_p[index, case["alternative"]])
                       * np.sign(case["increment"]))
        result["tested_rows"] += 1
        if effect > 1e-10:
            result["own_probability_increases"] += 1
            result["increase_intervals"].append(sorted([case["base_value"], case["new_value"]]))
        result["max_probability_increase"] = max(result["max_probability_increase"], effect)
    results = list(groups.values())
    for result in results:
        intervals = result.pop("increase_intervals")
        result["attribute_range_with_increases"] = ([min(v[0] for v in intervals), max(v[1] for v in intervals)]
                                                   if intervals else None)
    return {"status": "complete", "sampling": "deterministic coverage of predictor ranges, not a prevalence sample",
            "ranges": ranges, "results": results,
            "interpretation": "Conditional local sensitivity only. In-range/extrapolation are separate. No causal or global-monotonicity claim."}


def make_feedback(train, validation, reference, fit_info, behavior=None, mode="diagnostic"):
    pieces = [f"Validation NLL={validation['mean_nll']:.6f}; accuracy={validation['accuracy']:.4f}; "
              f"reference NLL={reference['mean_nll']:.6f}; train NLL={train['mean_nll']:.6f}.",
              f"Columns={fit_info['declared_features']}; effective rank={fit_info['effective_rank']}; "
              f"zero/common indices={fit_info['zero_or_common_columns']}; dependent indices={fit_info['dependent_columns']}.",
              f"Fit status={fit_info['fit_status']}; gradient norm={fit_info['gradient_inf_norm']:.3g}."]
    warnings = fit_info.get("stability", {}).get("warnings", [])
    pieces.append("Fit stability warnings=" + (", ".join(warnings) if warnings else "none detected") +
                  ". Passing a gradient check does not certify finite-MLE existence or coefficient identification.")
    if mode == "metrics":
        return "\n".join(pieces)
    if behavior and behavior["status"] == "complete":
        flagged = [r for r in behavior["results"] if r["own_probability_increases"]]
        if flagged:
            pieces.append("Training probe findings (designed sample counts, NOT population percentages):")
            for r in flagged:
                interval = r["attribute_range_with_increases"]
                pieces.append(f"{r['intervention']} {r['domain']}/{r['region']}: "
                              f"{r['own_probability_increases']}/{r['tested_rows']} increases, "
                              f"max dP={r['max_probability_increase']:.3g}, range={interval[0]:.2f}..{interval[1]:.2f}.")
        else:
            pieces.append("Training probes detected no own-probability increases on sampled checks; this is not a global proof.")
        pieces.append("Typical means predictor p05..p95; tail is the remainder. One-sided in-range differences "
                      "stay within observed predictor limits. Extrapolation is labelled separately.")
    else:
        pieces.append("Behavioral diagnostic unavailable; no behavioral conclusion inferred.")
    pieces.append("These are advisory conditional sensitivities, not causal evidence, hard constraints or score penalties. "
                  "Diminishing time disutility is allowed. PT components/total move consistently; other fields are held fixed. "
                  "Consider supported ranges, redundancy and predictive tradeoffs; retaining the structure is allowed. No test outcomes used.")
    # Preserve a complete bounded summary within the harness's default feedback allowance.
    result = "\n".join(pieces)
    if len(result.encode()) > 3900:
        result = result.encode()[:3600].decode("utf-8", errors="ignore") + "\nSummary truncated; detailed evidence retained. Diagnostics remain advisory."
    return result
