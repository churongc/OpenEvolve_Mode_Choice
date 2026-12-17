"""Small numerical/diagnostic regression checks; no sandbox, LLM, or real test data."""
import unittest
import numpy as np
from scipy.special import softmax
from . import baseline
from .numerics import fit_with_diagnostics, objective
from .feedback import build_probes, probe_behavior, PT_COMPONENTS, SPECS
from .group_splits import prepare, audit


class TaskChecks(unittest.TestCase):
    def test_numerics_and_redundancy(self):
        rng = np.random.default_rng(21)
        x = rng.normal(size=(300, 4, 3))
        y = rng.integers(0, 4, len(x))
        b, _ = fit_with_diagnostics(x, y)
        augmented = np.concatenate([x, x[:, :, :1]*1e8, np.ones((len(x),4,1)),
                                     np.zeros((len(x),4,1))], axis=2)
        a, info = fit_with_diagnostics(augmented, y)
        self.assertEqual(info["effective_rank"], 3)
        np.testing.assert_allclose(softmax(x@b, axis=1), softmax(augmented@a, axis=1), atol=1e-7)
        self.assertEqual(info["zero_or_common_columns"], [4,5])

    def test_separation_not_called_stable(self):
        x = np.zeros((100,4,1)); x[:,0,0] = 1
        _, info = fit_with_diagnostics(x, np.zeros(100, dtype=int))
        self.assertTrue(info["numerical_converged"])
        self.assertEqual(info["fit_status"], "warning")
        self.assertIn("near_perfect_fit_possible_separation", info["stability"]["warnings"])

    def rows(self):
        rows = []
        for j in range(100):
            row = {f"time_{m}_min": str(j+10) for m in ("walk","cycle","pt","car")}
            row.update(cost_walk="0", cost_cycle="0", cost_pt=str(j/10), cost_car=str(j/10))
            for field in PT_COMPONENTS:
                row[field] = str((j+10)/5)
            rows.append(row)
        return rows

    def test_probe_domains_and_pt_consistency(self):
        rows = self.rows()
        cases, changed, ranges = build_probes(rows)
        for case, row in zip(cases, changed):
            field = next(field for label, _, field, _ in SPECS if label==case["intervention"])
            r = ranges[case["intervention"]]
            if case["domain"] == "in_range":
                self.assertGreaterEqual(float(row[field]), r["min"]-1e-10)
                self.assertLessEqual(float(row[field]), r["max"]+1e-10)
            else:
                self.assertTrue(float(row[field]) < r["min"] or float(row[field]) > r["max"])
            if case["region"] == "typical":
                self.assertTrue(r["p05"] <= case["base_value"] <= r["p95"])
            if case["region"] == "tail":
                self.assertTrue(case["base_value"] < r["p05"] or case["base_value"] > r["p95"])
            self.assertAlmostEqual(sum(float(row[f]) for f in PT_COMPONENTS),float(row["time_pt_min"]))
        # With a positive time effect, both forward and backward differences must flag an increase.
        def trusted_extract(code, selected):
            return list(baseline.FEATURE_NAMES), baseline.build_features(selected)
        behavior = probe_behavior("trusted", rows, baseline.build_features(rows),
                                  np.array([0,0,0,1,0]), list(baseline.FEATURE_NAMES), trusted_extract)
        for result in behavior["results"]:
            if result["intervention"].startswith("time_"):
                self.assertEqual(result["own_probability_increases"], result["tested_rows"])

    def test_grouped_policies(self):
        rows = [{"obs_id": str(i), "source_split": "test" if i>=16 else "train"} for i in range(20)]
        mapping = {str(i): str(i//2) for i in range(20)}
        for policy in ("preserve-test", "full"):
            result = prepare(rows, mapping, policy, 42)
            self.assertFalse(any(audit(mapping,result).values()))
            self.assertEqual(sum(map(len,result["splits"].values())),20)
        mapping["16"] = mapping["0"]
        with self.assertRaises(ValueError):
            prepare(rows,mapping,"preserve-test",42)


if __name__ == "__main__":
    unittest.main()
