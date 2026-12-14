"""Stage 3: synthetic runner tests; no data downloads or economic dispatch."""
import unittest
from types import SimpleNamespace

import numpy as np
import pandas as pd

from run_stage3_skill import build_matrix, eligible_days, evaluate, label_si, price_metrics, regime_metrics


class FakeFeatures:
    L = 96
    feat_names = ["dam_t", "lead", "signal"]

    def __init__(self):
        n = 20 * self.L
        self.env = SimpleNamespace(_ts=pd.date_range("2025-01-01", periods=n, freq="15min", tz="UTC"))
        i = np.arange(n)
        self.dam = 100. + 10 * np.sin(i * 2 * np.pi / 96)
        self.SI = (i % 3).astype(float)
        self.imb = self.dam + 20 * (self.SI - 1)

    def block_features(self, day_start, g, t_end):
        ix = day_start + np.arange(g, t_end)
        return np.column_stack((self.dam[ix], np.arange(len(ix)), self.SI[ix])), ix


class SkillTests(unittest.TestCase):
    def setUp(self):
        self.fs = FakeFeatures()
        self.start = lambda d: d * 96

    def test_label_cutoff_includes_completed_interval(self):
        cutoff = pd.Timestamp("2025-01-03 02:00Z")
        self.assertEqual(eligible_days(self.fs, [0, 1, 2], self.start, cutoff, 120), [0, 1])
        self.assertEqual(eligible_days(self.fs, [0, 1, 2], self.start,
                                       cutoff - pd.Timedelta(seconds=1), 120), [0])

    def test_cadence_matches_feature_lead(self):
        for step in (1, 4, 32):
            x, idx = build_matrix(self.fs, [1, 2], self.start, step)
            np.testing.assert_array_equal(idx, np.arange(96, 288))
            np.testing.assert_array_equal(x[:, 1], np.tile(np.arange(step), 192 // step))

    def test_nonfinite_si_labels_excluded(self):
        np.testing.assert_array_equal(label_si([0, 1, 2, np.nan, np.inf], [.5, 1.5]),
                                      [0, 1, 2, -1, -1])

    def test_price_metric_common_support(self):
        m = price_metrics([10, 20, 1000], [10, 30, np.nan], np.array([True, True, False]))
        self.assertEqual(m["n"], 2)
        self.assertEqual(m["MAE"], 5.)

    def test_regime_metrics(self):
        r = regime_metrics(np.array([0, 1, 2]), np.eye(3))
        self.assertEqual(r["accuracy"], 1.)
        self.assertEqual(r["Brier_multiclass"], 0.)

    def test_synthetic_end_to_end(self):
        result = evaluate(self.fs, list(range(10)), [10, 11, 12], [13, 14], self.start, 4, max_iter=5)
        self.assertEqual(result["price_common_support"], 192)
        self.assertEqual(len(result["price"]), 5)
        self.assertEqual(result["regime"]["calibrated"]["n"], 192)
        self.assertEqual(result["step_slots"], 4)


if __name__ == "__main__":
    unittest.main()
