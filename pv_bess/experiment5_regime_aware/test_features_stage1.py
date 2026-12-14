"""Synthetic timing and feature-matrix regression tests (no market files)."""
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pandas as pd

import features
from features_stage1 import AnchorTimingFeatureSpace, latest_completed_index


class TimingTests(unittest.TestCase):
    def test_completed_interval_boundary(self):
        # T-70 + 120-min publication + 15-min observation = 205 min.
        self.assertEqual(latest_completed_index(100), 86)
        self.assertEqual(latest_completed_index(100, horizon_min=0,
                                                publication_min=0), 99)
        self.assertEqual(latest_completed_index(100, horizon_min=0,
                                                publication_min=15), 98)
        self.assertEqual(latest_completed_index(100, publication_min=30), 92)

    def test_invalid_parameters(self):
        for kwargs in ({"horizon_min": -1}, {"publication_min": -1},
                       {"step_min": 0}, {"publication_min": float("nan")}):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                latest_completed_index(100, **kwargs)


class FeatureTests(unittest.TestCase):
    def setUp(self):
        n = 300
        a = np.arange(n, dtype=float)
        self.env = SimpleNamespace(
            _ts=pd.date_range("2025-01-01", periods=n, freq="15min", tz="UTC"),
            _imb=a + 10_000, _dam=a, _idp=a + 20_000,
            _cup=a, _cdn=a, _pv_act=a, _pv_fc=a,
        )
        self.data = {name: a.copy() for name in
                     features.DA_FORECASTS + features.RT_CONTEMP}
        self.data[features.SI_LAG96] = np.r_[np.full(96, np.nan), a[:-96]]
        self.data["_coverage"] = 1.0

    def build(self, **kwargs):
        with patch.object(features, "load_aligned", return_value=self.data):
            return AnchorTimingFeatureSpace(self.env, 96, "unused.xlsx", **kwargs)

    def test_national_anchors_and_removed_columns(self):
        fs = self.build()
        x, idx = fs.block_features(96, 0, 96)
        self.assertEqual(x.shape, (96, len(fs.feat_names)))
        self.assertEqual(idx[0], 96)
        for name in fs._anchor_src:
            np.testing.assert_array_equal(x[:, fs.feat_names.index("a_" + name)], 82)
        for name in ("a_imb", "a_spread", "a_imbtrail", "a_idpspread", "a_pverr"):
            self.assertNotIn(name, fs.feat_names)

    def test_pre_shifted_si_is_masked_at_gate_cutoff(self):
        fs = self.build()
        x, _ = fs.block_features(96, 0, 96)
        si = x[:, fs.feat_names.index("SI_lag96")]
        np.testing.assert_array_equal(si[:83], np.arange(83))
        self.assertTrue(np.isnan(si[83:]).all())

    def test_settled_price_values_cannot_change_features(self):
        fs = self.build()
        before, _ = fs.block_features(96, 32, 96)
        fs.imb[:] = -99999.0
        after, _ = fs.block_features(96, 32, 96)
        np.testing.assert_allclose(before, after, equal_nan=True)

    def test_missing_early_history(self):
        fs = self.build()
        x, _ = fs.block_features(0, 0, 32)
        for name in fs._anchor_src:
            self.assertTrue(np.isnan(x[:, fs.feat_names.index("a_" + name)]).all())

    def test_reject_nonuniform_grid(self):
        self.env._ts = self.env._ts.delete(10)
        with self.assertRaisesRegex(ValueError, "contiguous UTC"):
            self.build()

    def test_configurable_latency(self):
        fs = self.build(national_publication_min=30)
        x, _ = fs.block_features(96, 32, 33)
        self.assertEqual(x[0, fs.feat_names.index("a_SI")], 120)

    def test_targets_remain_realized_values(self):
        fs = self.build()
        x, y, idx = fs.build_samples([1], lambda _: 96, target="price")
        self.assertEqual(len(x), 96)
        np.testing.assert_array_equal(y, self.env._imb[idx])


if __name__ == "__main__":
    unittest.main()
