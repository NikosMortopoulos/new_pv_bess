"""Stage 2 regression tests: synthetic timestamp and vintage fixtures."""
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pandas as pd

import features
from features_stage2 import VintageFeatureSpace


class VintageTests(unittest.TestCase):
    def setUp(self):
        n = 300
        a = np.arange(n, dtype=float)
        ts = pd.date_range("2025-01-01", periods=n, freq="15min", tz="UTC")
        pub = {
            ("2025-01-02", "DAM"): pd.Timestamp("2025-01-01 14:30Z"),
            ("2025-01-02", "ISP1"): pd.Timestamp("2025-01-01 18:00Z"),
            ("2025-01-02", "IDA1"): pd.Timestamp("2025-01-01 16:22Z"),
            ("2025-01-02", "IDA2"): pd.Timestamp("2025-01-01 23:22Z"),
            ("2025-01-02", "IDA3"): pd.Timestamp("2025-01-02 11:22Z"),
        }
        ida3 = np.full(n, np.nan)
        ida3[96 + 48:192] = 170.
        self.env = SimpleNamespace(
            _ts=ts, _imb=a + 10_000, _dam=np.full(n, 100.),
            _idp=np.full(n, 99999.), _cup=np.full(n, 20.),
            _cdn=np.full(n, 25.), _pv_act=a, _pv_fc=np.full(n, 99999.),
            info_data=SimpleNamespace(
                published=pub, ida1=np.full(n, 110.),
                ida2=np.full(n, 120.), ida3=ida3,
            ),
            _wx={"d1": (np.full(n, 40.), None, None),
                 "d2": (np.full(n, 30.), None, None),
                 "short_lead": (np.full(n, 99999.), None, None)},
        )
        self.data = {name: a.copy() for name in features.DA_FORECASTS + features.RT_CONTEMP}
        self.data[features.SI_LAG96] = np.r_[np.full(96, np.nan), a[:-96]]
        self.data["_coverage"] = 1.0

    def build(self, **kwargs):
        with patch.object(features, "load_aligned", return_value=self.data):
            return VintageFeatureSpace(self.env, 96, "unused.xlsx", **kwargs)

    def col(self, fs, x, name):
        return x[:, fs.feat_names.index(name)]

    def test_midnight_decision_is_previous_day(self):
        fs = self.build()
        self.assertEqual(fs.decision_time(96, 0), pd.Timestamp("2025-01-01 22:50Z"))
        x, _ = fs.block_features(96, 0, 96)
        np.testing.assert_array_equal(self.col(fs, x, "id_spread_t"), 10.)
        np.testing.assert_array_equal(self.col(fs, x, "dam_t"), 100.)

    def test_ida3_hidden_until_published(self):
        fs = self.build()
        before, _ = fs.block_features(96, 48, 96)
        self.assertEqual(fs.decision_time(96, 48), pd.Timestamp("2025-01-02 10:50Z"))
        np.testing.assert_array_equal(self.col(fs, before, "id_spread_t"), 20.)
        after, _ = fs.block_features(96, 52, 96)
        np.testing.assert_array_equal(self.col(fs, after, "id_spread_t"), 70.)

    def test_publication_exactly_at_decision_is_visible(self):
        self.env.info_data.published[("2025-01-02", "IDA3")] = pd.Timestamp("2025-01-02 10:50Z")
        fs = self.build()
        x, _ = fs.block_features(96, 48, 96)
        np.testing.assert_array_equal(self.col(fs, x, "id_spread_t"), 70.)

    def test_missing_auction_period_falls_back_to_previous_auction(self):
        self.env.info_data.ida3[96 + 54] = np.nan
        fs = self.build()
        x, _ = fs.block_features(96, 52, 56)
        np.testing.assert_array_equal(self.col(fs, x, "id_spread_t"), [70., 70., 20., 70.])

    def test_unpublished_dam_and_missing_isp_are_masked(self):
        self.env.info_data.published[("2025-01-02", "DAM")] = pd.Timestamp("2025-01-01 23:00Z")
        del self.env.info_data.published[("2025-01-02", "ISP1")]
        fs = self.build()
        x, _ = fs.block_features(96, 0, 32)
        for name in ("dam_t", "id_spread_t", "cup_t", "cdn_t"):
            self.assertTrue(np.isnan(self.col(fs, x, name)).all())

    def test_fixed_lead_pv_and_no_short_lead(self):
        fs = self.build()
        x, _ = fs.block_features(96, 0, 96)
        pv = self.col(fs, x, "pv_fc_t")
        # d1 available through 22:45; d2 needed for 23:00 onward.
        np.testing.assert_array_equal(pv[:92], 40.)
        np.testing.assert_array_equal(pv[92:], 30.)
        self.env._wx["short_lead"][0][:] = -99999.
        self.env._idp[:] = -99999.
        again, _ = fs.block_features(96, 0, 96)
        np.testing.assert_allclose(x, again, equal_nan=True)

    def test_workbook_forecasts_omitted_by_default(self):
        fs = self.build()
        for name in ("RES_Forecast_GR_IDA3", "Load_Forecast_GR", "netload_fc"):
            self.assertNotIn(name, fs.feat_names)

    def test_workbook_forecast_with_metadata(self):
        name = "RES_Forecast_GR_IDA3"
        ts = self.env._ts
        stamps = pd.Series(pd.Timestamp("2025-01-02 11:22Z"), index=ts)
        fs = self.build(forecast_published_at={name: stamps})
        x, _ = fs.block_features(96, 48, 96)
        self.assertTrue(np.isnan(self.col(fs, x, name)).all())
        x, idx = fs.block_features(96, 52, 96)
        np.testing.assert_array_equal(self.col(fs, x, name), self.data[name][idx])

    def test_naive_or_misaligned_workbook_metadata_rejected(self):
        name = "Load_Forecast_GR"
        ts = self.env._ts
        for stamps in (
            pd.Series(pd.Timestamp("2025-01-01"), index=ts),
            pd.Series(pd.Timestamp("2025-01-01Z".replace("Z", " 00:00Z")), index=ts + pd.Timedelta(minutes=15)),
        ):
            with self.subTest(stamps=stamps.iloc[0]), self.assertRaises(ValueError):
                self.build(forecast_published_at={name: stamps})

    def test_stage1_anchors_preserved(self):
        fs = self.build()
        x, idx = fs.block_features(96, 0, 96)
        self.assertEqual(x.shape, (96, len(fs.feat_names)))
        np.testing.assert_array_equal(self.col(fs, x, "a_SI"), 82.)
        self.assertTrue(np.isnan(self.col(fs, x, "SI_lag96")[83:]).all())
        self.assertNotIn("a_imb", fs.feat_names)


if __name__ == "__main__":
    unittest.main()
