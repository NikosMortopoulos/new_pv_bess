"""Manakidis-2025 I2 imbalance-PRICE forecaster for Experiment 4.

This replaces the token-free I2-lite LOWER BOUND with the BEST realistic,
leak-safe forecaster the data allows: it joins (on the true UTC instant) the
Manakidis (2025) Greek system-state features to the benchmark's own
in-day-observable features and predicts the realised single-price imbalance
(EUR/MWh, = env._imb) over the dispatch horizon.

INFORMATION MODEL (stated explicitly, as the brief requires):
  The benchmark's realised imbalance price is used LAGGED ~30 min (imb[t-2]) and
  ~60 min (imb[t-4]) as a *provisional* signal. rev1 hides the imbalance price
  in-day, so admitting a ~30-min-lagged provisional imbalance is a deliberate
  REALISTIC-INFORMATION-MODEL assumption. The resulting I2 row is therefore
  "I2 under a realistic ~30-min provisional information model".

LEAK GUARD:
  * every CONTEMPORANEOUS real-time (RT) Manakidis column is EXCLUDED
    (System_Imbalance_Real_Time_version, activatedEnergy*_RealTime,
     Actual_Load_GR, Solar_Production_RT_GR, Wind_Production_RT_GR);
  * only the >=2h-lagged realised columns (…_lag_8 = 2h, …_lag_96 = 24h) are used;
  * System_Imbalance_W6_version (a suspected contemporaneous leak) is EXCLUDED
    from the main model and offered only as a separate with-W6 sensitivity;
  * the benchmark imbalance-price feature is lagged >=30 min.

Feature sets (one class, selectable):
  "combined"        : Manakidis system-state (forecasts + >=2h-lagged realised)
                      + benchmark in-day provisional (imb lag 30/60, price_id-DAM
                      spread lagged, own-plant PV-forecast-error lagged) + DAM
                      shape + calendar.   <-- the headline I2 forecaster.
  "system_state"    : Manakidis system-state + DAM shape + calendar ONLY
                      (NO benchmark provisional imbalance).  Isolates whether the
                      published system state alone forecasts the price.
  "provisional_only": benchmark provisional imbalance (lag 30/60 + trailing)
                      + DAM shape + calendar ONLY (NO Manakidis).
  "combined_w6"     : combined + System_Imbalance_W6_version[t] (contemporaneous;
                      the suspected-leak sensitivity).

Target: env._imb[t].  Model: HistGradientBoostingRegressor(absolute_error),
fitted once on TRAIN (Jan-Sep 2025), frozen for the strictly later TEST
(Oct-Dec 2025) -> a genuine walk-forward.  No repo source modified.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor

LAG30 = 2             # ~30-min provisional imbalance lag (benchmark in-day signal)
LAG60 = 4             # ~60-min provisional imbalance lag
TRAIL = 4             # 1-hour trailing-mean window for the imbalance level anchor
GATE_STEPS = (0, 32, 64)   # kept for reference / comparability with I1

# Manakidis columns we keep (leak-safe), grouped.
MANA_FORECASTS = [
    "Load_Forecast_GR",
    "RES_Forecast_GR_DAM", "RES_Forecast_GR_IDA1", "RES_Forecast_GR_IDA2", "RES_Forecast_GR_IDA3",
    "Solar_Forecast_GR", "Wind_Forecast_GR", "Agg_Gen_Forecast_GR",
    "ISP_Req_GR_IDA1", "ISP_Req_GR_IDA2", "ISP_Req_GR_IDA3",
    "Mean_Temperature_2m", "isHoliday", "quarter_of_day", "season",
]
MANA_LAGGED = [                       # >=2h-lagged realised columns (leak-safe)
    "activatedEnergyUp_RealTime_lag_8", "activatedEnergyDown_RealTime_lag_8",
    "Actual_Load_GR_lag_8", "Solar_Production_RT_GR_lag_8",
    "Wind_Production_RT_GR_lag_8",
    "System_Imbalance_Real_Time_version_lag_8",
    "System_Imbalance_Real_Time_version_lag_96",
]
W6_COL = "System_Imbalance_W6_version"
# contemporaneous RT columns that must NEVER be used as features
RT_EXCLUDE = [
    "System_Imbalance_Real_Time_version", "activatedEnergyUp_RealTime",
    "activatedEnergyDown_RealTime", "Actual_Load_GR", "Solar_Production_RT_GR",
    "Wind_Production_RT_GR",
]


def load_manakidis_aligned(env, xlsx_path):
    """Return {col: np.array aligned to env's full-year index} for the kept columns.

    The xlsx timestamp is tz-aware; it is converted to UTC and reindexed onto
    env._ts (Europe/Athens -> UTC) on the exact instant. Unmatched steps -> NaN.
    """
    df = pd.read_excel(xlsx_path, sheet_name="Sheet1")
    t = pd.to_datetime(df["timestamp"], utc=True)
    df = df.assign(_utc=t).set_index("_utc").sort_index()
    df = df[~df.index.duplicated(keep="first")]
    env_utc = env._ts.tz_convert("UTC")
    keep = MANA_FORECASTS + MANA_LAGGED + [W6_COL]
    out = {}
    for c in keep:
        out[c] = df[c].reindex(env_utc).to_numpy(dtype=float)
    # coverage diagnostic on the imbalance-lag column
    out["_coverage"] = float(np.mean(~np.isnan(out["System_Imbalance_Real_Time_version_lag_8"])))
    return out


def _shift(a, k):
    """a[i] -> a[i-k] (look back k steps); first k entries become NaN."""
    out = np.full_like(a, np.nan, dtype=float)
    if k < len(a):
        out[k:] = a[:len(a) - k]
    return out


class ManakidisForecaster:
    def __init__(self, env, L, xlsx_path, feature_set="combined"):
        self.env = env
        self.L = int(L)
        self.feature_set = feature_set
        self.model: HistGradientBoostingRegressor | None = None

        # benchmark global arrays (indexed by absolute step)
        imb = np.asarray(env._imb, float)
        dam = np.asarray(env._dam, float)
        idp = np.asarray(env._idp, float)
        pv_act = np.asarray(env._pv_act, float)
        pv_fc = np.asarray(env._pv_fc, float)
        self.imb = imb
        self.dam = dam

        # calendar from env timestamps
        ts = env._ts
        naive = ts.tz_localize(None) if ts.tz is not None else ts
        tod = naive.hour.values + naive.minute.values / 60.0
        dow = naive.dayofweek.values.astype(float)
        mon = naive.month.values.astype(float)

        # Manakidis aligned columns
        mana = load_manakidis_aligned(env, xlsx_path)
        self.coverage = mana["_coverage"]

        # ---- assemble the feature registry (name -> global array) ----
        reg = {}
        # DAM shape + calendar (shared context across all feature sets)
        reg["dam_t"] = dam
        reg["tod_sin"] = np.sin(2 * np.pi * tod / 24.0)
        reg["tod_cos"] = np.cos(2 * np.pi * tod / 24.0)
        reg["dow_sin"] = np.sin(2 * np.pi * dow / 7.0)
        reg["dow_cos"] = np.cos(2 * np.pi * dow / 7.0)
        reg["month_sin"] = np.sin(2 * np.pi * mon / 12.0)
        reg["month_cos"] = np.cos(2 * np.pi * mon / 12.0)
        # Manakidis system-state (per-step; forecasts known D-1, lagged realised >=2h)
        for c in MANA_FORECASTS + MANA_LAGGED:
            reg[c] = mana[c]
        reg[W6_COL] = mana[W6_COL]
        # benchmark in-day provisional (observed with >=30-min lag)
        reg["imb_lag30"] = _shift(imb, LAG30)
        reg["imb_lag60"] = _shift(imb, LAG60)
        reg["spread_lag30"] = _shift(imb, LAG30) - _shift(dam, LAG30)
        reg["idp_spread_lag30"] = _shift(idp, LAG30) - _shift(dam, LAG30)
        reg["pverr_lag30"] = _shift(pv_act, LAG30) - _shift(pv_fc, LAG30)
        trail = pd.Series(imb).rolling(TRAIL, min_periods=1).mean().to_numpy()
        reg["imb_trail"] = _shift(trail, LAG30)
        self.reg = reg

        shared = ["dam_t", "tod_sin", "tod_cos", "dow_sin", "dow_cos",
                  "month_sin", "month_cos"]
        mana_names = MANA_FORECASTS + MANA_LAGGED
        prov_names = ["imb_lag30", "imb_lag60", "spread_lag30",
                      "idp_spread_lag30", "pverr_lag30", "imb_trail"]
        if feature_set == "combined":
            names = shared + mana_names + prov_names
        elif feature_set == "system_state":
            names = shared + mana_names
        elif feature_set == "provisional_only":
            names = shared + prov_names
        elif feature_set == "combined_w6":
            names = shared + mana_names + prov_names + [W6_COL]
        else:
            raise ValueError(f"unknown feature_set {feature_set!r}")
        self.feat_names = names

    # ---- feature matrix for a set of absolute delivery indices ----
    def _X(self, G):
        G = np.asarray(G, int)
        return np.column_stack([self.reg[n][G] for n in self.feat_names])

    # ---- training over all delivery steps [0, L) of the given days ----
    def build_samples(self, days, day_start_fn):
        Gs = []
        for d in days:
            s = int(day_start_fn(d))
            Gs.append(np.arange(s, s + self.L))
        G = np.concatenate(Gs)
        return self._X(G), self.imb[G]

    def fit(self, train_days, day_start_fn):
        X, y = self.build_samples(train_days, day_start_fn)
        self.model = HistGradientBoostingRegressor(
            loss="absolute_error", max_iter=500, learning_rate=0.05,
            max_depth=5, min_samples_leaf=60, l2_regularization=1.0,
            early_stopping=False, random_state=0,
        )
        self.model.fit(X, y)
        self._train_shape = X.shape
        return self

    # ---- prediction ----
    def predict_steps(self, G):
        return self.model.predict(self._X(G))

    def predict_day(self, day_start):
        G = np.arange(day_start, day_start + self.L)
        return self.model.predict(self._X(G))

    def predict_block(self, day_start, g):
        G = np.arange(day_start + g, day_start + self.L)
        return self.model.predict(self._X(G))
