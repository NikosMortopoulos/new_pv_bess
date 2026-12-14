"""Leak-safe, gate-causal T-70 feature builder for Experiment 5 (regime-aware I2).

Shared by the corrected point forecaster (deliverable A) and the regime classifier
(deliverable B).  Every feature is guaranteed available at the decision time with a
>=70-minute prediction horizon.  Nothing in repo source is modified.

INFORMATION MODEL / LEAK GUARD (brief rules 1-3)
------------------------------------------------
* The target is formed at delivery step t.  The dispatch commits at the discrete
  IDA gates g in {0, 32, 64} (same cadence as Experiment 4), so every feature used
  to forecast step t in the forward block [g, L) must be known AT GATE g.
* Two feature families:
   - DA / forecast / calendar columns: known D-1, used PER-STEP at index t
     (DAM price, load & RES & solar & wind & aggregate-generation forecasts,
      intraday ISP requirement forecasts, temperature forecast, calendar).
     These carry the forward signal.
   - Realised columns: used only as GATE ANCHORS observed at g-LAG (LAG=5 -> 75 min,
     i.e. strictly older than the 70-min horizon) and broadcast across the block.
     The lead feature (t-g) lets the model decay the stale anchor.
* EXCLUSIONS (never a feature):
   - System_Imbalance_W6_version          (contemporaneous leak, brief rule 1)
   - System_Imbalance_Real_Time_version   (contemporaneous = the thing we forecast)
   - activatedEnergyUp/Down_RealTime, Actual_Load_GR, Solar_Production_RT_GR,
     Wind_Production_RT_GR                 (all contemporaneous realised)
* The workbook lag_8 / lag_96 columns are ALREADY pre-shifted (verified lag_8 100%,
  lag_96 100%: col[t] == realised[t-N]); SI_lag_96 (24 h) is gate-causal for the
  whole 24 h block so it is used PER-STEP; the other realised quantities enter only
  as the >=75-min gate anchor, so no column is ever shifted twice (brief rule 2).

Benchmark provisional imb_lag2 (30 min) and imb_lag4 (60 min) are DROPPED
(brief rule 3); the realised imbalance PRICE enters only at lag 5 (75 min) as a
gate anchor.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

LAG = 5                 # 75-min realised-observation lag (>= 70-min horizon)
TRAIL = 4               # 1-hour trailing window for the price-level anchor
GATE_STEPS = (0, 32, 64)

# --- workbook column groups ------------------------------------------------- #
DA_FORECASTS = [        # known D-1 / at the intraday auctions -> per-step, gate-causal
    "Load_Forecast_GR",
    "RES_Forecast_GR_DAM", "RES_Forecast_GR_IDA1", "RES_Forecast_GR_IDA2", "RES_Forecast_GR_IDA3",
    "Solar_Forecast_GR", "Wind_Forecast_GR", "Agg_Gen_Forecast_GR",
    "ISP_Req_GR_IDA1", "ISP_Req_GR_IDA2", "ISP_Req_GR_IDA3",
    "Mean_Temperature_2m", "isHoliday", "quarter_of_day", "season",
]
RT_CONTEMP = [          # contemporaneous realised -> excluded as features, used lagged only
    "System_Imbalance_Real_Time_version",
    "activatedEnergyUp_RealTime", "activatedEnergyDown_RealTime",
    "Actual_Load_GR", "Solar_Production_RT_GR", "Wind_Production_RT_GR",
]
SI_COL = "System_Imbalance_Real_Time_version"
SI_LAG96 = "System_Imbalance_Real_Time_version_lag_96"   # 24h, gate-causal per-step
W6_COL = "System_Imbalance_W6_version"                   # EXCLUDED (leak)


def _shift(a, k):
    """a[i] -> a[i-k]; first k entries NaN (look back k steps)."""
    out = np.full_like(a, np.nan, dtype=float)
    if k < len(a):
        out[k:] = a[:len(a) - k]
    return out


def load_aligned(env, xlsx_path):
    """Align workbook columns onto env's full-year index on the exact UTC instant."""
    df = pd.read_excel(xlsx_path, sheet_name="Sheet1")
    t = pd.to_datetime(df["timestamp"], utc=True)
    df = df.assign(_utc=t).set_index("_utc").sort_index()
    df = df[~df.index.duplicated(keep="first")]
    env_utc = env._ts.tz_convert("UTC")
    keep = DA_FORECASTS + RT_CONTEMP + [SI_LAG96]
    out = {c: df[c].reindex(env_utc).to_numpy(dtype=float) for c in keep}
    out["_coverage"] = float(np.mean(~np.isnan(out[SI_COL])))
    return out


class FeatureSpace:
    """Builds gate-anchored feature matrices for forward blocks [g, L)."""

    def __init__(self, env, L, xlsx_path):
        self.env = env
        self.L = int(L)
        self.imb = np.asarray(env._imb, float)        # settled single-price imbalance (EUR/MWh) = target A
        self.dam = np.asarray(env._dam, float)
        self.idp = np.asarray(env._idp, float)
        self.cup = np.asarray(env._cup, float)
        self.cdn = np.asarray(env._cdn, float)
        self.pv_act = np.asarray(env._pv_act, float)
        self.pv_fc = np.asarray(env._pv_fc, float)

        ts = env._ts
        naive = ts.tz_localize(None) if ts.tz is not None else ts
        tod = naive.hour.values + naive.minute.values / 60.0
        dow = naive.dayofweek.values.astype(float)
        mon = naive.month.values.astype(float)

        m = load_aligned(env, xlsx_path)
        self.coverage = m["_coverage"]
        self.SI = m[SI_COL]                            # contemporaneous system imbalance (classifier target driver)

        # ---- per-step (gate-causal) registry: known D-1 ---- #
        reg = {}
        reg["dam_t"] = self.dam
        reg["cup_t"] = self.cup
        reg["cdn_t"] = self.cdn
        reg["pv_fc_t"] = self.pv_fc
        reg["tod_sin"] = np.sin(2 * np.pi * tod / 24.0)
        reg["tod_cos"] = np.cos(2 * np.pi * tod / 24.0)
        reg["dow_sin"] = np.sin(2 * np.pi * dow / 7.0)
        reg["dow_cos"] = np.cos(2 * np.pi * dow / 7.0)
        reg["month_sin"] = np.sin(2 * np.pi * mon / 12.0)
        reg["month_cos"] = np.cos(2 * np.pi * mon / 12.0)
        for c in DA_FORECASTS:
            reg[c] = m[c]
        # net-load forecast proxy (per-step, known D-1)
        reg["netload_fc"] = m["Load_Forecast_GR"] - m["Agg_Gen_Forecast_GR"]
        reg["res_total_fc"] = m["Solar_Forecast_GR"] + m["Wind_Forecast_GR"]
        # 24h-lagged system imbalance: gate-causal for the whole block -> per-step
        reg["SI_lag96"] = m[SI_LAG96]
        self.reg = reg
        self.perstep_names = [
            "dam_t", "cup_t", "cdn_t", "pv_fc_t",
            "tod_sin", "tod_cos", "dow_sin", "dow_cos", "month_sin", "month_cos",
        ] + DA_FORECASTS + ["netload_fc", "res_total_fc", "SI_lag96"]

        # realised columns used ONLY as >=75-min gate anchors (broadcast)
        self._anchor_src = {
            "SI": m[SI_COL], "actUp": m["activatedEnergyUp_RealTime"],
            "actDn": m["activatedEnergyDown_RealTime"], "load": m["Actual_Load_GR"],
            "solar": m["Solar_Production_RT_GR"], "wind": m["Wind_Production_RT_GR"],
        }
        self.anchor_names = [
            "a_SI", "a_actUp", "a_actDn", "a_load", "a_solar", "a_wind",
            "a_imb", "a_spread", "a_idpspread", "a_pverr", "a_imbtrail", "lead",
        ]
        self.feat_names = self.perstep_names + self.anchor_names

    # ---- gate anchors observed at g-LAG (75 min before the gate) ---- #
    def _anchors(self, day_start, g):
        G = day_start + g
        gl = G - LAG
        a = {}
        if gl >= 0:
            for k, src in self._anchor_src.items():
                a[k] = src[gl]
            a["imb"] = self.imb[gl]
            a["spread"] = self.imb[gl] - self.dam[gl]
            a["idpspread"] = self.idp[gl] - self.dam[gl]
            a["pverr"] = self.pv_act[gl] - self.pv_fc[gl]
            lo = max(0, gl - TRAIL)
            a["imbtrail"] = float(np.nanmean(self.imb[lo:gl])) if gl > lo else self.imb[gl]
        else:
            for k in list(self._anchor_src) + ["imb", "spread", "idpspread", "pverr", "imbtrail"]:
                a[k] = 0.0
        return a

    def block_features(self, day_start, g, t_end):
        """Feature matrix + absolute indices for delivery steps t in [g, t_end)."""
        a = self._anchors(day_start, g)
        ts_local = np.arange(g, t_end)
        G_t = day_start + ts_local
        n = len(ts_local)
        cols = [self.reg[name][G_t] for name in self.perstep_names]
        cols += [
            np.full(n, a["SI"]), np.full(n, a["actUp"]), np.full(n, a["actDn"]),
            np.full(n, a["load"]), np.full(n, a["solar"]), np.full(n, a["wind"]),
            np.full(n, a["imb"]), np.full(n, a["spread"]), np.full(n, a["idpspread"]),
            np.full(n, a["pverr"]), np.full(n, a["imbtrail"]),
            (ts_local - g).astype(float),
        ]
        return np.column_stack(cols), G_t

    # ---- gate-anchored sample builder over the whole horizon ---- #
    def build_samples(self, days, day_start_fn, target):
        """target: 'price' -> imb[t]; 'SI' -> contemporaneous SI[t]."""
        Xs, ys, Gs = [], [], []
        gates = [g for g in GATE_STEPS if g < self.L]
        for d in days:
            ds = int(day_start_fn(d))
            for ig, g in enumerate(gates):
                nxt = gates[ig + 1] if ig + 1 < len(gates) else self.L
                X, G_t = self.block_features(ds, g, nxt)
                Xs.append(X)
                ys.append(self.imb[G_t] if target == "price" else self.SI[G_t])
                Gs.append(G_t)
        return np.vstack(Xs), np.concatenate(ys), np.concatenate(Gs)
