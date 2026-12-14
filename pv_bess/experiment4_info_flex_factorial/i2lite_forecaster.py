"""I2-lite: a TOKEN-FREE near-term imbalance-price forecaster for Experiment 4.

This is the token-independent stand-in for the ENTSO-E / Manakidis-style I2 row.
It uses ONLY features that are already in the benchmark dataset AND causally
observable at the in-day decision step t (strict leak guard):

  Known at D-1 (available for every delivery step t of the day):
    - DAM price profile  dam[t]
    - aFRR ISP1 capacity prices  cup[t], cdn[t]  (reserve-scarcity proxy)
    - day-ahead PV forecast  pv_fc[t]  and weather forecasts wind_f[t], ghi_f[t]
      (a deterministic proxy for expected regional RES)
    - calendar: time-of-day (sin/cos), day-of-week (sin/cos), month (sin/cos)

  Observed up to the decision gate g, with a realistic ~LAG_STEPS (30-min) lag,
  broadcast across the forward block (persistence anchors):
    - last observed imbalance price            imb[G-LAG]
    - last observed imbalance-DAM spread        imb[G-LAG] - dam[G-LAG]
    - last observed intraday(price_id)-DAM spr  idp[G-LAG] - dam[G-LAG]
    - last observed OWN-PLANT PV forecast error pv_act[G-LAG] - pv_fc[G-LAG]
      (a causal, in-hand proxy for regional solar/RES forecast error)
    - 1-hour trailing mean of realised imbalance mean(imb[G-LAG-4 : G-LAG])
    - lead time of the delivery step from the gate (t - g), so the model can
      decay the stale persistence anchor as the forward horizon grows.

NOTHING uses information from on/after the delivery step t, and nothing uses the
ENTSO-E system-state features (net-load error, wind, balancing activations) that
the richer Manakidis-style model would add. So this forecaster is a conservative
LOWER BOUND on a realistic in-hand forecaster.

Target: the realised near-term imbalance price imb[t] over the dispatch horizon.
Trained once on the TRAIN split (Jan-Jul 2025), frozen, evaluated on the strictly
later TEST split (Oct-Dec 2025) -> a genuine walk-forward (train precedes test).

No repo source modified.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor

LAG_STEPS = 2            # ~30-min provisional observation lag (same as harness I1)
GATE_STEPS = (0, 32, 64) # discrete IDA re-plan cadence (same as harness)
TRAIL = 4                # 1-hour trailing-mean window for the imbalance level anchor


class I2LiteForecaster:
    """Gate-anchored, leak-guarded near-term imbalance-price forecaster."""

    def __init__(self, env, L):
        self.env = env
        self.L = int(L)
        # Global (full-year) feature arrays, indexed by absolute step.
        self.imb = np.asarray(env._imb, float)
        self.dam = np.asarray(env._dam, float)
        self.idp = np.asarray(env._idp, float)
        self.cup = np.asarray(env._cup, float)
        self.cdn = np.asarray(env._cdn, float)
        self.pv_act = np.asarray(env._pv_act, float)
        self.pv_fc = np.asarray(env._pv_fc, float)
        self.wind_f = np.asarray(env._wind_f, float)
        self.ghi_f = np.asarray(env._ghi_f, float)
        ts = env._ts
        naive = ts.tz_localize(None) if ts.tz is not None else ts
        self.tod = (naive.hour.values + naive.minute.values / 60.0)  # 0..24
        self.dow = naive.dayofweek.values.astype(float)              # 0..6
        self.month = naive.month.values.astype(float)                # 1..12
        self.model: HistGradientBoostingRegressor | None = None
        self.feat_names = [
            "dam_t", "cup_t", "cdn_t", "pv_fc_t", "wind_f_t", "ghi_f_t",
            "tod_sin", "tod_cos", "dow_sin", "dow_cos", "month_sin", "month_cos",
            "imb_obs", "spread_obs", "idp_spread_obs", "pverr_obs", "imb_trail",
            "lead",
        ]

    # ---- feature construction ------------------------------------------------
    def _anchors(self, day_start, g):
        """Persistence anchors observed at gate g (absolute idx G=day_start+g)."""
        G = day_start + g
        gl = G - LAG_STEPS
        if gl >= 0:
            imb_obs = self.imb[gl]
            spread_obs = self.imb[gl] - self.dam[gl]
            idp_spread_obs = self.idp[gl] - self.dam[gl]
            pverr_obs = self.pv_act[gl] - self.pv_fc[gl]
            lo = max(0, gl - TRAIL)
            imb_trail = float(np.mean(self.imb[lo:gl])) if gl > lo else imb_obs
        else:
            imb_obs = spread_obs = idp_spread_obs = pverr_obs = imb_trail = 0.0
        return imb_obs, spread_obs, idp_spread_obs, pverr_obs, imb_trail

    def _block_features(self, day_start, g, t_end):
        """Feature matrix for delivery steps t in [g, t_end) anchored at gate g."""
        imb_obs, spread_obs, idp_spread_obs, pverr_obs, imb_trail = self._anchors(day_start, g)
        ts_local = np.arange(g, t_end)
        G_t = day_start + ts_local
        tod = self.tod[G_t]
        dow = self.dow[G_t]
        mon = self.month[G_t]
        n = len(ts_local)
        X = np.column_stack([
            self.dam[G_t], self.cup[G_t], self.cdn[G_t],
            self.pv_fc[G_t], self.wind_f[G_t], self.ghi_f[G_t],
            np.sin(2 * np.pi * tod / 24.0), np.cos(2 * np.pi * tod / 24.0),
            np.sin(2 * np.pi * dow / 7.0), np.cos(2 * np.pi * dow / 7.0),
            np.sin(2 * np.pi * mon / 12.0), np.cos(2 * np.pi * mon / 12.0),
            np.full(n, imb_obs), np.full(n, spread_obs),
            np.full(n, idp_spread_obs), np.full(n, pverr_obs),
            np.full(n, imb_trail),
            (ts_local - g).astype(float),
        ])
        return X, G_t

    # ---- training ------------------------------------------------------------
    def build_samples(self, days, day_start_fn):
        """Gate-anchored (X, y) over the whole dispatch horizon for the given days."""
        Xs, ys = [], []
        gates = [g for g in GATE_STEPS if g < self.L]
        for d in days:
            ds = int(day_start_fn(d))
            for ig, g in enumerate(gates):
                nxt = gates[ig + 1] if ig + 1 < len(gates) else self.L
                X, G_t = self._block_features(ds, g, nxt)
                Xs.append(X)
                ys.append(self.imb[G_t])
        return np.vstack(Xs), np.concatenate(ys)

    def fit(self, train_days, day_start_fn):
        X, y = self.build_samples(train_days, day_start_fn)
        self.model = HistGradientBoostingRegressor(
            loss="absolute_error",         # robust to the heavy imbalance-price tail
            max_iter=400, learning_rate=0.05, max_depth=4,
            min_samples_leaf=60, l2_regularization=1.0,
            early_stopping=False, random_state=0,
        )
        self.model.fit(X, y)
        self._train_shape = X.shape
        return self

    # ---- prediction for dispatch --------------------------------------------
    def predict_block(self, day_start, g):
        """Forecast imbalance price for delivery steps [g, L) anchored at gate g.
        Returns a price_hat vector of length (L - g) for the receding-horizon LP."""
        X, _ = self._block_features(day_start, g, self.L)
        return self.model.predict(X)
