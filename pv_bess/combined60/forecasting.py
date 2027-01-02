"""Causal monthly classifier training, calibration and per-day forecast cache.
Extracted from Exp20 and its original shared forecasting modules.
"""
from __future__ import annotations
import datetime as dt
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.calibration import CalibratedClassifierCV
try:
    from sklearn.frozen import FrozenEstimator
except ImportError:
    FrozenEstimator = None
from .forecast_features import STEP_MIN, VintageFeatureSpace
from .safety import SyntheticPolicy, fit_training_spreads

TRAIN_MONTHS=(1,2,3,4,6,7,9,10)


HOLDOUT_MONTHS=(5,8,11,12)

FROZEN_WEIGHT = .75

GATE_STEP = 2


FORECAST_STEPS = 32


CASES = {"A": 8, "B": 16, "C": 24, "D": 32, "E": None}


TAU_H = 2.0

def eligible_days(fs, days, day_start_fn, cutoff, publication_delay_minutes):
    """Retain complete days whose final label is assumed published by cutoff."""
    if not np.isfinite(publication_delay_minutes) or publication_delay_minutes < 0:
        raise ValueError("Invalid label publication delay")
    ts = pd.DatetimeIndex(fs.env._ts)
    if ts.tz is None or pd.Timestamp(cutoff).tz is None:
        raise ValueError("Publication cutoff and delivery timestamps must be timezone-aware")
    delay = pd.Timedelta(minutes=STEP_MIN + publication_delay_minutes)
    return [d for d in days
            if ts[int(day_start_fn(d)) + fs.L - 1] + delay <= cutoff]


def label_si(si, thresholds):
    si = np.asarray(si, float)
    return np.where(np.isfinite(si), np.searchsorted(thresholds, si, side="right"), -1)

def lookahead_matrix(fs, days, start, step):
    """Train on overlapping multi-horizon forecasts at actual 30-min gates."""
    if step != GATE_STEP:
        raise ValueError("Unexpected cadence")
    blocks, indices = [], []
    for day in days:
        s = start(day)
        for g in range(0,fs.L,step):
            X, ix = fs.block_features(s,g,min(g+FORECAST_STEPS,fs.L))
            blocks.append(X)
            indices.append(ix)
    if not blocks:
        raise ValueError("Empty training/calibration split")
    return np.vstack(blocks), np.concatenate(indices)


def signal(dam, forecast_spread, case, informed, dt=.25):
    """Use only the trained forecast lead range; beyond it use DAM."""
    dam = np.asarray(dam,float)
    spread = np.asarray(forecast_spread,float)
    if dam.ndim != 1 or spread.ndim != 1 or len(spread) > min(len(dam),FORECAST_STEPS):
        raise ValueError("Invalid price shapes")
    if not np.isfinite(dam).all() or not np.isfinite(spread).all():
        raise ValueError("Nonfinite price signal")
    out = dam.copy()
    if informed:
        w = FROZEN_WEIGHT
        if case == "E":
            w = w*np.exp(-np.arange(len(spread))*dt/TAU_H)
        out[:len(spread)] += w*spread
    return out


def fit_lookahead_regime(fs, train, calibration, start):
    X, ix = lookahead_matrix(fs, train, start, GATE_STEP)
    V, iv = lookahead_matrix(fs, calibration, start, GATE_STEP)
    si = fs.SI[ix]
    unique = np.unique(ix, return_index=True)[1]
    si_unique = si[unique]
    thresholds = np.quantile(si_unique[np.isfinite(si_unique)], [1/3, 2/3])
    if not thresholds[0] < thresholds[1]:
        raise ValueError("SI thresholds are not distinct")
    y, yv = label_si(si, thresholds), label_si(fs.SI[iv], thresholds)
    if set(y[y>=0]) != {0,1,2} or set(yv[yv>=0]) != {0,1,2}:
        raise ValueError("All three SI categories required")
    base = HistGradientBoostingClassifier(max_iter=500, learning_rate=.05,
        max_depth=5, min_samples_leaf=60, l2_regularization=1.,
        early_stopping=False, random_state=0)
    base.fit(X[y>=0], y[y>=0])
    clf = (CalibratedClassifierCV(FrozenEstimator(base), method="isotonic")
           if FrozenEstimator is not None else
           CalibratedClassifierCV(base, method="isotonic", cv="prefit"))
    clf.fit(V[yv>=0], yv[yv>=0])
    if list(clf.classes_) != [0,1,2]:
        raise ValueError("Unexpected class order")
    dam = X[:,fs.feat_names.index("dam_t")]
    spread = fs.imb[ix]-dam
    spread_unique, y_unique = spread[unique], y[unique]
    delta = np.array([spread_unique[(y_unique==r)&np.isfinite(spread_unique)].mean() for r in range(3)])
    if not np.isfinite(delta).all():
        raise ValueError("Missing regime spread training support")
    return clf, delta

def cache_day(fs,clf,delta,env,day,regime_trace=None):
    s=env.day_start_index(day); cache={}
    for t in range(0,fs.L,2):
        X,_=fs.block_features(s,t,fs.L)
        dam=X[:,fs.feat_names.index("dam_t")]
        probs=clf.predict_proba(X[:FORECAST_STEPS])
        spread=probs@delta
        if regime_trace is not None: regime_trace[(s,t)]=probs.copy()
        if not np.isfinite(dam).all(): raise RuntimeError("Invalid visible DAM")
        cache[(s,t)]=(dam,spread)
    return cache

def month_bank(env, fs, rows, all_rows):
    """Seasonal split, causal forecast fit. No held-out months or dev days
    enter the forecast training/calibration pool. Skip cold starts explicitly:
    a strict-only fallback would be a different teacher."""
    month = rows[0]["month"]
    days = sorted({r["day"] for r in rows})
    dev = {r["day"] for r in all_rows if r["split"] == "development"}
    dates = [dt.date.fromisoformat(str(env.day_date(d))) for d in range(env.num_days)]
    pool = [d for d, date in enumerate(dates) if date.year == 2025
            and date.month in TRAIN_MONTHS and date.month != month and d not in dev]
    cut = fs.decision_time(env.day_start_index(days[0]), 0)
    available = eligible_days(fs, pool, env.day_start_index, cut, 120)
    cal = available[-14:]
    train = eligible_days(fs, available[:-14], env.day_start_index,
                           fs.decision_time(env.day_start_index(cal[0]), 0),
                           14*1440) if cal else []
    meta = dict(train_dates=[str(env.day_date(d)) for d in train],
                calibration_dates=[str(env.day_date(d)) for d in cal],
                cutoff=str(cut), mode="combined")
    if len(train) < 7 or len(cal) < 7:
        return None, dict(meta, mode="skipped", reason="insufficient causal forecast history")
    try:
        clf, delta = fit_lookahead_regime(fs, train, cal, env.day_start_index)
        policy = SyntheticPolicy(tuple(fit_training_spreads(fs, train, env.day_start_index)),
                                 epsilon=5., alpha=.10, beta=.025, confidence=.95)
    except ValueError as exc:
        return None, dict(meta, mode="skipped", reason=str(exc))
    ix = np.concatenate([np.arange(env.day_start_index(d), env.day_start_index(d)+fs.L)
                         for d in train])
    bat, grid = env.plant.battery, env.plant.grid
    value = float(np.nanmedian(fs.dam[ix])*bat.eta_nom*(1-grid.loss_frac)/1000)
    if not np.isfinite(value):
        raise RuntimeError("Nonfinite terminal baseline")
    meta.update(value_eur_kwh=value, regime_spreads_eur_mwh=delta.tolist())
    return (clf, delta, policy, value), meta

class Bank:
    def __init__(self,env,fs,manifest):
        self.env,self.fs,self.m=env,fs,manifest;self.banks={};self.caches={}
    def day(self,day):
        month=dt.date.fromisoformat(str(self.env.day_date(day))).month
        if month not in self.banks:
            rows=self.m["settings"]["rows"];group=[r for r in rows if r["month"]==month]
            bank,meta=month_bank(self.env,self.fs,group,rows)
            original=self.m["fit"][str(month)]
            if bank is None or any(meta[k]!=original[k] for k in ("train_dates","calibration_dates","cutoff","mode")):
                raise RuntimeError("Forecast vintage differs from Exp20")
            np.testing.assert_allclose(meta["regime_spreads_eur_mwh"],original["regime_spreads_eur_mwh"],atol=1e-6,rtol=1e-7)
            self.banks[month]=bank
        clf,delta,policy,value=self.banks[month]
        # Newly selected training dates must lie at or after the monthly fit cutoff.
        cutoff=pd.Timestamp(self.m["fit"][str(month)]["cutoff"])
        if self.fs.decision_time(self.env.day_start_index(day),0)<cutoff:
            raise RuntimeError("Training day precedes causal fit cutoff")
        if day not in self.caches:
            probs={};cache=cache_day(self.fs,clf,delta,self.env,day,regime_trace=probs)
            self.caches[day]=(cache,probs)
        return (*self.caches[day],policy,value)
