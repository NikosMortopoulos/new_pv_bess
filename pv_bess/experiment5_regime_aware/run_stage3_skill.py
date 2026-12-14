"""Stage 3: forecasting-only evaluation of the Stage 2 information set.

Frozen chronological holdout, not rolling retraining. No dispatch LP or RL.
The default label delays are assumptions, not measured historical vintages.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import kendalltau
from sklearn.ensemble import HistGradientBoostingRegressor, HistGradientBoostingClassifier
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import confusion_matrix, log_loss
try:
    from sklearn.frozen import FrozenEstimator
except ImportError:
    FrozenEstimator = None

from features_stage2 import VintageFeatureSpace
from features_stage1 import STEP_MIN

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
CLASSES = ("low_SI", "mid_SI", "high_SI")
CADENCES = {"coarse": 32, "hourly": 4, "native": 1}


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


def build_matrix(fs, days, day_start_fn, step):
    """Exactly one feature row per delivery slot, from its actual block gate."""
    if step <= 0 or int(step) != step:
        raise ValueError("Cadence must be a positive integer number of slots")
    X, ix = [], []
    for day in days:
        start = int(day_start_fn(day))
        for g in range(0, fs.L, int(step)):
            x, idx = fs.block_features(start, g, min(g + int(step), fs.L))
            X.append(x)
            ix.append(idx)
    if not X:
        raise ValueError("No eligible days for this split")
    return np.vstack(X), np.concatenate(ix)


def price_metrics(y, pred, mask):
    y, pred = np.asarray(y)[mask], np.asarray(pred)[mask]
    if not len(y) or not np.isfinite(pred).all():
        raise ValueError("Price evaluation requires nonempty common finite support")
    sst = np.sum((y - y.mean()) ** 2)
    tau = kendalltau(y, pred).statistic
    return {
        "n": int(len(y)),
        "MAE": float(np.mean(np.abs(y - pred))),
        "RMSE": float(np.sqrt(np.mean((y - pred) ** 2))),
        "R2": float(1 - np.sum((y - pred) ** 2) / sst) if sst > 0 else None,
        "KendallTau": float(tau) if np.isfinite(tau) else None,
    }


def label_si(si, thresholds):
    si = np.asarray(si, float)
    return np.where(np.isfinite(si), np.searchsorted(thresholds, si, side="right"), -1)


def regime_metrics(y, proba):
    proba = np.asarray(proba, float)
    pred = proba.argmax(axis=1)
    onehot = np.eye(3)[y]
    return {
        "n": int(len(y)),
        "accuracy": float(np.mean(pred == y)),
        "Brier_multiclass": float(np.mean(np.sum((proba - onehot) ** 2, axis=1))),
        "log_loss": float(log_loss(y, proba, labels=[0, 1, 2])),
        "confusion_rows_true": confusion_matrix(y, pred, labels=[0, 1, 2]).tolist(),
    }


def evaluate(fs, train, valid, test, day_start_fn, step, max_iter=500):
    Xtr, itr = build_matrix(fs, train, day_start_fn, step)
    Xva, iva = build_matrix(fs, valid, day_start_fn, step)
    Xte, ite = build_matrix(fs, test, day_start_fn, step)
    jdam = fs.feat_names.index("dam_t")
    ytr, yte = fs.imb[itr], fs.imb[ite]
    dtr, dte = Xtr[:, jdam], Xte[:, jdam]
    mt = np.isfinite(ytr) & np.isfinite(dtr)
    me = np.isfinite(yte) & np.isfinite(dte)
    if not mt.any() or not me.any():
        raise ValueError("No common finite price/DAM support")
    args = dict(max_iter=max_iter, learning_rate=.05, max_depth=5,
                min_samples_leaf=60, l2_regularization=1.,
                early_stopping=False, random_state=0)
    median = HistGradientBoostingRegressor(loss="absolute_error", **args)
    mean_spread = HistGradientBoostingRegressor(loss="squared_error", **args)
    median.fit(Xtr[mt], ytr[mt])
    mean_spread.fit(Xtr[mt], ytr[mt] - dtr[mt])

    # Slot-of-day climatology learned only from the training split, using
    # local delivery time. Missing slots fall back to the training mean.
    ts = pd.DatetimeIndex(fs.env._ts)
    slots = np.asarray(ts.hour * 4 + ts.minute // 15)
    spreads = ytr[mt] - dtr[mt]
    climatology = np.full(96, spreads.mean())
    for slot in range(96):
        sel = slots[itr[mt]] == slot
        if sel.any():
            climatology[slot] = spreads[sel].mean()

    si_tr = fs.SI[itr]
    finite = np.isfinite(si_tr)
    thresholds = np.quantile(si_tr[finite], [1/3, 2/3])
    if not thresholds[0] < thresholds[1]:
        raise ValueError("SI tercile boundaries are not distinct")
    rtr = label_si(si_tr, thresholds)
    rva = label_si(fs.SI[iva], thresholds)
    rte = label_si(fs.SI[ite], thresholds)
    for labels, name in ((rtr, "training"), (rva, "calibration")):
        if set(labels[labels >= 0]) != {0, 1, 2}:
            raise ValueError(f"{name} split must contain all three SI classes")
    clf = HistGradientBoostingClassifier(**args)
    clf.fit(Xtr[rtr >= 0], rtr[rtr >= 0])
    if FrozenEstimator is not None:
        calibrated = CalibratedClassifierCV(FrozenEstimator(clf), method="isotonic")
    else:
        calibrated = CalibratedClassifierCV(clf, method="isotonic", cv="prefit")
    calibrated.fit(Xva[rva >= 0], rva[rva >= 0])
    if list(calibrated.classes_) != [0, 1, 2]:
        raise ValueError("Unexpected calibrated class order")
    proba = calibrated.predict_proba(Xte)
    delta = np.array([(ytr[mt & (rtr == r)] - dtr[mt & (rtr == r)]).mean()
                      for r in range(3)])
    if not np.isfinite(delta).all():
        raise ValueError("A regime has no finite training price/spread labels")
    prior = np.bincount(rtr[rtr >= 0], minlength=3).astype(float)
    prior /= prior.sum()
    mr = rte >= 0
    predictions = {
        "DAM": dte,
        "DAM_slot_spread_climatology": dte + climatology[slots[ite]],
        "absolute_price_median": median.predict(Xte),
        "DAM_conditional_mean_spread": dte + mean_spread.predict(Xte),
        "DAM_regime_EV": dte + proba @ delta,
    }
    return {
        "step_slots": int(step),
        "rows": {"train": len(itr), "calibration": len(iva), "test": len(ite)},
        "price_common_support": int(me.sum()),
        "feature_finite_fraction": {
            name: {"train": float(np.isfinite(Xtr[:, i]).mean()),
                   "calibration": float(np.isfinite(Xva[:, i]).mean()),
                   "test": float(np.isfinite(Xte[:, i]).mean())}
            for i, name in enumerate(fs.feat_names)
        },
        "price": {name: price_metrics(yte, pred, me) for name, pred in predictions.items()},
        "SI_thresholds": thresholds.tolist(),
        "SI_classes": list(CLASSES),
        "conditional_mean_spreads": delta.tolist(),
        "regime": {
            "calibrated": regime_metrics(rte[mr], proba[mr]),
            "train_prior": regime_metrics(rte[mr], np.tile(prior, (int(mr.sum()), 1))),
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cadence", choices=["all", *CADENCES], default="all")
    parser.add_argument("--xlsx", type=Path, default=ROOT / "data/manakidis/System_Imbalance_Forecasting_Sensitivity_Analysis_Data_2025.xlsx")
    parser.add_argument("--national-delay-min", type=float, default=120.)
    parser.add_argument("--price-label-delay-days", type=float, default=14.)
    parser.add_argument("--si-label-delay-min", type=float, default=120.)
    parser.add_argument("--output", type=Path, default=ROOT / "outputs/exp5_stage2_skill.json")
    args = parser.parse_args()
    from pv_bess_gym.benchmark.tasks import make_task_env, load_protocol, split_days
    proto = load_protocol()
    env = make_task_env("T1-Nominal", protocol=proto)
    fs = VintageFeatureSpace(env, env.episode_len, args.xlsx,
                             national_publication_min=args.national_delay_min)
    start = env.day_start_index
    train0 = sorted(split_days(env, "train", proto))
    valid0 = sorted(split_days(env, "validation", proto))
    test = sorted(split_days(env, "test", proto))
    if not train0 or not valid0 or not test:
        raise ValueError("Protocol must provide all three chronological splits")
    if not max(train0) < min(valid0) <= max(valid0) < min(test):
        raise ValueError("Expected strictly chronological disjoint splits")
    fit_at = fs.decision_time(start(valid0[0]), 0)
    freeze_at = fs.decision_time(start(test[0]), 0)
    if not np.isfinite(args.price_label_delay_days) or args.price_label_delay_days < 0:
        raise ValueError("Price-label delay must be finite and nonnegative")
    if not np.isfinite(args.si_label_delay_min) or args.si_label_delay_min < 0:
        raise ValueError("SI-label delay must be finite and nonnegative")
    train = eligible_days(fs, train0, start, fit_at,
                          max(args.price_label_delay_days * 1440, args.si_label_delay_min))
    valid = eligible_days(fs, valid0, start, freeze_at, args.si_label_delay_min)
    out = {
        "method": "Stage 2 conservative archive-vintage approximation; frozen chronological holdout",
        "model_fit_at": fit_at.isoformat(),
        "calibration_freeze_at": freeze_at.isoformat(),
        "assumptions": {
            "forecast_horizon_min": fs.horizon_min,
            "national_publication_min_after_interval_end": args.national_delay_min,
            "settled_price_label_delay_days_after_interval_end": args.price_label_delay_days,
            "preliminary_SI_label_delay_min_after_interval_end": args.si_label_delay_min,
            "workbook_forward_forecasts": "excluded without verified metadata",
            "historical_revisions": "not reconstructed",
        },
        "split_days": {"train_before_purge": len(train0), "train": len(train),
                       "calibration_before_purge": len(valid0), "calibration": len(valid),
                       "test": len(test)},
        "feature_names": fs.feat_names,
        "cadences": {},
    }
    print("Days:", out["split_days"], flush=True)
    for name, step in CADENCES.items():
        if args.cadence not in ("all", name):
            continue
        result = evaluate(fs, train, valid, test, start, step)
        out["cadences"][name] = result
        print(f"\n{name}: common price support={result['price_common_support']}", flush=True)
        for key, metrics in result["price"].items():
            print(f"  {key:30s} MAE={metrics['MAE']:.2f} tau={metrics['KendallTau']}", flush=True)
        for key, metrics in result["regime"].items():
            print(f"  regime {key}: accuracy={metrics['accuracy']:.3f} Brier={metrics['Brier_multiclass']:.3f}", flush=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(out, indent=2, allow_nan=False), encoding="utf-8")
    print(f"Saved {args.output}", flush=True)


if __name__ == "__main__":
    main()
