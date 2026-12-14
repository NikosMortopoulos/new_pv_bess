"""Regime classifier + conditional price distributions (deliverables B1, B2).

B1: a calibrated 3-class classifier of the contemporaneous system-imbalance regime
    at delivery step t:
       LONG    = system long  (SI low  -> price low),   bottom SI tercile
       NEUTRAL = middle tercile
       SHORT   = system short (SI high -> price high),   top SI tercile
    Thresholds are the TRAIN-set terciles of the system-imbalance signal SI (brief
    allows terciles; chosen for balanced classes and documented).  Because
    corr(SI, pi_IMB) > 0 in this dataset, the top SI tercile is the high-price
    (system-short) regime.  Base model HistGradientBoostingClassifier; probabilities
    are calibrated with isotonic regression fitted on the Aug-Sep VALIDATION slice
    (held out between TRAIN and TEST).

B2: per-regime conditional distribution of pi_IMB and of the spread (pi_IMB - DAM)
    on TRAIN (mean, std, q10/q50/q90).  The spread means Delta_r drive the
    controller's price scenarios.
"""
from __future__ import annotations

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.calibration import CalibratedClassifierCV
try:
    from sklearn.frozen import FrozenEstimator   # sklearn >= 1.6 replaces cv="prefit"
    _HAS_FROZEN = True
except Exception:                                 # pragma: no cover
    _HAS_FROZEN = False

from features import FeatureSpace

CLASSES = ["LONG", "NEUTRAL", "SHORT"]   # index 0,1,2 ; ordered low->high price


def label_from_SI(si, thr_lo, thr_hi):
    """Map SI values to class indices 0=LONG,1=NEUTRAL,2=SHORT (NaN -> -1)."""
    out = np.full(len(si), -1, int)
    good = ~np.isnan(si)
    out[good & (si <= thr_lo)] = 0
    out[good & (si > thr_lo) & (si < thr_hi)] = 1
    out[good & (si >= thr_hi)] = 2
    return out


class RegimeModel:
    def __init__(self, fs: FeatureSpace):
        self.fs = fs
        self.L = fs.L
        self.thr_lo = None
        self.thr_hi = None
        self.clf = None            # calibrated classifier
        self.cond = {}             # per-regime conditional price stats
        self.delta = {}            # per-regime mean spread (pi_IMB - DAM)

    # ---- fit thresholds + base model + conditional distributions ---- #
    def fit(self, train_days, valid_days, day_start_fn):
        Xtr, _, Gtr = self.fs.build_samples(train_days, day_start_fn, target="price")
        si_tr = self.fs.SI[Gtr]
        good = ~np.isnan(si_tr)
        self.thr_lo, self.thr_hi = np.quantile(si_tr[good], [1/3, 2/3])
        ytr = label_from_SI(si_tr, self.thr_lo, self.thr_hi)
        mtr = ytr >= 0

        base = HistGradientBoostingClassifier(
            max_iter=500, learning_rate=0.05, max_depth=5,
            min_samples_leaf=60, l2_regularization=1.0,
            early_stopping=False, random_state=0,
        )
        base.fit(Xtr[mtr], ytr[mtr])

        # isotonic calibration on the Aug-Sep validation slice (prefit base)
        Xva, _, Gva = self.fs.build_samples(valid_days, day_start_fn, target="price")
        yva = label_from_SI(self.fs.SI[Gva], self.thr_lo, self.thr_hi)
        mva = yva >= 0
        if _HAS_FROZEN:
            self.clf = CalibratedClassifierCV(FrozenEstimator(base), method="isotonic")
        else:                                        # pragma: no cover
            self.clf = CalibratedClassifierCV(base, method="isotonic", cv="prefit")
        self.clf.fit(Xva[mva], yva[mva])
        self.classes_ = list(base.classes_)

        # ---- B2: per-regime conditional pi_IMB distribution on TRAIN ---- #
        price_tr = self.fs.imb[Gtr]
        dam_tr = self.fs.dam[Gtr]
        spread_tr = price_tr - dam_tr
        for r, name in enumerate(CLASSES):
            sel = (ytr == r)
            pr = price_tr[sel]
            sp = spread_tr[sel]
            self.cond[name] = {
                "n": int(sel.sum()),
                "share": float(sel.mean()),
                "price_mean": float(np.mean(pr)), "price_std": float(np.std(pr)),
                "price_q10": float(np.quantile(pr, .10)),
                "price_q50": float(np.quantile(pr, .50)),
                "price_q90": float(np.quantile(pr, .90)),
                "spread_mean": float(np.mean(sp)), "spread_std": float(np.std(sp)),
                "spread_q10": float(np.quantile(sp, .10)),
                "spread_q50": float(np.quantile(sp, .50)),
                "spread_q90": float(np.quantile(sp, .90)),
            }
            self.delta[name] = float(np.mean(sp))
        return self

    def _reorder(self, proba):
        """Return probabilities in canonical [LONG,NEUTRAL,SHORT] column order."""
        order = [self.classes_.index(i) for i in (0, 1, 2)]
        return proba[:, order]

    def predict_proba_block(self, day_start, g):
        """Calibrated class probabilities for delivery steps [g, L); shape (H,3)."""
        X, _ = self.fs.block_features(day_start, g, self.L)
        return self._reorder(self.clf.predict_proba(X))

    def predict_proba_X(self, X):
        return self._reorder(self.clf.predict_proba(X))
