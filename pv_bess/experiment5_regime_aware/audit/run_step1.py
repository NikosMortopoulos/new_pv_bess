"""Audit #1 - feature publication-latency re-run.

Baseline (all 40 features) vs two conservative drop-sets:
  drop_A  = {a_imb, a_spread, a_imbtrail}  -- anchors derived from the SETTLED imbalance
            price pi_IMB, whose true publication is the settlement timeframe (>> 75 min),
            not an intra-day provisional. These are autoregressive lags of the TARGET.
  drop_B  = drop_A + {a_SI, a_actUp, a_actDn, a_load, a_solar, a_wind}  -- drop ALL
            realised/balancing anchors, keeping only DA-forecast/calendar + own-plant
            PV error + intraday-price spread + 24h SI lag ("forecast-only" extreme).

Reports gate-anchored and native-T70 point-forecast skill (MAE/R2/Kendall tau) and the
regime classifier test accuracy for each configuration. Writes step1_skill.json.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
from scipy.stats import kendalltau

import audit_lib as A
from features import GATE_STEPS
from regime_classifier import label_from_SI

HERE = Path(__file__).resolve().parent
DROP_A = ["a_imb", "a_spread", "a_imbtrail"]
DROP_B = DROP_A + ["a_SI", "a_actUp", "a_actDn", "a_load", "a_solar", "a_wind"]


def metrics(y, yh):
    y = np.asarray(y, float); yh = np.asarray(yh, float)
    m = np.isfinite(y) & np.isfinite(yh); y, yh = y[m], yh[m]
    mae = float(np.mean(np.abs(y - yh)))
    ssr = float(np.sum((y - yh) ** 2)); sst = float(np.sum((y - y.mean()) ** 2))
    r2 = 1.0 - ssr / sst if sst > 0 else float("nan")
    tau = float(kendalltau(y, yh).statistic)
    return {"MAE": round(mae, 3), "R2": round(r2, 4), "KendallTau": round(tau, 4)}


def skill_for(ctx, label):
    fs, pf, rm, test, env = ctx["fs"], ctx["pf"], ctx["rm"], ctx["test"], ctx["env"]
    # gate-anchored (what the block dispatch sees)
    Xte, yte, Gte = fs.build_samples(test, env.day_start_index, target="price")
    dam_te = fs.dam[Gte]
    pred_gate = pf.model.predict(Xte)
    # native T-70 per-step (lead 0): batch all rows then predict once
    rows, ys, ds = [], [], []
    for d in test:
        s = env.day_start_index(d)
        for t in range(fs.L):
            X, Gt = fs.block_features(s, t, t + 1)
            rows.append(X[0]); ys.append(fs.imb[Gt[0]]); ds.append(fs.dam[Gt[0]])
    ps = pf.model.predict(np.array(rows))
    ys = np.array(ys); ds = np.array(ds)
    # regime accuracy on test
    ycls = label_from_SI(fs.SI[Gte], rm.thr_lo, rm.thr_hi)
    mk = ycls >= 0
    yhat = rm.predict_proba_X(Xte[mk]).argmax(1)
    acc = float(np.mean(yhat == ycls[mk]))
    return {
        "label": label,
        "n_features": len(fs.feat_names),
        "dropped": getattr(fs, "_dropped_names", []),
        "gate_anchored": {"point": metrics(yte, pred_gate), "DAM": metrics(yte, dam_te)},
        "native_T70": {"point": metrics(ys, ps), "DAM": metrics(ys, ds)},
        "regime_accuracy": round(acc, 4),
    }


def main():
    t0 = time.time()
    out = {}
    for label, drop in [("baseline_40feat", None), ("drop_A_settled_price", DROP_A),
                        ("drop_B_all_realised", DROP_B)]:
        ctx = A.setup(drop_features=drop, verbose=True)
        out[label] = skill_for(ctx, label)
        s = out[label]
        print(f"[{label}] native_T70 point={s['native_T70']['point']} DAM={s['native_T70']['DAM']} "
              f"| gate point tau={s['gate_anchored']['point']['KendallTau']} "
              f"| regime_acc={s['regime_accuracy']}  [{time.time()-t0:.1f}s]", flush=True)
    (HERE / "step1_skill.json").write_text(json.dumps(out, indent=2))
    print("wrote step1_skill.json", flush=True)
    return out


if __name__ == "__main__":
    main()
