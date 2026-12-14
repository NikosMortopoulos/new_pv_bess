"""Approach A: profit-tuned static regime forecast blending and frozen evaluation.

A controlled perfect-PV, fixed-reserve diagnostic, not deployable dispatch.
Uses the Stage 2 feature contract and exact directional MILP for the
simplified plant. Default run uses development only. --frozen-test evaluates
three prespecified weights without any test-period selection.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cvxpy as cp
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.calibration import CalibratedClassifierCV

from features_stage2 import VintageFeatureSpace
from run_stage3_skill import build_matrix, eligible_days, label_si, FrozenEstimator

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
WEIGHTS = (0., .25, .5, .75, 1., 1.25, 1.5)
GATE_STEP = 32
# Frozen after the development run reported 2026-12-14. Never select on test.
FROZEN_WEIGHT = .75
TEST_WEIGHTS = (0., FROZEN_WEIGHT, 1.)


def paired_block_ci(delta, block, n_boot=10000, seed=0):
    """Circular block bootstrap over ordered matched episode differences."""
    x = np.asarray(delta, float)
    if x.ndim != 1 or not np.isfinite(x).all() or not 1 <= block <= len(x):
        raise ValueError("Invalid daily differences or block length")
    rng = np.random.default_rng(seed)
    starts = rng.integers(0, len(x), size=(n_boot, int(np.ceil(len(x)/block))))
    idx = ((starts[..., None] + np.arange(block)) % len(x)).reshape(n_boot, -1)[:, :len(x)]
    return np.quantile(x[idx].mean(axis=1), [.025, .975]).tolist()


def blend(dam, forecast, weight):
    dam, forecast = np.asarray(dam, float), np.asarray(forecast, float)
    if dam.shape != forecast.shape or not np.isfinite(dam).all() or not np.isfinite(forecast).all():
        raise ValueError("Blend inputs must align and be finite")
    if not np.isfinite(weight) or weight < 0:
        raise ValueError("Weight must be finite and nonnegative")
    return dam + weight * (forecast - dam)


def interval_average(price, sizes):
    """Match the legacy harness's net-volume-before-pricing settlement."""
    out = np.asarray(price, float).copy()
    sizes = np.asarray(sizes)
    if out.ndim != 1 or sizes.shape != out.shape:
        raise ValueError("Price and settlement clock must align")
    t = 0
    while t < len(out):
        n = int(sizes[t])
        if n < 1 or t + n > len(out) or not np.all(sizes[t:t+n] == n):
            raise ValueError("Incomplete or inconsistent settlement interval")
        out[t:t+n] = out[t:t+n].mean()
        t += n
    return out


def dispatch(p, pv, price, e0, terminal, cu, cd):
    """Exact directional MILP, fixed reserve bands, matched terminal energy.

    Retains legacy constant efficiency and reserve energy buffers; adds PCC
    reserve headroom. No activated reserve, auxiliaries, taper or degradation.
    Returns physical meter and full planned energy path. Failure is explicit.
    """
    pv, price = np.asarray(pv, float), np.asarray(price, float)
    n = len(pv)
    if n == 0 or price.shape != (n,) or not np.isfinite(pv).all() or not np.isfinite(price).all() or np.any(pv < 0):
        raise ValueError("Invalid dispatch arrays")
    if not np.isfinite([e0, terminal, cu, cd]).all() or min(cu, cd) < 0:
        raise ValueError("Invalid fixed reserve or energy")
    dt, eta, sd, P = (p[k] for k in ("dt", "eta", "sd", "P"))
    emin, emax = p["e_min"], p["e_max"]
    xd, xc, ex, im, curt = (cp.Variable(n, nonneg=True) for _ in range(5))
    zb, zg = cp.Variable(n, boolean=True), cp.Variable(n, boolean=True)
    energy = cp.Variable(n + 1)
    net = pv + xd - xc - curt
    meter = (1-p["loss"])*ex - (1+p["loss"])*im
    con = [
        energy[0] == e0, energy[-1] == terminal,
        energy >= emin, energy <= emax,
        energy[1:] == sd*(energy[:-1] - dt/eta*xd + dt*eta*xc),
        xd <= P*zb, xc <= P*(1-zb),
        ex <= p["cap_exp"]*zg, im <= p["cap_imp"]*(1-zg),
        curt <= pv, ex-im == net,
        xd+cu <= P, xc+cd <= P,
        net+cu <= p["cap_exp"], net-cd >= -p["cap_imp"],
        energy[:-1] >= emin+p["buffer"]+p["sustain_h"]/eta*cu,
        energy[:-1] <= emax-p["buffer"]-p["sustain_h"]*eta*cd,
    ]
    problem = cp.Problem(cp.Maximize(dt/1000 * (price @ meter)), con)
    problem.solve(solver="HIGHS")
    if problem.status != cp.OPTIMAL:
        raise RuntimeError(f"Dispatch status {problem.status}; no fallback scored")
    d,c,x,i,v,e,m = [np.asarray(z.value, float) for z in (xd,xc,ex,im,curt,energy,meter)]
    q = d-c
    replay = np.empty(n+1); replay[0] = e0
    for t in range(n):
        replay[t+1] = sd*(replay[t]-dt/eta*max(q[t],0)+dt*eta*max(-q[t],0))
    tol = 1e-4
    if (not all(np.isfinite(a).all() for a in (d,c,x,i,v,e,m))
            or np.any(np.minimum(d,c)>tol) or np.any(np.minimum(x,i)>tol)
            or np.max(np.abs(replay-e))>tol
            or any(np.max(np.asarray(cn.violation()))>tol for cn in con)):
        raise RuntimeError("Physical feasibility/replay check failed")
    return m, replay, float(dt*np.sum(d+c)), q


def fit_regime(fs, train, calibration, start):
    X, ix = build_matrix(fs, train, start, GATE_STEP)
    V, iv = build_matrix(fs, calibration, start, GATE_STEP)
    si = fs.SI[ix]
    thresholds = np.quantile(si[np.isfinite(si)], [1/3, 2/3])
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
    delta = np.array([spread[(y==r)&np.isfinite(spread)].mean() for r in range(3)])
    if not np.isfinite(delta).all():
        raise ValueError("Missing regime spread training support")
    return clf, delta


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--smoke", action="store_true", help="First two eligible development days only")
    mode.add_argument("--frozen-test", action="store_true", help="Evaluate only fixed weights 0, .75, 1 on Oct-Dec; never retune")
    parser.add_argument("--xlsx", type=Path, default=ROOT/"data/manakidis/System_Imbalance_Forecasting_Sensitivity_Analysis_Data_2025.xlsx")
    args = parser.parse_args()
    from pv_bess_gym.benchmark.tasks import make_task_env, load_protocol, split_days
    sys.path.insert(0,str(ROOT/"experiment4_info_flex_factorial"))
    import harness as H
    proto = load_protocol()
    env = make_task_env("T1-Nominal",protocol=proto)
    fs = VintageFeatureSpace(env,env.episode_len,args.xlsx)
    start = env.day_start_index
    train0 = sorted(split_days(env,"train",proto))
    dev0 = sorted(split_days(env,"validation",proto))
    # July (excluding protocol-held-out days) is calibration; Aug-Sep
    # development is not used in training or calibration.
    july = [d for d in train0 if env._ts[start(d)].month == 7]
    earlier = [d for d in train0 if env._ts[start(d)].month < 7]
    if not july or not earlier or not dev0:
        raise ValueError("Expected Jan-Jun, July and Aug-Sep splits")
    cutoff_fit = fs.decision_time(start(july[0]),0)
    cutoff_cal = fs.decision_time(start(dev0[0]),0)
    # Use the known calendar boundary rather than any test outcomes.
    import pandas as pd
    cutoff_select = pd.Timestamp("2025-10-01",tz=env._ts.tz) - pd.Timedelta(minutes=fs.horizon_min)
    train = eligible_days(fs,earlier,start,cutoff_fit,14*1440)
    cal = eligible_days(fs,july,start,cutoff_cal,120)
    dev = eligible_days(fs,dev0,start,cutoff_select,14*1440)
    if args.smoke:
        dev = dev[:2]
    if not train or not cal or not dev:
        raise ValueError("No eligible days after label-publication purging")
    eval_days = sorted(split_days(env,"test",proto)) if args.frozen_test else dev
    weights = TEST_WEIGHTS if args.frozen_test else WEIGHTS
    if not eval_days:
        raise ValueError("No evaluation days")
    if args.frozen_test and max(dev) >= min(eval_days):
        raise ValueError("Development and evaluation periods overlap")
    print(f"Train={len(train)} calibration={len(cal)} evaluation={len(eval_days)} frozen_test={args.frozen_test} smoke={args.smoke}",flush=True)
    clf,delta = fit_regime(fs,train,cal,start)
    p = H.phys(env)
    e_init = float(proto["episode"]["soc_init"])*p["e_max_kwh"]
    totals = {w:[] for w in weights}
    throughput = {w:[] for w in weights}
    days = []
    for day in eval_days:
        obs,_ = env.reset(options={"day":int(day),"soc_init":float(proto["episode"]["soc_init"]),"activation_seed":0})
        plan = H.build_scaled_plan(env,obs,1.)
        s = start(day); L=fs.L; gi=np.arange(s,s+L)
        schedule = np.asarray(plan["schedule"],float)[:L]
        cu,cd = float(plan["cap_up"]),float(plan["cap_down"])
        pv,dam,imb = env._pv_act[gi],env._dam[gi],env._imb[gi]
        sizes = H.settlement_interval_steps(env,gi)
        # One forecast per applied block. Later slots in the planned horizon
        # use the visible DAM curve (no extrapolation beyond training leads).
        blocks=[]
        for g in range(0,L,GATE_STEP):
            end=min(g+GATE_STEP,L)
            X,_=fs.block_features(s,g,L)
            visible=X[:,fs.feat_names.index("dam_t")]
            if not np.isfinite(visible).all():
                raise RuntimeError(f"DAM unavailable for planning at day={day} gate={g}")
            forecast=visible.copy()
            forecast[:end-g] += clf.predict_proba(X[:end-g]) @ delta
            blocks.append((g,end,visible,forecast))
        const=p["dt"]/1000*(dam@schedule+np.sum(env._cup[gi]*cu+env._cdn[gi]*cd))
        for w in weights:
            m=np.empty(L); q=np.empty(L); e=e_init
            for g,end,visible,forecast in blocks:
                price=interval_average(blend(visible,forecast,w),sizes[g:])
                meter,energy,_,power=dispatch(p,pv[g:],price,e,e_init,cu,cd)
                n=end-g
                m[g:end]=meter[:n]; q[g:end]=power[:n]; e=energy[n]
            if abs(e-e_init)>1e-4:
                raise RuntimeError("Terminal energy mismatch")
            profit=float(const+H.imbalance_eur_clock(m,schedule,imb,p["dt"],sizes))
            totals[w].append(profit)
            throughput[w].append(float(p["dt"]*np.abs(q).sum()))
        days.append(str(env._ts[s].date()))
        print(f"{days[-1]}: " + " ".join(f"{w:g}:{totals[w][-1]:.2f}" for w in weights),flush=True)
    means={w:float(np.mean(totals[w])) for w in weights}
    best=FROZEN_WEIGHT if args.frozen_test else max(weights,key=lambda w:(means[w],-w))
    result={"diagnostic":"perfect PV, fixed reserve, no activation, equal terminal energy",
        "evaluation_split":"test previously examined in other experiments" if args.frozen_test else "development",
        "frozen_test":args.frozen_test,
        "smoke":args.smoke,"train_days":len(train),"calibration_days":len(cal),
        "evaluation_dates":days,"development_dates":[str(env._ts[start(d)].date()) for d in dev],"label_delay_days":14,"national_delay_minutes":120,
        "forecast_horizon_minutes":70,"cadence_slots":GATE_STEP,"best_weight_development":best,
        "rows":[{"weight":w,"mean_eur_day":means[w],"delta_vs_DAM":means[w]-means[0.],
                 "mean_throughput_kwh_day":float(np.mean(throughput[w])),
                 "daily_profit_eur":totals[w]} for w in weights]}
    if args.frozen_test:
        result["paired_comparisons"] = {}
        for name, a, b in (("tuned_vs_DAM", FROZEN_WEIGHT, 0.), ("tuned_vs_unadjusted", FROZEN_WEIGHT, 1.)):
            diff = np.asarray(totals[a]) - np.asarray(totals[b])
            result["paired_comparisons"][name] = {
                "mean_delta_eur_day":float(diff.mean()),
                "positive_day_fraction":float(np.mean(diff > 1e-6)),
                "block_ci95_eur_day":{str(k):paired_block_ci(diff,k) for k in (3,7,14) if k <= len(diff)},
            }
    out=ROOT/"outputs"/("exp5_blend_frozen_test.json" if args.frozen_test else "exp5_blend_smoke.json" if args.smoke else "exp5_blend_development.json")
    out.parent.mkdir(parents=True,exist_ok=True)
    out.write_text(json.dumps(result,indent=2,allow_nan=False),encoding="utf-8")
    print("Frozen test results (no retuning):" if args.frozen_test else "Development results (not test performance):")
    for row in result["rows"]:
        print(f"w={row['weight']:4.2f} avg={row['mean_eur_day']:8.2f} delta={row['delta_vs_DAM']:+7.2f}")
    if args.frozen_test:
        for name, comparison in result["paired_comparisons"].items():
            print(name, json.dumps(comparison))
        print(f"Frozen development weight={best}; saved {out}")
    else:
        print(f"Best development weight={best}; saved {out}")


if __name__=="__main__":
    main()
