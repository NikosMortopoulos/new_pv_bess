"""30-minute economic MPC horizon comparison, development only.

Same simplified perfect-PV/fixed-reserve diagnostic as Approach A. The
short-horizon terminal band preserves reachability of the common daily
SOC target. No actual SIDC trades or reserve activation are simulated.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import cvxpy as cp
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.calibration import CalibratedClassifierCV

from features_stage2 import VintageFeatureSpace
from run_stage3_skill import eligible_days, label_si, FrozenEstimator
from run_approach_a import interval_average, paired_block_ci, FROZEN_WEIGHT

ROOT = Path(__file__).resolve().parent.parent
GATE_STEP = 2
FORECAST_STEPS = 32
CASES = {"A": 8, "B": 16, "C": 24, "D": 32, "E": None}
TAU_H = 2.0


def reachable_bands(p, L, target, cu, cd):
    """Backward viable energy intervals with all PV curtailable.

    Conservative sufficient reachability: choose a feasible signed battery
    power with PV fully curtailed. No future PV is needed for these bounds.
    Fixed reserve headroom and buffer as in the simplified diagnostic.
    """
    dt, eta, sd, P = (p[k] for k in ("dt", "eta", "sd", "P"))
    emin, emax = p["e_min"], p["e_max"]
    if not (0 < eta <= 1 and 0 < sd <= 1 and dt > 0 and L > 0
            and min(cu, cd) >= 0 and emin <= target <= emax):
        raise ValueError("Invalid reachability parameters")
    dis = min(P-cu, p["cap_exp"]-cu)
    ch = min(P-cd, p["cap_imp"]-cd)
    if min(dis,ch) < 0:
        raise ValueError("Reserve exceeds battery or grid capacity")
    lower = emin+p["buffer"]+p["sustain_h"]/eta*cu
    upper = emax-p["buffer"]-p["sustain_h"]*eta*cd
    bands = np.empty((L+1, 2))
    bands[L] = (target,target)
    for k in range(L-1,-1,-1):
        lo, hi = bands[k+1]
        bands[k] = (max(lower, lo/sd-dt*eta*ch),
                    min(upper, hi/sd+dt/eta*dis))
        if bands[k,0] > bands[k,1]:
            raise RuntimeError(f"No reachable terminal state at step {k}")
    return bands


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


def dispatch_window(p, pv, price, e0, terminal_band, terminal_value, cu, cd):
    """Exact directional MILP with a reachable terminal energy band.

    Retains legacy constant efficiency and reserve energy buffers; adds PCC
    reserve headroom. No activated reserve, auxiliaries, taper or degradation.
    Returns physical meter and full planned energy path. Failure is explicit.
    """
    pv, price = np.asarray(pv, float), np.asarray(price, float)
    n = len(pv)
    if n == 0 or price.shape != (n,) or not np.isfinite(pv).all() or not np.isfinite(price).all() or np.any(pv < 0):
        raise ValueError("Invalid dispatch arrays")
    lo, hi = terminal_band
    if not np.isfinite([e0, lo, hi, terminal_value, cu, cd]).all() or min(cu, cd) < 0 or lo > hi:
        raise ValueError("Invalid fixed reserve or energy")
    dt, eta, sd, P = (p[k] for k in ("dt", "eta", "sd", "P"))
    emin, emax = p["e_min"], p["e_max"]
    xd, xc, ex, im, curt = (cp.Variable(n, nonneg=True) for _ in range(5))
    zb, zg = cp.Variable(n, boolean=True), cp.Variable(n, boolean=True)
    energy = cp.Variable(n + 1)
    net = pv + xd - xc - curt
    meter = (1-p["loss"])*ex - (1+p["loss"])*im
    con = [
        energy[0] == e0, energy[-1] >= lo, energy[-1] <= hi,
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
    problem = cp.Problem(cp.Maximize(dt/1000 * (price @ meter) + terminal_value * energy[-1]), con)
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




def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", choices=["all",*CASES],default="all")
    parser.add_argument("--smoke",action="store_true",help="First eligible development day only")
    parser.add_argument("--xlsx",type=Path,default=ROOT/"data/manakidis/System_Imbalance_Forecasting_Sensitivity_Analysis_Data_2025.xlsx")
    args = parser.parse_args()
    from pv_bess_gym.benchmark.tasks import make_task_env,load_protocol,split_days
    sys.path.insert(0,str(ROOT/"experiment4_info_flex_factorial"))
    import harness as H
    proto=load_protocol()
    env=make_task_env("T1-Nominal",protocol=proto)
    fs=VintageFeatureSpace(env,env.episode_len,args.xlsx)
    start=env.day_start_index
    train0=sorted(split_days(env,"train",proto))
    dev0=sorted(split_days(env,"validation",proto))
    july=[d for d in train0 if env._ts[start(d)].month==7]
    earlier=[d for d in train0 if env._ts[start(d)].month<7]
    if not earlier or not july or not dev0:
        raise ValueError("Expected Jan-Jun, July and Aug-Sep splits")
    cutoff=pd.Timestamp("2025-10-01",tz=env._ts.tz)-pd.Timedelta(minutes=fs.horizon_min)
    train=eligible_days(fs,earlier,start,fs.decision_time(start(july[0]),0),14*1440)
    cal=eligible_days(fs,july,start,fs.decision_time(start(dev0[0]),0),120)
    dev=eligible_days(fs,dev0,start,cutoff,14*1440)
    if args.smoke:
        dev=dev[:1]
    if not train or not cal or not dev:
        raise ValueError("Empty split after publication-delay purging")
    print(f"Train={len(train)} calibration={len(cal)} development={len(dev)}",flush=True)
    print("Fitting multi-lead regime model (2-slot gates; up to 32-slot forecasts)",flush=True)
    clf,delta=fit_lookahead_regime(fs,train,cal,start)
    p=H.phys(env)
    e_init=float(proto["episode"]["soc_init"])*p["e_max_kwh"]
    train_ix=np.concatenate([np.arange(start(d),start(d)+fs.L) for d in train])
    # Fixed training-only proxy for sale value of an additional stored kWh.
    marginal_value=float(np.nanmedian(fs.dam[train_ix])*p["eta"]*(1-p["loss"])/1000)
    if not np.isfinite(marginal_value):
        raise ValueError("No training DAM energy-value proxy")
    selected=list(CASES) if args.case=="all" else [args.case]
    names=[f"{case}_{kind}" for case in selected for kind in ("DAM","regime")]
    totals={key:[] for key in names}
    cycles={key:[] for key in names}
    seconds={key:[] for key in names}
    dates=[]
    print(f"Fixed terminal value={marginal_value:.5f} EUR/kWh; cases={selected}",flush=True)
    for day in dev:
        obs,_=env.reset(options={"day":int(day),"soc_init":float(proto["episode"]["soc_init"]),"activation_seed":0})
        plan=H.build_scaled_plan(env,obs,1.)
        s=start(day); L=fs.L; gi=np.arange(s,s+L)
        schedule=np.asarray(plan["schedule"],float)[:L]
        cu,cd=float(plan["cap_up"]),float(plan["cap_down"])
        pv,dam,imb=env._pv_act[gi],env._dam[gi],env._imb[gi]
        sizes=H.settlement_interval_steps(env,gi)
        bands=reachable_bands(p,L,e_init,cu,cd)
        if not bands[0,0]-1e-4 <= e_init <= bands[0,1]+1e-4:
            raise RuntimeError("Initial state cannot guarantee terminal reachability")
        blocks=[]
        for g in range(0,L,GATE_STEP):
            X,_=fs.block_features(s,g,L)
            visible=X[:,fs.feat_names.index("dam_t")]
            spread=clf.predict_proba(X[:FORECAST_STEPS])@delta
            blocks.append((g,visible,spread))
        const=p["dt"]/1000*(dam@schedule+np.sum(env._cup[gi]*cu+env._cdn[gi]*cd))
        for case in selected:
            for informed in (False,True):
                key=f"{case}_{'regime' if informed else 'DAM'}"
                m=np.empty(L); q=np.empty(L); e=e_init; elapsed=0.
                for g,visible,spread in blocks:
                    h=CASES[case]
                    end=L if h is None else min(g+h,L)
                    n=end-g
                    price=signal(visible[:n],spread[:n],case,informed,p["dt"])
                    price=interval_average(price,sizes[g:end])
                    tic=time.perf_counter()
                    meter,energy,_,power=dispatch_window(p,pv[g:end],price,e,bands[end],
                        0. if end==L else marginal_value,cu,cd)
                    elapsed+=time.perf_counter()-tic
                    k=min(GATE_STEP,L-g)
                    m[g:g+k]=meter[:k]; q[g:g+k]=power[:k]; e=energy[k]
                if abs(e-e_init)>1e-4:
                    raise RuntimeError("End-of-day energy mismatch")
                totals[key].append(float(const+H.imbalance_eur_clock(m,schedule,imb,p["dt"],sizes)))
                cycles[key].append(float(p["dt"]*np.abs(q).sum()))
                seconds[key].append(elapsed)
        dates.append(str(env._ts[s].date()))
        print(dates[-1]+" "+" ".join(f"{key}={totals[key][-1]:.2f}" for key in names),flush=True)
    rows=[]
    for key in names:
        ref=key.split("_")[0]+"_DAM"
        diff=np.asarray(totals[key])-np.asarray(totals[ref])
        rows.append({"controller":key,"mean_eur_day":float(np.mean(totals[key])),
                     "delta_vs_matched_DAM":float(diff.mean()),
                     "mean_throughput_kwh_day":float(np.mean(cycles[key])),
                     "mean_optimization_seconds_day":float(np.mean(seconds[key])),
                     "positive_delta_fraction":float(np.mean(diff>1e-6)),
                     "paired_ci95":{str(k):paired_block_ci(diff,k) for k in (3,7,14) if k<=len(diff)},
                     "daily_profit_eur":totals[key]})
    out=ROOT/"outputs"/f"exp5_mpc_{args.case}_{'smoke' if args.smoke else 'development'}.json"
    out.parent.mkdir(parents=True,exist_ok=True)
    result={"diagnostic":"perfect PV; fixed reserve; no reserve activation; simplified plant; development only",
            "train_days":len(train),"calibration_days":len(cal),"dates":dates,
            "execution_steps":GATE_STEP,"forecast_steps":FORECAST_STEPS,"weight":FROZEN_WEIGHT,
            "decay_hours":TAU_H,"terminal_eur_kwh":marginal_value,"horizon_slots":CASES,"rows":rows}
    out.write_text(json.dumps(result,indent=2,allow_nan=False),encoding="utf-8")
    print("Development results (not test performance):")
    for row in rows:
        print(f"{row['controller']:10s} {row['mean_eur_day']:8.2f} EUR/day  "
              f"delta={row['delta_vs_matched_DAM']:+7.2f}  solve={row['mean_optimization_seconds_day']:.2f}s/day")
    print(f"Saved {out}")


if __name__=="__main__":
    main()
