"""Native rev1 benchmark: original baselines vs adapted 30-min economic MPC.

Uses the original DayAheadOnlyAgent D-1 QP and run_episode. No private future
realized PV, price or activation is supplied to the controller. The native
environment, not this prediction model, determines execution and revenue.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import cvxpy as cp
import numpy as np
import pandas as pd

from pv_bess_gym import build_registered_algorithm
from pv_bess_gym.agents.day_ahead_baselines import DayAheadOnlyAgent
from pv_bess_gym.benchmark.tasks import make_task_env, load_protocol, split_days
from pv_bess_gym.benchmark.episodes import run_episode

from features_stage2 import VintageFeatureSpace
from run_stage3_skill import eligible_days
from run_mpc_horizons import CASES, FORECAST_STEPS, GATE_STEP, fit_lookahead_regime, signal
from run_approach_a import paired_block_ci, FROZEN_WEIGHT

ROOT = Path(__file__).resolve().parent.parent
BASELINES = ("da-only", "da-opt-rbc", "da-opt-rt-mpc", "da-opt-id-mpc", "da-opt-mpc")
TERMINAL_PENALTY = .5  # EUR/kWh of forecast end-of-day deviation, not settled revenue


def observed_activation_kw(env, physical, cu, cd):
    """Reuse the plant's actual signal conversion (fraction or absolute kW)."""
    return float(env._activation_from_signal(float(physical[12]), cu)
                 - env._activation_from_signal(float(physical[13]), cd))


def meter_constraints(pv, battery, export_cap, import_cap, rating):
    """Exact clipping at the PCC; no independent voluntary curtailment action."""
    n = len(pv)
    ex, im, spill, unserved = (cp.Variable(n, nonneg=True) for _ in range(4))
    z, zo, zu = (cp.Variable(n, boolean=True) for _ in range(3))
    # battery is bounded in +/-rating by the prediction model.
    cons = [
        ex <= export_cap*z, im <= import_cap*(1-z),
        zo <= z, zu <= 1-z,
        ex >= export_cap*zo, im >= import_cap*zu,
        spill <= cp.multiply(np.maximum(pv+rating-export_cap,0.),zo),
        unserved <= cp.multiply(np.full(n,max(rating-import_cap,0.)),zu),
        ex-im+spill-unserved == pv+battery,
    ]
    return ex, im, cons


def terminal_pwl(energy, knots, values, *, concave_fast=False):
    """Exact graph of a one-dimensional piecewise-linear continuation value."""
    knots, values = np.asarray(knots,float), np.asarray(values,float)
    if (knots.ndim != 1 or len(knots)<2 or values.shape!=knots.shape
            or not np.isfinite(knots).all() or not np.isfinite(values).all()
            or np.any(np.diff(knots)<=0)):
        raise ValueError("Invalid terminal value curve")
    # Exact hypograph formulation for maximization of a concave PWL curve.
    # Default remains the exact graph for callers that require equality.
    slopes = np.diff(values)/np.diff(knots)
    if concave_fast and np.all(np.diff(slopes)<=0):
        v = cp.Variable()
        centered = values-values[len(values)//2]
        return v, [energy>=knots[0], energy<=knots[-1],
                   v<=centered[:-1]+cp.multiply(slopes, energy-knots[:-1])]
    w = cp.Variable(len(knots),nonneg=True)
    z = cp.Variable(len(knots)-1,boolean=True)
    constraints = [cp.sum(w)==1, cp.sum(z)==1, energy==knots@w,
                   w[0]<=z[0], w[-1]<=z[-1]]
    if len(knots)>2:
        constraints += [w[1:-1]<=z[:-1]+z[1:]]
    return (values-values[len(values)//2])@w, constraints


def solve_native_window(bat, grid, dt, pv, price, e0, target, cu, cd,
                        activation_now, remaining, value, terminal_curve=None):
    """MILP prediction model. Base power is the only executed control variable.

    Nominal efficiency; auxiliary drain and directional taper modelled.
    Current activation observed, future activation predicted zero; nominal
    reserve power headroom retained. Terminal penalty is soft because true
    execution has load-dependent efficiency and unpredictable activation.
    """
    pv, price = np.asarray(pv,float), np.asarray(price,float)
    n = len(pv)
    if n < 1 or price.shape != (n,) or not np.isfinite(pv).all() or not np.isfinite(price).all() or np.any(pv<0):
        raise ValueError("Invalid native MPC forecast")
    P, E = bat.p_pcs_kw, bat.e_max_kwh
    emin, emax = bat.soc_min*E, bat.soc_max*E
    eta = float(np.clip(bat.eta_nom, .85, .995))
    sd = 1-bat.self_discharge_per_day*dt/24
    aux = bat.aux_kw
    a = np.zeros(n); a[0] = activation_now
    base = cp.Variable(n)
    actual = base+a
    d,c = cp.Variable(n,nonneg=True),cp.Variable(n,nonneg=True)
    z = cp.Variable(n,boolean=True)
    e = cp.Variable(n+1)
    cons = [
        base >= -P+cd, base <= P-cu,
        actual >= -P, actual <= P,
        d-c == actual+aux,
        d <= (P+aux)*z, c <= (P+aux)*(1-z),
        e[0] == float(np.clip(e0,emin,emax)), e >= emin, e <= emax,
        e[1:] == sd*(e[:-1]-dt/eta*d+dt*eta*c),
    ]
    margin = max(bat.taper_margin_soc*E,1e-6)
    cons += [actual <= P/margin*(e[:-1]-emin),
             -actual <= P/margin*(emax-e[:-1])]
    exmax = grid.export_cap_kw if grid.allow_export else 0.
    immax = grid.import_cap_kw if grid.allow_import else 0.
    ex,im,gcons = meter_constraints(pv,actual,exmax,immax,P)
    cons += gcons
    meter = (1-grid.loss_frac)*ex-(1+grid.loss_frac)*im
    # Keep midnight target reachable in the approximate zero-activation model.
    # Soft slacks prevent hard infeasibility from reserve/plant mismatch.
    dis = max(P-cu,0.)
    ch = max(P-cd-aux,0.)
    lower = upper = target
    for _ in range(remaining):
        lower = max(emin, lower/sd-dt*eta*ch)
        upper = min(emax, upper/sd+dt/eta*(dis+aux))
    slack = cp.Variable(2,nonneg=True)
    cons += [e[-1]+slack[0]>=lower, e[-1]-slack[1]<=upper]
    obj = dt/1000*(price@meter) - TERMINAL_PENALTY*cp.sum(slack)
    if remaining:
        if terminal_curve is None:
            obj += value*e[-1]
        else:
            continuation, cc = terminal_pwl(e[-1], *terminal_curve)
            cons += cc
            obj += continuation
    if bat.deg_eur_per_kwh_throughput:
        obj -= bat.deg_eur_per_kwh_throughput*dt*cp.norm1(actual)
    prob=cp.Problem(cp.Maximize(obj),cons)
    prob.solve(solver="HIGHS")
    if prob.status != cp.OPTIMAL or base.value is None:
        raise RuntimeError(f"Native prediction solve {prob.status}")
    result=np.asarray(base.value,float)
    if not np.isfinite(result).all() or any(np.max(np.asarray(cn.violation()))>1e-4 for cn in cons):
        raise RuntimeError("Native prediction feasibility check failed")
    return result


class NativeEconomicAgent(DayAheadOnlyAgent):
    """Original D-1 QP, no SIDC, economic base-power dispatch at L3."""

    def __init__(self, env, fs, forecast_cache, case, informed, value, soc_target):
        self.fs, self.forecast_cache = fs, forecast_cache
        self.case, self.informed, self.value, self.soc_target = case,informed,value,soc_target
        super().__init__(env)

    def reset(self):
        super().reset()
        self.plan = np.empty(0)
        self.plan_gate = -1
        self.fallback_steps = 0
        self.solve_failures = 0
        self.guard_interventions = 0
        self.guard_infeasible = 0

    def _terminal_curve(self, obs, end):
        return None

    def _rbc_realtime_dispatch_kw(self, obs):
        # DayAheadOnlyAgent.act has already constructed the original D-1 plan.
        t, L = int(self.env.t), int(self.env.episode_len)
        physical = np.asarray(obs["physical"],float)
        cu,cd = self._d1_cap_up_kw,self._d1_cap_down_kw
        a = observed_activation_kw(self.env, physical, cu, cd)
        if t % GATE_STEP == 0:
            end = L if CASES[self.case] is None else min(L,t+CASES[self.case])
            n = end-t
            # This context is the original environment's observed weather
            # product, with its documented short-lead availability assumption.
            pv = self._day_ahead_context_chunks(obs)[t:end,0].copy()
            pv[0] = physical[2]
            pv = np.maximum(pv,0.)
            dam,spread = self.forecast_cache[(int(self.env._i0),t)]
            price = signal(dam[:n],spread[:n],self.case,self.informed,self.dt_hours)
            try:
                self.plan = solve_native_window(
                    self.battery_cfg,self.grid_cfg,self.dt_hours,pv,price,physical[1],
                    self.soc_target*self.battery_cfg.e_max_kwh,cu,cd,a,L-end,self.value,
                    terminal_curve=self._terminal_curve(obs,end) if end<L else None)
                self.plan_gate=t
            except (RuntimeError,cp.error.SolverError):
                self.solve_failures += 1
                self.plan=np.empty(0); self.plan_gate=t
        idx=t-self.plan_gate
        if not 0 <= idx < len(self.plan):
            self.fallback_steps += 1
            q=super()._rbc_realtime_dispatch_kw(obs)
        else:
            q=float(self.plan[idx])
        # Exact present-state guard from the native battery, including
        # observed activation. Does not use any future realization.
        dis,ch=self.env.battery.directional_limits_kw()
        if self.env.battery.energy_limited_power:
            ed,ec=self.env.battery.energy_limits_kw(self.dt_hours)
            dis,ch=min(dis,ed),min(ch,ec)
        lo,hi=-self.battery_cfg.p_pcs_kw+cd,self.battery_cfg.p_pcs_kw-cu
        safe_lo,safe_hi=max(lo,-ch-a),min(hi,dis-a)
        if safe_lo <= safe_hi:
            applied=float(np.clip(q,safe_lo,safe_hi))
        else:
            self.guard_infeasible += 1
            applied=float(np.clip(np.clip(q,-ch-a,dis-a),lo,hi))
        self.guard_interventions += abs(applied-q)>1e-5
        return applied


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case",choices=["all",*CASES],default="all")
    parser.add_argument("--split",choices=["development","test"],default="development")
    parser.add_argument("--smoke",action="store_true")
    parser.add_argument("--seeds",type=int,default=1,help="Number of original protocol activation seeds")
    parser.add_argument("--xlsx",type=Path,default=ROOT/"data/manakidis/System_Imbalance_Forecasting_Sensitivity_Analysis_Data_2025.xlsx")
    args=parser.parse_args()
    if args.split=="test" and (args.case=="all" or args.smoke):
        parser.error("Choose one previously frozen case for test; do not smoke or select on test")
    proto=load_protocol()
    env=make_task_env("T1-Nominal",protocol=proto)
    fs=VintageFeatureSpace(env,env.episode_len,args.xlsx)
    start=env.day_start_index
    train0=sorted(split_days(env,"train",proto))
    dev0=sorted(split_days(env,"validation",proto))
    july=[d for d in train0 if env._ts[start(d)].month==7]
    earlier=[d for d in train0 if env._ts[start(d)].month<7]
    cutoff=pd.Timestamp("2025-10-01",tz=env._ts.tz)-pd.Timedelta(minutes=fs.horizon_min)
    train=eligible_days(fs,earlier,start,fs.decision_time(start(july[0]),0),14*1440)
    cal=eligible_days(fs,july,start,fs.decision_time(start(dev0[0]),0),120)
    dev=eligible_days(fs,dev0,start,cutoff,14*1440)
    days=sorted(split_days(env,"test",proto)) if args.split=="test" else dev
    if args.smoke:
        days=days[:1]
    seeds=proto["episode"]["activation_seeds"]
    if not 1<=args.seeds<=len(seeds):
        parser.error("Invalid --seeds")
    seeds=seeds[:args.seeds]
    print(f"Native rev1: {args.split}, days={len(days)}, seeds={seeds}, cases={args.case}",flush=True)
    clf,delta=fit_lookahead_regime(fs,train,cal,start)
    ix=np.concatenate([np.arange(start(d),start(d)+fs.L) for d in train])
    bat,grid=env.plant.battery,env.plant.grid
    value=float(np.nanmedian(fs.dam[ix])*bat.eta_nom*(1-grid.loss_frac)/1000)
    soc=float(proto["episode"]["soc_init"])
    selected=list(CASES) if args.case=="all" else [args.case]
    cache={}
    names=list(BASELINES)+[f"native_{c}_{kind}" for c in selected for kind in ("DAM","regime")]
    rows=[]
    for day in days:
        s=start(day)
        for t in range(0,fs.L,GATE_STEP):
            X,_=fs.block_features(s,t,fs.L)
            dam=X[:,fs.feat_names.index("dam_t")]
            spread=clf.predict_proba(X[:FORECAST_STEPS])@delta
            if not np.isfinite(dam).all():
                raise RuntimeError(f"Missing visible DAM on {env.day_date(day)} gate {t}")
            cache[(s,t)]=(dam,spread)
        for seed in seeds:
            daily={}
            for name in names:
                if name in BASELINES:
                    agent=build_registered_algorithm(name,env)
                else:
                    _,case,kind=name.split("_")
                    agent=NativeEconomicAgent(env,fs,cache,case,kind=="regime",value,soc)
                row=run_episode(env,agent,day,seed,soc)
                row["controller"]=name
                row["inventory_adjusted_eur"]=float(row["profit_eur"]+value*bat.e_max_kwh*(row["final_soc"]-soc))
                for key in ("fallback_steps","solve_failures","guard_interventions","guard_infeasible"):
                    row[key]=int(getattr(agent,key,0))
                rows.append(row)
                daily[name]=row["profit_eur"]
            print(f"{env.day_date(day)} seed={seed}: "+" ".join(f"{n}={daily[n]:.2f}" for n in names),flush=True)
        for t in range(0,fs.L,GATE_STEP):
            cache.pop((s,t))
    data=pd.DataFrame(rows)
    base=data[data.controller=="da-only"].set_index(["day","activation_seed"])
    summary=[]
    for name in names:
        subset=data[data.controller==name].set_index(["day","activation_seed"])
        diff=(subset.profit_eur-base.profit_eur).groupby(level="day").mean().to_numpy()
        adj=(subset.inventory_adjusted_eur-base.inventory_adjusted_eur).groupby(level="day").mean().to_numpy()
        entry={"controller":name,"mean_profit_eur":float(subset.profit_eur.mean()),
               "delta_vs_da_only":float(diff.mean()),
               "mean_inventory_adjusted_eur":float(subset.inventory_adjusted_eur.mean()),
               "inventory_adjusted_delta":float(adj.mean()),
               "paired_day_ci95":{str(k):paired_block_ci(diff,k) for k in (3,7,14) if k<=len(diff)},
               "inventory_adjusted_paired_day_ci95":{str(k):paired_block_ci(adj,k) for k in (3,7,14) if k<=len(adj)}}
        for key in ("final_soc","throughput_kwh","shortfall_mwh","violation_kw_sum","decision_seconds_per_step","fallback_steps","solve_failures","guard_interventions","guard_infeasible","activation_requested_kwh","activation_delivered_kwh"):
            entry["mean_"+key]=float(subset[key].mean())
        requested=float(subset.activation_requested_kwh.sum())
        entry["activation_deliverability"]=float(subset.activation_delivered_kwh.sum()/requested) if requested>0 else None
        if name.startswith("native_") and name.endswith("_regime"):
            match=data[data.controller==name.replace("_regime","_DAM")].set_index(["day","activation_seed"])
            matched=(subset.profit_eur-match.profit_eur).groupby(level="day").mean().to_numpy()
            matched_adj=(subset.inventory_adjusted_eur-match.inventory_adjusted_eur).groupby(level="day").mean().to_numpy()
            entry["delta_vs_matched_DAM"]=float(matched.mean())
            entry["adjusted_delta_vs_matched_DAM"]=float(matched_adj.mean())
            entry["matched_DAM_paired_day_ci95"]={str(k):paired_block_ci(matched,k) for k in (3,7,14) if k<=len(matched)}
        summary.append(entry)
        print(f"{name:20s} EUR/day={entry['mean_profit_eur']:8.2f} delta={entry['delta_vs_da_only']:+7.2f} adjusted={entry['inventory_adjusted_delta']:+7.2f} SOC={entry['mean_final_soc']:.3f} failures={entry['mean_solve_failures']:.2f}",flush=True)
    out=ROOT/"outputs"/f"native_mpc_{args.split}_{args.case}_{'smoke' if args.smoke else 'full'}_s{len(seeds)}"
    out.parent.mkdir(parents=True,exist_ok=True)
    data.to_csv(out.with_suffix(".csv"),index=False)
    out.with_suffix(".json").write_text(json.dumps({
        "protocol":proto["name"],"task":"T1-Nominal","split":args.split,"seeds":list(seeds),
        "days":len(days),"forecast_weight":FROZEN_WEIGHT,"terminal_eur_kwh":value,
        "terminal_penalty_eur_kwh":TERMINAL_PENALTY,"rows":summary,
        "note":"Actual native env settlement. Soft terminal target; raw and inventory-adjusted revenue reported separately. Original weather observation availability assumption; regime features Stage 2 T-70 approximation."
    },indent=2,allow_nan=False),encoding="utf-8")
    print(f"Saved {out}.csv and .json",flush=True)


if __name__=="__main__":
    main()
