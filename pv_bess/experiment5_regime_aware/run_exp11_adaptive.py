"""Experiment 11: asymmetric economically adaptive delivery tracking."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
from functools import partial
from run_exp10_delivery import (
    ROOT, make_task_env,load_protocol,split_days,VintageFeatureSpace,eligible_days,
    fit_lookahead_regime,historical_library,price_pv_library,select_days,
    BASELINES,make_agent as make_comparator,evaluate,SLOT_EPS_KWH,
)
from exp11_adaptive import AdaptiveDeliveryAgent
from exp11_weights import TrackingWeights,excess_kwh

CONFIGS={
    "11A_symmetric":("symmetric",False),
    "11B_adaptive_mean":("mean",False),
    "11C_adaptive_scenario":("scenario",False),
    "11D_adaptive_future":("scenario",True),
}


def make_agent(name,env,fs,cache,lib,slib,value,soc,*,rho0,gamma):
    if name not in CONFIGS:
        return make_comparator(name,env,fs,cache,lib,slib,value,soc)
    mode,future=CONFIGS[name]
    return AdaptiveDeliveryAgent(env,fs,cache,lib,slib,value,soc,0.,future,
        fraction=.5,scenario_mode="historical",enforce_delivery=True,fallback_risk=0.,
        tracking=TrackingWeights(mode,rho0,gamma))


def delivery_metrics(df):
    error=df.imbalance_kwh.to_numpy(float)
    return dict(realized_excess_kwh=float(excess_kwh(error,SLOT_EPS_KWH).sum()),
                realized_surplus_kwh=float(np.maximum(error,0.).sum()),
                realized_shortfall_kwh=float(np.maximum(-error,0.).sum()))


def write_tracking_trace(folder,decisions,key,records):
    """Predictions only enter the MPC; realized errors joined AFTER episode."""
    rows=[]
    for d in decisions:
        if "tracking_cost_slot_eur" not in d: continue
        first=d["delivery_phase1_error_kwh"]
        final=d["dt_h"]*d["imbalance_kw"]
        rp,rn=d["tracking_rho_pos_eur_mwh"],d["tracking_rho_neg_eur_mwh"]
        spread=d["tracking_weight_spread_eur_mwh"]
        for j in range(len(first)):
            for k in range(first.shape[1]):
                t=d["gate_t"]+k
                err=final[j,k]
                rows.append(dict(key,gate_t=d["gate_t"],delivery_t=t,scenario=j,
                    locked=k<d["locked_steps"],tracking_mode=d["tracking_mode"],
                    predicted_price_eur_mwh=d["scenario_imb_price_eur_mwh"][j,k],
                    id_reference_eur_mwh=d["id_price_eur_mwh"][k],
                    weight_spread_eur_mwh=spread[j,k],
                    rho_pos_eur_mwh=rp[j,k],rho_neg_eur_mwh=rn[j,k],
                    phase1_error_kwh=first[j,k],predicted_error_kwh=err,
                    slot_tolerance_kwh=SLOT_EPS_KWH,
                    phase1_excess_kwh=float(excess_kwh(first[j,k],SLOT_EPS_KWH)),
                    final_excess_kwh=float(excess_kwh(err,SLOT_EPS_KWH)),
                    positive_tracking_cost_eur=rp[j,k]*max(err,0.)/1000.,
                    negative_tracking_cost_eur=rn[j,k]*max(-err,0.)/1000.,
                    total_tracking_cost_eur=d["tracking_cost_slot_eur"][j,k],
                    realized_imbalance_kwh=records[t]["imbalance_kwh"],
                    delivery_stage_certified=d["delivery_stage_certified"],
                    economic_stage_used=d["economic_stage_used"]))
    if rows or any("tracking_mode" in d for d in decisions):
        cols=[*key,"gate_t","delivery_t","scenario","locked","tracking_mode",
              "predicted_price_eur_mwh","id_reference_eur_mwh","weight_spread_eur_mwh",
              "rho_pos_eur_mwh","rho_neg_eur_mwh","phase1_error_kwh","predicted_error_kwh",
              "slot_tolerance_kwh","phase1_excess_kwh","final_excess_kwh",
              "positive_tracking_cost_eur","negative_tracking_cost_eur","total_tracking_cost_eur",
              "realized_imbalance_kwh","delivery_stage_certified","economic_stage_used"]
        pd.DataFrame(rows,columns=cols).to_csv(folder/"adaptive_penalties.csv",index=False)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--days",type=int,default=8,help="0=all eligible validation days")
    p.add_argument("--seeds",type=int,default=1)
    p.add_argument("--smoke",action="store_true")
    p.add_argument("--mpc-trace",action="store_true")
    p.add_argument("--include-exp10",action="store_true",help="Include Exp10 delivery-first comparators")
    p.add_argument("--include-exp9",action="store_true",help="Include 9C/9D diagnostics")
    p.add_argument("--rho0",type=float,default=10.,help="Positive base tracking cost EUR/MWh")
    p.add_argument("--gamma",type=float,default=1.,help="Nonnegative spread sensitivity")
    p.add_argument("--xlsx",type=Path,default=ROOT/"data/manakidis/System_Imbalance_Forecasting_Sensitivity_Analysis_Data_2025.xlsx")
    args=p.parse_args()
    if args.days<0 or args.seeds<1: p.error("Invalid counts")
    try: TrackingWeights("scenario",args.rho0,args.gamma)
    except ValueError as exc: p.error(str(exc))
    proto=load_protocol(ROOT/"configs/journal.yaml"); env=make_task_env("T1-Nominal",protocol=proto)
    if env.episode_len!=96 or not np.isclose(env.market.dt_h,.25) or env.intraday_gate_steps!=4 or env.intraday_block_steps!=4 or env.options.settlement!="v2":
        raise RuntimeError("Requires original T1 96-slot hourly SIDC v2 protocol")
    fs=VintageFeatureSpace(env,env.episode_len,args.xlsx); start=env.day_start_index
    train0=sorted(split_days(env,"train",proto)); dev0=sorted(split_days(env,"validation",proto))
    july=[d for d in train0 if env._ts[start(d)].month==7]
    earlier=[d for d in train0 if env._ts[start(d)].month<7]
    cutoff=pd.Timestamp("2025-10-01",tz=env._ts.tz)-pd.Timedelta(minutes=fs.horizon_min)
    train=eligible_days(fs,earlier,start,fs.decision_time(start(july[0]),0),14*1440)
    cal=eligible_days(fs,july,start,fs.decision_time(start(dev0[0]),0),120)
    dev=eligible_days(fs,dev0,start,cutoff,14*1440)
    if not train or not cal or not dev: raise RuntimeError("Empty split")
    clf,delta=fit_lookahead_regime(fs,train,cal,start)
    lib=historical_library(env,train); slib=price_pv_library(env,train)
    ix=np.concatenate([np.arange(start(d),start(d)+fs.L) for d in train])
    bat,grid=env.plant.battery,env.plant.grid
    value=float(np.nanmedian(fs.dam[ix])*bat.eta_nom*(1-grid.loss_frac)/1000)
    soc=float(proto["episode"]["soc_init"])
    days=select_days(dev,args.days)
    if args.smoke: days=days[:1]
    seeds=proto["episode"]["activation_seeds"][:args.seeds]
    if len(seeds)!=args.seeds: p.error("Too many seeds")
    names=BASELINES+("original_joint",)+(("9C_backed","9D_future") if args.include_exp9 else ())+(
        ("10A_point","10B_scenario","10C_future") if args.include_exp10 else ())+tuple(CONFIGS)
    tag=("paired9_" if args.include_exp9 else "")+("paired10" if args.include_exp10 else "adaptive")
    if (args.rho0,args.gamma)!=(10.,1.):
        # Filename-safe exact float representations to avoid overwriting runs.
        tag+=f"_rho{args.rho0!r}_gamma{args.gamma!r}".replace(".","p")
    out=ROOT/"outputs"/f"exp11_validation_d{len(days)}_s{len(seeds)}_{tag}"
    out.parent.mkdir(parents=True,exist_ok=True)
    print(f"Experiment 11 validation: {len(days)} days, seeds={seeds}, original D1, rho0={args.rho0}, gamma={args.gamma}, {names}",flush=True)
    df=evaluate(env,fs,clf,delta,lib,slib,value,soc,days,seeds,names,out,args.mpc_trace,
        agent_factory=partial(make_agent,rho0=args.rho0,gamma=args.gamma),
        additional_trace=write_tracking_trace,episode_metrics=delivery_metrics)
    metrics=["profit_eur","inventory_adjusted_eur","absolute_imbalance_kwh","id_abs_kwh",
             "realized_excess_kwh","realized_surplus_kwh","realized_shortfall_kwh",
             "id_spread_eur","physical_energy_eur","penalties_eur","shortfall_mwh",
             "final_soc","throughput_kwh","traded_blocks","traded_blocks_over_25kwh",
             "slots_over_tolerance","max_abs_imbalance_kwh","delivery_certified_solves","delivery_only_solves","solve_failures"]
    summary=df.groupby("controller",sort=False)[[k for k in metrics if k in df]].mean()
    print(summary.round(3).to_string())
    pairs=[("11A_symmetric","original_joint"),("11B_adaptive_mean","11A_symmetric"),
           ("11C_adaptive_scenario","11B_adaptive_mean"),("11D_adaptive_future","11C_adaptive_scenario")]
    if args.include_exp10:pairs += [("11A_symmetric","10B_scenario"),
        ("11C_adaptive_scenario","10B_scenario"),("11D_adaptive_future","10C_future")]
    if args.include_exp9:pairs += [("11C_adaptive_scenario","9C_backed"),("11D_adaptive_future","9D_future")]
    comparisons=[]
    for a,b in pairs:
        aa=df[df.controller==a].set_index(["day","activation_seed"]).sort_index()
        bb=df[df.controller==b].set_index(["day","activation_seed"]).sort_index()
        if not aa.index.equals(bb.index): raise RuntimeError("Unpaired comparison")
        comp=dict(a=a,b=b,**{k:float((aa[k]-bb[k]).mean()) for k in
            ("profit_eur","inventory_adjusted_eur","absolute_imbalance_kwh","realized_excess_kwh","id_spread_eur")})
        comparisons.append(comp); print(comp,flush=True)
    out.with_suffix(".json").write_text(json.dumps(dict(configurations=CONFIGS,
           slot_tolerance_kwh=SLOT_EPS_KWH,rho0_eur_mwh=args.rho0,gamma=args.gamma,summary=json.loads(summary.reset_index().to_json(orient="records")),
           comparisons=comparisons),indent=2,allow_nan=False),encoding="utf-8")
    print(f"Saved {out}.csv and .json",flush=True)


if __name__=="__main__":
    main()
