"""Experiment 10: delivery-first risk-neutral joint SIDC–RT controller."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
from pv_bess_gym.benchmark.tasks import make_task_env,load_protocol,split_days
from pv_bess_gym.benchmark.episodes import run_episode
from features_stage2 import VintageFeatureSpace
from run_stage3_skill import eligible_days
from run_mpc_horizons import fit_lookahead_regime
from run_exp6_native import historical_library,PilotAgent
from run_exp8_joint import RiskAgent,price_pv_library,cache_day,select_days,BASELINES
from run_exp9_neutral import MeteredEpisode,make_agent as make_original
from mpc_decision_trace import write_episode
from exp10_delivery import DeliveryAgent,SLOT_EPS_KWH

ROOT=Path(__file__).resolve().parents[1]
CONFIGS={
    "10A_point":("point",False),
    "10B_scenario":("historical",False),
    "10C_future":("historical",True),
}


def make_agent(name,env,fs,cache,lib,slib,value,soc):
    if name not in CONFIGS:
        return make_original(name,env,fs,cache,lib,slib,value,soc)
    mode,future=CONFIGS[name]
    return DeliveryAgent(env,fs,cache,lib,slib,value,soc,0.,future,
        fraction=.5,scenario_mode=mode,enforce_delivery=True,fallback_risk=0.)


def write_delivery_trace(folder,decisions,key,records):
    """Additional detailed lexicographic delivery diagnostics, post episode."""
    rows=[]
    for d in decisions:
        if "delivery_phase1_error_kwh" not in d or "imbalance_kw" not in d: continue
        first=d["delivery_phase1_error_kwh"]
        final=d["dt_h"]*d["imbalance_kw"]
        for j in range(len(first)):
            for k in range(first.shape[1]):
                t=d["gate_t"]+k
                rows.append(dict(key,gate_t=d["gate_t"],delivery_t=t,scenario=j,
                    locked=k<d["locked_steps"],initial_delivery_error_kwh=first[j,k],
                    final_delivery_error_kwh=final[j,k],
                    abs_error_change_kwh=abs(final[j,k])-abs(first[j,k]),
                    slot_tolerance_kwh=SLOT_EPS_KWH,
                    realized_imbalance_kwh=records[t]["imbalance_kwh"],
                    delivery_stage_certified=d["delivery_stage_certified"],
                    economic_stage_used=d["economic_stage_used"]))
    cols=[*key,"gate_t","delivery_t","scenario","locked","initial_delivery_error_kwh",
          "final_delivery_error_kwh","abs_error_change_kwh","slot_tolerance_kwh",
          "realized_imbalance_kwh","delivery_stage_certified","economic_stage_used"]
    pd.DataFrame(rows,columns=cols).to_csv(folder/"delivery_constraints.csv",index=False)


def evaluate(env,fs,clf,delta,lib,slib,value,soc,days,seeds,names,out,trace,
             *, agent_factory=make_agent, additional_trace=None, episode_metrics=None):
    rows=[]; steps=[]
    # Always monitor native settlement and compute realized delivery diagnostics.
    monitored=MeteredEpisode(env,True)
    for day in days:
        regime_trace={} if trace else None
        cache=cache_day(fs,clf,delta,env,day,regime_trace)
        for seed in seeds:
            for name in names:
                agent=agent_factory(name,env,fs,cache,lib,slib,value,soc)
                if trace and isinstance(agent,RiskAgent):
                    agent.decision_trace=True; agent.regime_trace=regime_trace
                r=run_episode(monitored,agent,day,seed,soc)
                r.update(monitored.totals)
                r.update(controller=name,inventory_adjusted_eur=float(r["profit_eur"]+value*env.plant.battery.e_max_kwh*(r["final_soc"]-soc)))
                if isinstance(agent,PilotAgent):
                    r.update(solve_failures=agent.solve_failures,id_failures=agent.id_failures,
                        guard_interventions=agent.guard_interventions,guard_infeasible=agent.guard_infeasible,
                        fallback_steps=agent.fallback_steps)
                if isinstance(agent,DeliveryAgent):
                    r.update(delivery_only_solves=agent.delivery_only_solves,
                        delivery_certified_solves=agent.delivery_certified_solves,
                        limited_solves=agent.limited_solves)
                recs=monitored.records
                df=pd.DataFrame(recs)
                r["id_abs_kwh"]=r["id_sell_kwh"]+r["id_buy_kwh"]
                r["max_abs_imbalance_kwh"]=float(df.imbalance_kwh.abs().max())
                r["slots_over_tolerance"]=int((df.imbalance_kwh.abs()>SLOT_EPS_KWH+1e-5).sum())
                blocks=df.assign(block=df.t//4).groupby("block").agg(imbalance=("imbalance_kwh","sum"),
                        id_kw=("id_adjustment_kw","mean"))
                traded=blocks.id_kw.abs()>1e-3
                r["traded_blocks"]=int(traded.sum())
                r["traded_blocks_over_25kwh"]=int((traded & (blocks.imbalance.abs()>25.+1e-5)).sum())
                if episode_metrics is not None: r.update(episode_metrics(df))
                rows.append(r)
                if trace:
                    key=dict(controller=name,date=r["date"],day=day,activation_seed=seed)
                    folder=out.with_name(out.name+"_mpc")/str(r["date"])/f"{name}_seed{seed}"
                    folder.mkdir(parents=True,exist_ok=True)
                    decisions=agent.decisions if isinstance(agent,RiskAgent) else []
                    if isinstance(agent,RiskAgent):
                        start=env.day_start_index(day)
                        write_episode(folder,decisions,key,env._ts[start:start+env.episode_len],executed_steps=recs)
                        if isinstance(agent,DeliveryAgent): write_delivery_trace(folder,decisions,key,recs)
                        if additional_trace is not None: additional_trace(folder,decisions,key,recs)
                    slots=[d["gate_t"] for d in decisions]
                    actual=[dict(rec,**key,delivery_t=i,gate_t=max((t for t in slots if t<=i),default=None))
                            for i,rec in enumerate(recs)]
                    pd.DataFrame(actual).to_csv(folder/"executed_steps.csv",index=False)
                    steps.extend(actual)
                print(f"{r['date']} seed={seed} {name:20s} EUR={r['profit_eur']:.2f} adj={r['inventory_adjusted_eur']:.2f} "
                      f"abs_imb={r['absolute_imbalance_kwh']:.1f} kWh failures={r.get('solve_failures',0)}",flush=True)
            pd.DataFrame(rows).to_csv(out.with_suffix(".csv"),index=False)
            if trace: pd.DataFrame(steps).to_csv(out.with_name(out.name+"_steps.csv"),index=False)
    return pd.DataFrame(rows)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--days",type=int,default=8,help="0=all eligible validation days")
    p.add_argument("--seeds",type=int,default=1)
    p.add_argument("--smoke",action="store_true")
    p.add_argument("--mpc-trace",action="store_true")
    p.add_argument("--include-exp9",action="store_true",help="Include 9C/9D diagnostics with original baselines")
    p.add_argument("--xlsx",type=Path,default=ROOT/"data/manakidis/System_Imbalance_Forecasting_Sensitivity_Analysis_Data_2025.xlsx")
    args=p.parse_args()
    if args.days<0 or args.seeds<1: p.error("Invalid counts")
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
    names=BASELINES+("original_joint",)+(("9C_backed","9D_future") if args.include_exp9 else ())+tuple(CONFIGS)
    out=ROOT/"outputs"/f"exp10_validation_d{len(days)}_s{len(seeds)}_{'paired9' if args.include_exp9 else 'delivery'}"
    out.parent.mkdir(parents=True,exist_ok=True)
    print(f"Experiment 10 validation: {len(days)} days, seeds={seeds}, original D1, {names}",flush=True)
    df=evaluate(env,fs,clf,delta,lib,slib,value,soc,days,seeds,names,out,args.mpc_trace)
    metrics=["profit_eur","inventory_adjusted_eur","absolute_imbalance_kwh","id_abs_kwh",
             "id_spread_eur","physical_energy_eur","penalties_eur","shortfall_mwh",
             "final_soc","throughput_kwh","traded_blocks","traded_blocks_over_25kwh",
             "slots_over_tolerance","delivery_certified_solves","delivery_only_solves","solve_failures"]
    summary=df.groupby("controller",sort=False)[[k for k in metrics if k in df]].mean()
    print(summary.round(3).to_string())
    pairs=[("10A_point","original_joint"),("10B_scenario","10A_point"),("10C_future","10B_scenario")]
    if args.include_exp9:pairs += [("10B_scenario","9C_backed"),("10C_future","9D_future")]
    comparisons=[]
    for a,b in pairs:
        aa=df[df.controller==a].set_index(["day","activation_seed"]).sort_index()
        bb=df[df.controller==b].set_index(["day","activation_seed"]).sort_index()
        if not aa.index.equals(bb.index): raise RuntimeError("Unpaired comparison")
        comp=dict(a=a,b=b,**{k:float((aa[k]-bb[k]).mean()) for k in
            ("profit_eur","inventory_adjusted_eur","absolute_imbalance_kwh","id_spread_eur")})
        comparisons.append(comp); print(comp,flush=True)
    out.with_suffix(".json").write_text(json.dumps(dict(configurations=CONFIGS,
           slot_tolerance_kwh=SLOT_EPS_KWH,summary=json.loads(summary.reset_index().to_json(orient="records")),
           comparisons=comparisons),indent=2,allow_nan=False),encoding="utf-8")
    print(f"Saved {out}.csv and .json",flush=True)


if __name__=="__main__":
    main()
