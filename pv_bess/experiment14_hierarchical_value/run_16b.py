"""Nonlinear closed-loop value deployment and regularized slope fine-tuning."""
from __future__ import annotations
import argparse
from pathlib import Path
import numpy as np
import pandas as pd

from run_16 import (CalibratedAgent,NAMES,build_month,feasibility_ok,next_early_context)
from run_15a import ROOT,native_rollout,file_hash,write_json
from pv_bess_gym.benchmark.tasks import load_protocol,make_task_env
from features_stage2 import VintageFeatureSpace
from decision_calibration import load_models,inventory_adjusted_cash
from nonlinear_value import NonlinearAgent

TEACHER=(0.,0.,0.)
FROZEN16A=(0.,.5,.5)
ZERO=(0.,0.,0.,0.)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--models",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--xlsx",type=Path,default=ROOT/"data/manakidis/System_Imbalance_Forecasting_Sensitivity_Analysis_Data_2025.xlsx")
    p.add_argument("--train-per-month",type=int,default=2)
    p.add_argument("--seeds",type=int,default=1)
    p.add_argument("--slope-step",type=float,default=.03,help="EUR/kWh correction to low/high SOC slope groups")
    p.add_argument("--reg",type=float,default=2.)
    p.add_argument("--smoke",action="store_true")
    p.add_argument("--fast",action="store_true",help="Screen 5 fixed PWL gain configurations on 3 development origins, no slope search")
    p.add_argument("--fixed-all",action="store_true",help="Evaluate teacher and full pretrained/DFT models; no gain or slope calibration")
    p.add_argument("--confirm-per-month",type=int,default=None,help="Limit confirmation origins per month; default 2 in fast mode, all otherwise")
    args=p.parse_args()
    if sum(map(bool,(args.fast,args.smoke,args.fixed_all)))>1: p.error("Choose only one experiment mode")
    if args.confirm_per_month is not None and args.confirm_per_month<1: p.error("Invalid confirmation count")
    if args.fast:
        args.train_per_month=1
        if args.confirm_per_month is None: args.confirm_per_month=2
    if args.train_per_month<1 or args.seeds<1 or not np.isfinite([args.slope_step,args.reg]).all() or args.slope_step<=0 or args.reg<0:
        p.error("Invalid experiment parameters")
    models,m=load_models(args.models)
    if m["teacher"]!="causal-joint-downside-risk" or not m["feasibility_recovery"] or not m["dense_origins"]:
        raise ValueError("Expected Exp15E strong-cycling downside-risk teacher")
    proto_path=ROOT/"configs/journal.yaml"
    if file_hash(proto_path)!=m["protocol_sha256"] or file_hash(args.xlsx)!=m["workbook_sha256"]:
        raise RuntimeError("Dataset/protocol differs from Exp15E")
    proto=load_protocol(proto_path)
    seeds=proto["episode"]["activation_seeds"][:args.seeds]
    if len(seeds)!=args.seeds: p.error("Too many seeds")
    env=make_task_env("T1-Nominal",protocol=proto,c_thr_eur_mwh=m["degradation_eur_mwh"])
    fs=VintageFeatureSpace(env,96,args.xlsx)
    cap=env.plant.battery.e_max_kwh; common=m["seed_terminal_eur_kwh"]
    train_months=[] if args.fixed_all else ([3] if args.smoke else ([3,5,7] if args.fast else [3,4,5,6,7]))
    confirmation=[8] if args.smoke else [8,9]
    if m.get("seasonal_protocol"):
        if not args.fixed_all: p.error("Seasonal models require --fixed-all (no holdout tuning)")
        if args.seeds>len(m["seeds"]): p.error("Requested seeds not in seasonal archive")
        confirmation=sorted({r["month"] for r in m["origins"] if r["split"]=="validation"})
    args.out.mkdir(parents=True,exist_ok=False)
    meta=dict(complete=False,source=m["commit"],smoke=args.smoke,fast=args.fast,fixed_all=args.fixed_all,confirm_per_month=args.confirm_per_month,train_months=train_months,
              confirmation_months=confirmation,seeds=seeds,train_per_month=args.train_per_month,
              slope_step=args.slope_step,regularization=args.reg,common_salvage=common,
              source_models={n:file_hash(args.models/n) for n in ("models.json","intraday_model.json","d1_model.json","manifest.json")})
    write_json(args.out/"manifest.json",meta)
    archive=pd.read_csv(args.models/"labels.csv")
    archive=archive[np.isclose(archive.initial_soc,.5)].set_index(["origin","activation_seed"])
    banks={}; memo={}; rows=[]; summaries=[]

    def bank(month):
        if month not in banks:
            if m.get("seasonal_protocol"):
                from run_seasonal_values import seasonal_bank
                origins,value,caches,risk,_=seasonal_bank(env,fs,m,month)
                banks[month]=(origins,value,caches,risk)
            else: banks[month]=build_month(env,fs,proto,m,month)
        return banks[month]

    def evaluate(mode,gains,shifts,split):
        gains=tuple(gains); shifts=tuple(shifts)
        key=(mode,gains,shifts,split)
        if key in memo: return memo[key]
        tag=mode+"_"+"_".join(f"{n}{a:g}" for n,a in zip(NAMES,gains))+"_slopes_"+"_".join(f"{x:g}" for x in shifts)
        res=[]
        for month in train_months if split=="train" else confirmation:
            origins,value,caches,risk=bank(month)
            if args.smoke: origins=origins[:1]
            elif split=="train":
                origins=[origins[i] for i in np.linspace(0,len(origins)-1,min(args.train_per_month,len(origins)),dtype=int)]
            elif args.confirm_per_month is not None:
                origins=[origins[i] for i in np.linspace(0,len(origins)-1,min(args.confirm_per_month,len(origins)),dtype=int)]
            for r in origins:
                for seed in seeds:
                    agents=[]
                    def agent_for(day,incoming):
                        cls=NonlinearAgent if mode=="pwl" else CalibratedAgent
                        extra=dict(shifts=shifts) if mode=="pwl" else {}
                        a=cls(env,fs,caches[day],[],"original",True,True,value,.5,25.,
                            backed_trade=True,rt_tracking="all",imbalance_reward=False,downside_cache=risk,
                            midnight_value=common,feasibility_recovery=True,
                            cycling_penalty_eur_mwh=m["cycling_penalty_eur_mwh"],day=day,
                            gains=gains,models=models,
                            early_context=next_early_context(env,fs,day) if gains[1] or any(shifts[:2]) else None,**extra)
                        a.config.reserve_buffer_mode="proportional"; a.config.feasibility_recovery=True
                        a.config.terminal_energy_value_eur_per_kwh=common
                        a.config.throughput_penalty_eur_mwh+=m["degradation_eur_mwh"]
                        agents.append(a); return a
                    folder=args.out/"runs"/split/tag/r["origin"]/f"seed{seed}"
                    folder.mkdir(parents=True,exist_ok=False)
                    result=native_rollout(env,r["days"],seed,.5,agent_for,folder)
                    for i,a in enumerate(agents,1):
                        pd.DataFrame(a.calibration_records).to_csv(folder/f"calibration_{i}.csv",index=False)
                    row=dict(split=split,month=month,tag=tag,mode=mode,origin=r["origin"],seed=seed,
                             **dict(zip(NAMES,gains)),**dict(zip(("v1_low","v1_high","v3_low","v3_high"),shifts)),
                             days=len(r["days"]),adjusted_eur=inventory_adjusted_cash(result,.5,cap,common),
                             feasible=feasibility_ok(result),**result)
                    if mode=="linear" and gains==TEACHER and (r["origin"],seed) in archive.index:
                        ref=archive.loc[(r["origin"],seed)]
                        for col,tol in (("native_cash_eur",.1),("native_final_soc",.001),
                                        ("native_abs_imbalance_kwh",1.),("native_ac_throughput_kwh",1.)):
                            if abs(result[col]-ref[col])>tol:
                                raise RuntimeError(f"Teacher parity failed {r['origin']} {col}")
                    res.append(row);rows.append(row)
                    pd.DataFrame(rows).to_csv(args.out/"rollouts.csv",index=False)
                    print(f"{split} {r['origin']} {tag} adjusted={row['adjusted_eur']:.2f} feasible={row['feasible']}",flush=True)
        df=pd.DataFrame(res)
        score=float((df.adjusted_eur/df.days).mean())
        penalty=args.reg*(sum((g-1.)**2 for g in gains)+sum((s/args.slope_step)**2 for s in shifts))
        summary=dict(split=split,tag=tag,mode=mode,n=len(df),adjusted_eur_day=score,
                     regularized_eur_day=score-penalty,feasible=bool(df.feasible.all()))
        for col in ("native_cash_eur","native_ac_throughput_kwh","native_abs_imbalance_kwh",
                    "native_curtailed_kwh","native_shortfall_mwh","native_planned_sidc_abs_imbalance_kwh",
                    "native_solve_failures","native_dispatch_failures","native_d1_fallback"):
            summary[col+"_day"]=float((df[col]/df.days).mean())
        memo[key]=summary;summaries.append(summary)
        pd.DataFrame(summaries).to_csv(args.out/"summary.csv",index=False)
        return summary

    if args.fixed_all:
        evaluate("linear",TEACHER,ZERO,"confirmation")
        evaluate("pwl",(1.,1.,1.),ZERO,"confirmation")
        meta.update(complete=True,selected_gains=dict(zip(NAMES,(1.,1.,1.))),selected_slope_shifts=ZERO)
        write_json(args.out/"manifest.json",meta)
        print(pd.DataFrame(summaries).to_string(index=False),flush=True)
        return
    evaluate("linear",TEACHER,ZERO,"train")
    evaluate("linear",FROZEN16A,ZERO,"train")
    # Full PWL deployment, plus model ablations, and calibrated slope groups.
    candidates=[((1.,1.,1.),ZERO),((0.,1.,0.),ZERO),((0.,0.,1.),ZERO),
                ((1.,0.,0.),ZERO),(FROZEN16A,ZERO)]
    def objective(q):
        g,s=q
        r=evaluate("pwl",g,s,"train")
        return r["regularized_eur_day"] if r["feasible"] else -np.inf
    if args.smoke: candidates=candidates[:2]
    best=max(candidates,key=objective)
    if not args.smoke and not args.fast:
        # Coordinate sweep on each model gain, then each slope group.
        for i in range(3):
            trials=[best]
            for a in (0.,.5,1.):
                g=list(best[0]);g[i]=a;trials.append((tuple(g),best[1]))
            best=max(trials,key=objective)
        for i in range(4):
            # Do not silently activate a disabled value function with a tilt.
            if not best[0][1 if i<2 else 0]: continue
            trials=[best]
            for d in (-args.slope_step,0.,args.slope_step):
                s=list(best[1]);s[i]=d;trials.append((best[0],tuple(s)))
            best=max(trials,key=objective)
    if not np.isfinite(objective(best)): raise RuntimeError("No feasible PWL candidate")
    write_json(args.out/"frozen_parameters.json",dict(gains=dict(zip(NAMES,best[0])),
        slope_shifts_eur_kwh=best[1],selection="screened development origins" if args.fast else "March-July development",score=evaluate("pwl",*best,"train")))
    for mode,g,s in (("linear",TEACHER,ZERO),("linear",FROZEN16A,ZERO),
                      ("pwl",(1.,1.,1.),ZERO),("pwl",*best)):
        evaluate(mode,g,s,"confirmation")
    meta.update(complete=True,selected_gains=dict(zip(NAMES,best[0])),selected_slope_shifts=best[1])
    write_json(args.out/"manifest.json",meta)
    print(pd.DataFrame(summaries).to_string(index=False),flush=True)


if __name__=="__main__":
    main()

