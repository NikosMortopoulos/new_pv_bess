"""Experiment 15A/B/C/E: learn midnight, intraday and D1 continuation values.

No learned controller is deployed by this experiment. Train March-July; validate
August-September; never use October-December or protocol held-out days.
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
from pathlib import Path
import subprocess
import sys
import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
sys.path.insert(0,str(ROOT/"experiment5_regime_aware"))
from run_14a import native_rollout, select_window, write_json, file_hash
from pv_bess_gym.benchmark.tasks import load_protocol, make_task_env, split_days
from features_stage2 import VintageFeatureSpace
from run_baseline_seasonal_audit import fit_for_block
from run_exp8_joint import cache_day
from run_exp6_native import PilotAgent
from imbalance_downside import fit_training_spreads, downside_statistics, directional_penalties

TEACHERS=("causal-joint-downside-risk","causal-joint-rt-all","causal-joint-cf-redistribute")
CONTEXTS=("midnight_t70","early48h")
MONTHS=(3,4,5,6,7,8,9)


def select_origins(env,proto,horizon,train_count,val_count):
    """Fixed calendar sampling; disjoint consecutive-day windows per split."""
    result=[]
    for month in MONTHS:
        split="train" if month<=7 else "validation"
        pool=set(split_days(env,split,proto))
        candidates=[]
        last_end=None
        for day in sorted(pool):
            date=dt.date.fromisoformat(str(env.day_date(day)))
            if date.month!=month or (last_end is not None and date<=last_end):
                continue
            try:
                days=select_window(env,date.isoformat(),horizon)
            except ValueError:
                continue
            if not all(d in pool and dt.date.fromisoformat(str(env.day_date(d))).month==month for d in days):
                continue
            candidates.append((date.isoformat(),days))
            last_end=date+dt.timedelta(days=horizon-1)
        count=train_count if split=="train" else val_count
        if count==0: count=len(candidates)  # all disjoint eligible windows
        if count<1 or len(candidates)<count:
            raise RuntimeError(f"Too few disjoint eligible windows for month {month}: {len(candidates)} < {count}")
        for i in np.linspace(0,len(candidates)-1,count,dtype=int):
            date,days=candidates[i]
            result.append(dict(origin=date,month=month,split=split,days=days))
    return result


def summarize_visible(values,prefix):
    """Publication-gated forecast summaries. Missing is not zero."""
    a=np.asarray(values,float)
    result={prefix+"_coverage":float(np.isfinite(a).mean())}
    def mean(x):
        x=x[np.isfinite(x)]
        return float(x.mean()) if len(x) else np.nan
    f=a[np.isfinite(a)]
    result.update({prefix+"_mean":mean(a),prefix+"_std":float(f.std()) if len(f) else np.nan,
                   prefix+"_min":float(f.min()) if len(f) else np.nan,
                   prefix+"_max":float(f.max()) if len(f) else np.nan})
    for i,chunk in enumerate(np.array_split(a,4)):
        result[f"{prefix}_q{i}"]=mean(chunk)
    return result


def context_row(fs,env,day,kind):
    """Only ask Stage 2 vintage selectors for values published by cutoff.

    early48h is a conservative earlier-information diagnostic, not yet
    the exact D-1 control timestamp for a prior delivery day's terminal.
    """
    s=int(env.day_start_index(day)); absolute=s+np.arange(fs.L)
    start=fs._delivery_ts[s]
    cutoff=(start-pd.Timedelta(hours=48) if kind=="early48h"
            else fs.decision_time(s,0))
    date=dt.date.fromisoformat(str(env.day_date(day)))
    angle=2*np.pi*(date.timetuple().tm_yday-1)/365
    out=dict(doy_sin=float(np.sin(angle)),doy_cos=float(np.cos(angle)),
             weekend=float(date.weekday()>=5))
    for name,val in zip(("dam","cup","cdn","id_spread"),fs._market_values(absolute,cutoff)):
        out.update(summarize_visible(val,name))
    out.update(summarize_visible(fs._pv_values(absolute,cutoff),"pv"))
    # Same delivery-slot lags: only market values that have publication sidecars.
    for lag in (3,7):
        ix=absolute-lag*fs.L
        a=np.full(fs.L,np.nan) if ix[0]<0 else fs._market_values(ix,cutoff)[0]
        out.update(summarize_visible(a,f"dam_lag{lag}"))
    return dict(origin=str(env.day_date(day)),context=kind,cutoff=str(cutoff),**out)


def fit_ridge_curve(X,Y,alpha):
    """One regularized multi-output relative-value curve per information vintage.

    Impute and standardize from training origins only. Each output is a SOC knot.
    No enforced monotonicity: charging headroom can have positive value.
    """
    X=np.asarray(X,float); Y=np.asarray(Y,float)
    if X.ndim!=2 or Y.ndim!=2 or len(X)!=len(Y) or len(X)<2 or not np.isfinite(Y).all() or alpha<=0:
        raise ValueError("Invalid training matrix")
    median=np.array([np.median(c[np.isfinite(c)]) if np.isfinite(c).any() else 0. for c in X.T])
    X=np.where(np.isfinite(X),X,median)
    mean=X.mean(axis=0); scale=X.std(axis=0); scale[scale<1e-10]=1.
    Z=(X-mean)/scale; intercept=Y.mean(axis=0)
    # Choose the smaller equivalent ridge system for dense seasonal labels.
    if Z.shape[0]<=Z.shape[1]:
        coef=Z.T@np.linalg.solve(Z@Z.T+alpha*np.eye(len(Z)),Y-intercept)
    else:
        coef=np.linalg.solve(Z.T@Z+alpha*np.eye(Z.shape[1]),Z.T@(Y-intercept))
    return dict(median=median.tolist(),mean=mean.tolist(),scale=scale.tolist(),
                intercept=intercept.tolist(),coef=coef.tolist(),alpha=float(alpha))


def predict_curve(model,X,ref_index):
    X=np.asarray(X,float); median=np.asarray(model["median"])
    Z=(np.where(np.isfinite(X),X,median)-np.asarray(model["mean"]))/np.asarray(model["scale"])
    Y=np.asarray(model["intercept"])+Z@np.asarray(model["coef"])
    return Y-Y[:,ref_index,None]


def fit_and_evaluate(labels,contexts,socs,capacity,alpha,salvage,out):
    # Average common-seed relative labels per origin; do not treat SOC/seed
    # replicates as independent dates.
    y=labels.groupby(["origin","split","initial_soc"])["relative_value_eur"].mean().unstack()
    y=y.reindex(columns=socs)
    if y.isna().any().any():
        raise RuntimeError("Incomplete SOC curve")
    ref=int(np.flatnonzero(np.isclose(socs,.5))[0])
    rows=[]; slopes=[]; metrics=[]; models={}
    for kind in CONTEXTS:
        c=contexts[contexts.context==kind].set_index("origin")
        cols=[col for col in c.columns if col not in ("context","cutoff")]
        X=c.loc[y.index.get_level_values("origin"),cols].to_numpy(float)
        Y=y.to_numpy(float); train=y.index.get_level_values("split")=="train"; val=~train
        model=fit_ridge_curve(X[train],Y[train],alpha)
        model.update(feature_names=cols,soc_knots=list(socs),reference_soc=.5,
                     energy_capacity_kwh=capacity,context=kind,teacher=str(labels.teacher.iloc[0]),
                     horizon_days=int(labels.horizon_days.iloc[0]),seed_terminal_eur_kwh=salvage)
        models[kind]=model
        preds={"ridge":predict_curve(model,X,ref),
               "mean_curve":np.broadcast_to(Y[train].mean(axis=0),Y.shape),
               "linear_salvage":np.broadcast_to(salvage*capacity*(np.asarray(socs)-.5),Y.shape)}
        for name,P in preds.items():
            for split,mask in (("train",train),("validation",val)):
                error=P[mask]-Y[mask]
                nonref=np.arange(len(socs))!=ref
                ds=np.diff(np.asarray(socs))*capacity
                actual_slope=np.diff(Y[mask],axis=1)/ds
                pred_slope=np.diff(P[mask],axis=1)/ds
                metrics.append(dict(context=kind,model=name,split=split,n_origins=int(mask.sum()),
                    relative_mae_eur=float(np.abs(error[:,nonref]).mean()),
                    relative_rmse_eur=float(np.sqrt((error[:,nonref]**2).mean())),
                    marginal_mae_eur_kwh=float(np.abs(pred_slope-actual_slope).mean()),
                    marginal_sign_accuracy=float((np.sign(pred_slope)==np.sign(actual_slope)).mean())))
            for i,(date,split) in enumerate(y.index):
                for j,soc in enumerate(socs):
                    rows.append(dict(context=kind,model=name,origin=date,split=split,initial_soc=soc,
                        actual_relative_eur=Y[i,j],predicted_relative_eur=P[i,j]))
                for j,(lo,hi) in enumerate(zip(socs[:-1],socs[1:])):
                    de=(hi-lo)*capacity
                    a=(Y[i,j+1]-Y[i,j])/de; b=(P[i,j+1]-P[i,j])/de
                    slopes.append(dict(context=kind,model=name,origin=date,split=split,
                        soc_left=lo,soc_right=hi,actual_net_energy_value_eur_kwh=a,
                        predicted_net_energy_value_eur_kwh=b,
                        predicted_preferred_direction="more_stored_energy" if b>0 else "more_empty_space" if b<0 else "neutral"))
    write_json(out/"models.json",models)
    pd.DataFrame(rows).to_csv(out/"predictions.csv",index=False)
    pd.DataFrame(slopes).to_csv(out/"marginal_predictions.csv",index=False)
    m=pd.DataFrame(metrics);m.to_csv(out/"metrics.csv",index=False)
    print(m[m.split=="validation"].to_string(index=False),flush=True)


def predictor_raw(model,X):
    X=np.asarray(X,float); med=np.asarray(model["median"])
    Z=(np.where(np.isfinite(X),X,med)-np.asarray(model["mean"]))/np.asarray(model["scale"])
    return np.asarray(model["intercept"])+Z@np.asarray(model["coef"])


def d1_context(env,agent_for,day,seed):
    """Use exactly the observation available to the teacher's D1 planner."""
    a=agent_for(day,.5); a.reset()
    obs,_=env.reset(options={"day":int(day),"soc_init":.5,"activation_seed":int(seed)})
    out={}
    for name,val in (("pv",a._episode_forecast_pv_kw(obs)),("dam",a._episode_dam_prices(obs))):
        out.update(summarize_visible(val,"d1_"+name))
    for name,val in zip(("cup","cdn"),a._episode_afrr_cap_prices(obs)):
        out.update(summarize_visible(val,"d1_"+name))
    return out


def d1_example(folder,origin,split,seed,soc,variant,context):
    daily=pd.read_csv(folder/"native_daily.csv").iloc[0]
    steps=pd.read_csv(folder/"native_steps_1.csv")
    if daily.get("d1_fallback",0):
        # Fallback plans are not certified by the D1 optimizer.
        return None
    dam=steps.dam_position_kw.to_numpy(float)
    out=dict(origin=origin,split=split,activation_seed=seed,variant=variant,initial_soc=soc,
        downstream_eur=float(daily.profit_eur-daily.dam_eur-daily.afrr_capacity_eur),
        final_soc=float(daily.final_soc),solve_failures=int(daily.get("solve_failures",0)),
        realized_abs_imbalance_kwh=float(daily.absolute_imbalance_kwh),
        realized_throughput_kwh=float(daily.throughput_kwh),
        realized_shortfall_mwh=float(daily.shortfall_mwh),
        cap_up_kw=float(steps.cap_up_commit_kw.iloc[0]),cap_down_kw=float(steps.cap_down_commit_kw.iloc[0]),
        **context,**summarize_visible(dam,"schedule"))
    # Retain delivery-time structure of the commercial plan.
    out.update({f"schedule_h{i:02d}":float(x.mean()) for i,x in enumerate(np.array_split(dam,24))})
    return out


def intraday_context(env,fs,agent,obs,day,t):
    """Gate information only; exclude intervened energy from context."""
    x,_=fs.block_features(env.day_start_index(day),t,fs.L)
    out=dict(slot=float(t),current_pv_kw=float(obs["physical"][2]),
        cap_up_kw=float(agent._d1_cap_up_kw),cap_down_kw=float(agent._d1_cap_down_kw))
    for name in ("pv_fc_t","dam_t","cup_t","cdn_t","id_spread_t"):
        out.update(summarize_visible(x[:,fs.feat_names.index(name)],name))
    pos=np.asarray(agent._day_ahead_schedule[t:],float)+np.asarray(env.id_adjustment_profile_kw[t:],float)
    out.update(summarize_visible(pos,"position"))
    out.update(summarize_visible(pos[:env.intraday_gate_steps],"locked_position"))
    # Use the same causal price forecast cache as the deployed teacher.
    dam,spread=agent.forecast_cache[(int(env._i0),t)]
    out.update(summarize_visible(dam[:len(spread)]+spread,"imb_signal"))
    from run_native_mpc import observed_activation_kw
    out["observed_activation_kw"]=float(observed_activation_kw(env,np.asarray(obs["physical"],float),
            agent._d1_cap_up_kw,agent._d1_cap_down_kw))
    return out


def intraday_branch(env,fs,agent_for,day,seed,t_branch,soc,baseline,tail):
    """Replay the same prefix; intervene only at an actual joint-MPC gate."""
    a=agent_for(day,.5); a.reset()
    obs,_=env.reset(options={"day":int(day),"soc_init":.5,"activation_seed":int(seed)})
    suffix=0.; context=None; before=None
    abs_imbalance=throughput=shortfall=0.
    for t in range(env.episode_len):
        if t==t_branch:
            before=float(obs["physical"][0])
            context=intraday_context(env,fs,a,obs,day,t)
            env.battery.soc=float(soc)
            obs=env._get_obs()
            if not np.isclose(float(obs["physical"][0]),soc,atol=1e-5):
                raise RuntimeError("SOC intervention did not reach observation")
        obs,reward,terminated,truncated,info=env.step(a.act(obs))
        if t<t_branch:
            ref=baseline.iloc[t]
            if (not np.isclose(float(env.battery.soc),float(ref.soc),atol=2e-5) or
                not np.isclose(float(reward),float(ref.reward),atol=1e-4) or
                not np.isclose(float(info["scheduled_position_kw"]),float(ref.scheduled_position_kw),atol=1e-3)):
                raise RuntimeError(f"Prefix replay mismatch at slot {t}")
        else:
            suffix+=float(reward-info["dam_eur"]-info["afrr_capacity_eur"])
            abs_imbalance+=abs(float(info["imbalance_kwh"]))
            throughput+=float(info["throughput_kwh"])
            shortfall+=float(info["shortfall_mwh"])
        if bool(terminated or truncated)!=(t==env.episode_len-1):
            raise RuntimeError("Incomplete intraday branch")
    final=float(env.battery.soc)
    return dict(initial_soc=soc,observed_prebranch_soc=before,final_soc=final,
        suffix_value_eur=suffix+tail*env.plant.battery.e_max_kwh*final,
        solve_failures=int(a.solve_failures),realized_abs_imbalance_kwh=abs_imbalance,
        realized_throughput_kwh=throughput,realized_shortfall_mwh=shortfall),context


def collect_extra(env,fs,agent_for,r,seeds,socs,args,extra):
    day=r["days"][0]; origin=r["origin"]; split=r["split"]
    variants=(("reserve25",.25,None),("terminal050",None,.05),("terminal180",None,.18))
    if args.smoke: variants=variants[:1]
    for seed in seeds:
        context=d1_context(env,agent_for,day,seed)
        for soc in socs:
            folder=args.out/"runs"/origin/f"seed{seed}_soc{soc:g}"
            row=d1_example(folder,origin,split,seed,soc,"reference",context)
            if row is not None: extra["d1"].append(row)
        for name,cap,terminal in variants:
            def variant_agent(d,incoming):
                a=agent_for(d,incoming)
                if cap is not None:
                    a.config.reserve_max_fraction=cap
                    a.reserve_power_cap_kw=cap*a.battery_cfg.p_pcs_kw
                if terminal is not None:
                    a.config.terminal_energy_value_eur_per_kwh=terminal
                return a
            folder=args.out/"d1_variants"/origin/f"seed{seed}_{name}"
            folder.mkdir(parents=True,exist_ok=False)
            native_rollout(env,[day],seed,.5,variant_agent,folder)
            row=d1_example(folder,origin,split,seed,.5,name,context)
            if row is not None: extra["d1"].append(row)
        baseline=pd.read_csv(args.out/"runs"/origin/f"seed{seed}_soc0.5"/"native_steps_1.csv")
        for t in args.intraday_slots:
            group=[]; features=None
            for soc in args.intraday_soc_grid:
                branch,ctx=intraday_branch(env,fs,agent_for,day,seed,t,soc,baseline,args.seed_terminal_eur_kwh)
                if features is None: features=ctx
                else:
                    if not np.allclose(list(features.values()),list(ctx.values()),equal_nan=True,atol=1e-5):
                        raise RuntimeError("Counterfactual branch contexts differ")
                group.append(dict(origin=origin,split=split,activation_seed=seed,branch_slot=t,**branch))
            ref=next(x["suffix_value_eur"] for x in group if x["initial_soc"]==.5)
            for x in group: x["relative_value_eur"]=x["suffix_value_eur"]-ref
            extra["intraday"].extend(group)
            extra["intraday_context"].append(dict(origin=origin,split=split,activation_seed=seed,branch_slot=t,**features))
        print(f"extra values {split} {origin} seed={seed}: D1 variants + intraday branches complete",flush=True)
    for name,rows in extra.items():
        pd.DataFrame(rows).to_csv(args.out/f"{name}_labels.csv",index=False)


def fit_extra(extra,args,capacity):
    # A whole origin stays in one chronological split, including all SOCs,
    # branch times, plan variants and activation seeds.
    out=args.out; metrics=[]
    labels=pd.DataFrame(extra["intraday"]); ctx=pd.DataFrame(extra["intraday_context"])
    keys=["origin","split","activation_seed","branch_slot"]
    y=labels.pivot(index=keys,columns="initial_soc",values="relative_value_eur").reindex(columns=args.intraday_soc_grid)
    X=ctx.set_index(keys).loc[y.index]; cols=list(X.columns)
    train=y.index.get_level_values("split")=="train"; Y=y.to_numpy(float)
    ref=args.intraday_soc_grid.index(.5)
    model=fit_ridge_curve(X.to_numpy(float)[train],Y[train],args.ridge_alpha)
    model.update(feature_names=cols,soc_knots=args.intraday_soc_grid,reference_soc=.5,
                 teacher=args.teacher,target="remaining in-day native cash excluding DAM and capacity, plus linear tail salvage")
    write_json(out/"intraday_model.json",model)
    slot=y.index.get_level_values("branch_slot")
    slot_mean=np.stack([Y[train & (slot==t)].mean(axis=0) for t in slot])
    write_json(out/"intraday_time_mean.json",dict(soc_knots=args.intraday_soc_grid,
        values_by_slot={str(int(t)):Y[train & (slot==t)].mean(axis=0).tolist() for t in sorted(set(slot))}))
    preds={"ridge":predict_curve(model,X.to_numpy(float),ref),"time_mean_curve":slot_mean,
           "mean_curve":np.broadcast_to(Y[train].mean(axis=0),Y.shape),
           "linear_salvage":np.broadcast_to(args.seed_terminal_eur_kwh*capacity*(np.asarray(args.intraday_soc_grid)-.5),Y.shape)}
    rows=[]; slopes=[]
    for name,P in preds.items():
        for split,mask in (("train",train),("validation",~train)):
            ns=np.arange(Y.shape[1])!=ref
            slope=np.diff(Y[mask],axis=1)/(capacity*np.diff(args.intraday_soc_grid))
            ps=np.diff(P[mask],axis=1)/(capacity*np.diff(args.intraday_soc_grid))
            metrics.append(dict(value="intraday",model=name,split=split,n_contexts=int(mask.sum()),
                n_origins=len(set(y.index.get_level_values("origin")[mask])),
                mae_eur=float(np.abs(P[mask][:,ns]-Y[mask][:,ns]).mean()),
                marginal_mae_eur_kwh=float(np.abs(ps-slope).mean()),
                marginal_sign_accuracy=float((np.sign(ps)==np.sign(slope)).mean())))
        for i,k in enumerate(y.index):
            for j,soc in enumerate(args.intraday_soc_grid):
                rows.append(dict(zip(keys,k),model=name,initial_soc=soc,actual_relative_eur=Y[i,j],predicted_relative_eur=P[i,j]))
            for j,(lo,hi) in enumerate(zip(args.intraday_soc_grid[:-1],args.intraday_soc_grid[1:])):
                de=capacity*(hi-lo)
                slopes.append(dict(zip(keys,k),model=name,soc_left=lo,soc_right=hi,
                    actual_net_energy_value_eur_kwh=(Y[i,j+1]-Y[i,j])/de,
                    predicted_net_energy_value_eur_kwh=(P[i,j+1]-P[i,j])/de))
    pd.DataFrame(rows).to_csv(out/"intraday_predictions.csv",index=False)
    pd.DataFrame(slopes).to_csv(out/"intraday_marginal_predictions.csv",index=False)
    d=pd.DataFrame(extra["d1"])
    ignore={"origin","split","activation_seed","variant","downstream_eur","final_soc","solve_failures",
            "realized_abs_imbalance_kwh","realized_throughput_kwh","realized_shortfall_mwh"}
    cols=[c for c in d if c not in ignore]
    train=d.split.eq("train").to_numpy()
    X=d[cols].to_numpy(float); Y=d[["downstream_eur"]].to_numpy(float)
    model=fit_ridge_curve(X[train],Y[train],args.ridge_alpha)
    model.update(feature_names=cols,teacher=args.teacher,
        target="first-day downstream native cash excluding DAM and reserve capacity; includes degradation; excludes terminal value")
    write_json(out/"d1_model.json",model)
    d["predicted_downstream_eur"]=predictor_raw(model,X)[:,0]
    pairkeys=["origin","split","activation_seed","initial_soc"]
    ref=d[d.variant=="reference"][pairkeys+["downstream_eur","predicted_downstream_eur"]]
    paired=d.merge(ref,on=pairkeys,suffixes=("","_reference"),validate="many_to_one")
    paired=paired[paired.variant!="reference"].copy()
    paired["actual_delta_eur"]=paired.downstream_eur-paired.downstream_eur_reference
    paired["predicted_delta_eur"]=paired.predicted_downstream_eur-paired.predicted_downstream_eur_reference
    paired.to_csv(out/"d1_paired_predictions.csv",index=False)
    d.to_csv(out/"d1_predictions.csv",index=False)
    for split in ("train","validation"):
        x=paired[paired.split==split]
        if x.empty: continue
        a=x.actual_delta_eur; b=x.predicted_delta_eur
        metrics.append(dict(value="d1_flexibility",model="ridge",split=split,n_contexts=len(x),
            n_origins=x.origin.nunique(),mae_eur=float(np.abs(a-b).mean()),
            marginal_sign_accuracy=float((np.sign(a)==np.sign(b)).mean())))
        metrics.append(dict(value="d1_flexibility",model="zero_delta",split=split,n_contexts=len(x),
            n_origins=x.origin.nunique(),mae_eur=float(np.abs(a).mean())))
    m=pd.DataFrame(metrics);m.to_csv(out/"extra_value_metrics.csv",index=False)
    print(m.to_string(index=False),flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--teacher",choices=TEACHERS,default=TEACHERS[0])
    p.add_argument("--horizon",type=int,choices=[1,2,3],default=2)
    p.add_argument("--train-per-month",type=int,default=4,help="0 selects every disjoint eligible window")
    p.add_argument("--val-per-month",type=int,default=4,help="0 selects every disjoint eligible window")
    p.add_argument("--soc-grid",type=float,nargs="+",default=[.05,.2,.35,.5,.65,.8,.95])
    p.add_argument("--seeds",type=int,default=1)
    p.add_argument("--degradation-eur-mwh",type=float,default=20.)
    p.add_argument("--cycling-penalty-eur-mwh",type=float,default=0.,help="Additional MPC regularization, not settled degradation")
    p.add_argument("--seed-terminal-eur-kwh",type=float,default=.10626)
    p.add_argument("--ridge-alpha",type=float,default=20.)
    p.add_argument("--xlsx",type=Path,default=ROOT/"data/manakidis/System_Imbalance_Forecasting_Sensitivity_Analysis_Data_2025.xlsx")
    p.add_argument("--feasible-mpc",action="store_true",help="Opt-in Exp15C native-transition feasibility fixes")
    p.add_argument("--dense-origins",action="store_true",help="Allow prior completed train dates in causal forecast fit; still exclude current block and validation/test")
    p.add_argument("--feasibility-audit",action="store_true",help="Paired original/fixed teacher audit on validation days, no value fitting")
    p.add_argument("--all-values",action="store_true",help="Collect and train intraday and D1 flexibility values too")
    p.add_argument("--intraday-slots",type=int,nargs="+",default=[24,48,72])
    p.add_argument("--intraday-soc-grid",type=float,nargs="+",default=[.05,.275,.5,.725,.95])
    p.add_argument("--smoke",action="store_true",help="One origin/month, three SOCs, one delivery day; pipeline test only")
    args=p.parse_args()
    if args.feasibility_audit and (args.all_values or args.dense_origins):
        p.error("Audit is separate from value training and dense forecasts")
    if args.smoke:
        args.train_per_month=args.val_per_month=args.horizon=1
        args.soc_grid=[.05,.5,.95]
        args.intraday_slots=[48]; args.intraday_soc_grid=[.05,.5,.95]
    socs=sorted(set(args.soc_grid))
    args.intraday_soc_grid=sorted(set(args.intraday_soc_grid))
    if args.all_values and (len(args.intraday_soc_grid)<3 or .5 not in args.intraday_soc_grid or not np.isfinite(args.intraday_soc_grid).all() or not all(0<t<96 and t%2==0 for t in args.intraday_slots) or len(set(args.intraday_slots))!=len(args.intraday_slots)):
        p.error("Invalid intraday SOC grid or branch slots (must be reoptimization gates)")
    if (len(socs)<3 or not np.isfinite(socs).all() or .5 not in socs or
        min(args.train_per_month,args.val_per_month)<0 or args.seeds<1 or
        not np.isfinite([args.degradation_eur_mwh,args.cycling_penalty_eur_mwh,args.seed_terminal_eur_kwh,args.ridge_alpha]).all() or
        min(args.degradation_eur_mwh,args.cycling_penalty_eur_mwh,args.seed_terminal_eur_kwh)<0 or args.ridge_alpha<=0):
        p.error("Invalid SOC, counts, degradation or model parameters")
    proto=load_protocol(ROOT/"configs/journal.yaml")
    env=make_task_env("T1-Nominal",protocol=proto,c_thr_eur_mwh=args.degradation_eur_mwh)
    bat=env.plant.battery
    if not bat.soc_min<=socs[0]<=socs[-1]<=bat.soc_max or env.episode_len!=96:
        p.error("SOC outside native limits or unexpected episode length")
    if args.all_values and not bat.soc_min<=args.intraday_soc_grid[0]<=args.intraday_soc_grid[-1]<=bat.soc_max:
        p.error("Intraday SOC outside native limits")
    seeds=proto["episode"]["activation_seeds"][:args.seeds]
    if len(seeds)!=args.seeds: p.error("Not enough activation seeds")
    fs=VintageFeatureSpace(env,96,args.xlsx)
    origins=select_origins(env,proto,args.horizon,args.train_per_month,args.val_per_month)
    excluded={d for r in origins for d in r["days"]}
    args.out.mkdir(parents=True,exist_ok=False)
    try: commit=subprocess.check_output(["git","rev-parse","HEAD"],cwd=ROOT,text=True).strip()
    except (OSError,subprocess.CalledProcessError): commit=None
    meta=dict(complete=False,commit=commit,teacher=args.teacher,origins=origins,soc_grid=socs,
        seeds=seeds,horizon_days=args.horizon,degradation_eur_mwh=args.degradation_eur_mwh,
        cycling_penalty_eur_mwh=args.cycling_penalty_eur_mwh,
        in_day_total_throughput_penalty_eur_mwh=args.degradation_eur_mwh+args.cycling_penalty_eur_mwh,
        cycling_penalty_accounting="MPC objective regularization only; realized cash labels use native degradation, not additional penalty",
        seed_terminal_eur_kwh=args.seed_terminal_eur_kwh,midnight_context="T-70min publication gated",
        early_context="48h before delivery day; diagnostic, not exact D1 gate",
        label="realized native cash over consecutive days + linear tail salvage; relative to SOC .5 under same seed/origin; no initial energy subtraction",
        teacher_policy="linear seed terminal reward in original D1 and in-day MPC; learned models not deployed",
        protocol_sha256=file_hash(ROOT/"configs/journal.yaml"),workbook_sha256=file_hash(args.xlsx),
        feasibility_recovery=args.feasible_mpc,feasibility_audit=args.feasibility_audit,dense_origins=args.dense_origins,
        all_values=args.all_values,intraday_slots=args.intraday_slots,intraday_soc_grid=args.intraday_soc_grid,
        d1_target="same-day downstream actual cash excluding DAM and reserve capacity, no terminal salvage",
        intraday_target="replayed prefix then SOC intervention at a reoptimization gate; remaining controllable native cash plus linear tail salvage",fit={})
    write_json(args.out/"manifest.json",meta)
    features=[]; rows=[]
    extra={"d1":[],"intraday":[],"intraday_context":[]}
    audit_rows=[]
    for month in MONTHS:
        block=[r for r in origins if r["month"]==month]
        if args.feasibility_audit and month<=7: continue
        days=sorted({d for r in block for d in r["days"]})
        # A dense sample of label dates leaves too few separate historical
        # forecast dates. Prior completed TRAIN dates may be reused by the
        # causal forecaster; the block cutoff and 14-day purge still apply.
        forecast_excluded=set(days) if args.dense_origins else excluded
        clf,delta,value,fit_meta=fit_for_block(env,fs,proto,days,forecast_excluded)
        meta["fit"][str(month)]=fit_meta
        regime_trace={}
        caches={d:cache_day(fs,clf,delta,env,d,regime_trace=regime_trace) for d in days}
        train_set=set(fit_meta["train_dates"])
        train=[d for d in sorted(split_days(env,"train",proto)) if env.day_date(d) in train_set]
        if len(train)!=len(train_set): raise RuntimeError("Teacher training split mismatch")
        samples=fit_training_spreads(fs,train,env.day_start_index)
        risk_cache={}
        for cache in caches.values():
            for key,(dam,_) in cache.items():
                probs=regime_trace[key]; stats=downside_statistics(dam[:len(probs)],probs,samples)
                risk_cache[key]=(stats,directional_penalties(stats,25.,25.,1.))
        def agent_for(day,incoming_soc,fix=None):
            enabled=args.feasible_mpc if fix is None else bool(fix)
            informed=args.teacher!="causal-joint-rt-all"
            a=PilotAgent(env,fs,caches[day],[],"original",True,True,value,.5,25.,
                backed_trade=True,rt_tracking="all",imbalance_reward=not informed,
                downside_cache=risk_cache if informed else None,
                counterfactual=args.teacher=="causal-joint-cf-redistribute",
                midnight_value=args.seed_terminal_eur_kwh,feasibility_recovery=enabled,
                cycling_penalty_eur_mwh=args.cycling_penalty_eur_mwh)
            a.config.reserve_buffer_mode="proportional"
            a.config.feasibility_recovery=enabled
            a.config.terminal_energy_value_eur_per_kwh=args.seed_terminal_eur_kwh
            a.config.throughput_penalty_eur_mwh+=args.degradation_eur_mwh
            return a
        if args.feasibility_audit:
            for r in block:
                for seed in seeds:
                    for soc in socs:
                        for enabled in (False,True):
                            tag="fixed" if enabled else "original"
                            folder=args.out/"audit"/r["origin"]/f"seed{seed}_soc{soc:g}_{tag}"
                            folder.mkdir(parents=True,exist_ok=False)
                            result=native_rollout(env,r["days"],seed,soc,lambda d,s:agent_for(d,s,enabled),folder)
                            adjusted=result["native_cash_eur"]+args.seed_terminal_eur_kwh*bat.e_max_kwh*(result["native_final_soc"]-soc)
                            audit_rows.append(dict(origin=r["origin"],activation_seed=seed,initial_soc=soc,
                                policy=tag,horizon_days=args.horizon,adjusted_eur=adjusted,**result))
                            print(f"{r['origin']} SOC={soc:.2f} {tag}: dispatch failures={result['native_dispatch_failures']} "
                                  f"D1 fallbacks={result['native_d1_fallback']} adjusted={adjusted:.2f}",flush=True)
                            pd.DataFrame(audit_rows).to_csv(args.out/"feasibility_audit.csv",index=False)
            write_json(args.out/"manifest.json",meta)
            continue
        for r in block:
            for kind in CONTEXTS:
                features.append(context_row(fs,env,r["days"][0],kind))
            for seed in seeds:
                group=[]
                for soc in socs:
                    folder=args.out/"runs"/r["origin"]/f"seed{seed}_soc{soc:g}"
                    folder.mkdir(parents=True,exist_ok=False)
                    result=native_rollout(env,r["days"],seed,soc,agent_for,folder)
                    raw=result["native_cash_eur"]+args.seed_terminal_eur_kwh*bat.e_max_kwh*result["native_final_soc"]
                    group.append(dict(origin=r["origin"],split=r["split"],teacher=args.teacher,
                        horizon_days=args.horizon,activation_seed=seed,initial_soc=soc,
                        initial_energy_kwh=soc*bat.e_max_kwh,total_value_eur=raw,**result))
                ref=next(q["total_value_eur"] for q in group if q["initial_soc"]==.5)
                for q in group:
                    q["relative_value_eur"]=q["total_value_eur"]-ref
                    print(f"{r['split']} {r['origin']} seed={seed} SOC={q['initial_soc']:.2f} relative={q['relative_value_eur']:.2f}",flush=True)
                rows.extend(group)
                pd.DataFrame(rows).to_csv(args.out/"labels.csv",index=False)
                pd.DataFrame(features).to_csv(args.out/"contexts.csv",index=False)
            if args.all_values:
                collect_extra(env,fs,agent_for,r,seeds,socs,args,extra)
        write_json(args.out/"manifest.json",meta)
    if args.feasibility_audit:
        a=pd.DataFrame(audit_rows)
        metrics=["native_solve_failures","native_dispatch_failures","native_sidc_dispatch_recovered",
                 "native_d1_fallback","native_sidc_rejected","native_shortfall_mwh","native_abs_imbalance_kwh",
                 "native_rt_actual_minus_min_abs_imbalance_kwh","native_ac_throughput_kwh","adjusted_eur"]
        a.groupby(["initial_soc","policy"])[metrics].mean().to_csv(args.out/"feasibility_summary.csv")
        keys=["origin","activation_seed","initial_soc"]
        pairs=a.pivot(index=keys,columns="policy",values=metrics)
        delta=pairs.xs("fixed",axis=1,level=1)-pairs.xs("original",axis=1,level=1)
        delta.to_csv(args.out/"feasibility_paired_delta.csv")
        print(delta.mean().to_string(),flush=True)
        meta.update(complete=True,points=len(a));write_json(args.out/"manifest.json",meta)
        return
    fit_and_evaluate(pd.DataFrame(rows),pd.DataFrame(features),socs,bat.e_max_kwh,args.ridge_alpha,args.seed_terminal_eur_kwh,args.out)
    if args.all_values: fit_extra(extra,args,bat.e_max_kwh)
    # Make the teacher policy identifiable even when models are copied alone.
    settings={k:meta[k] for k in ("teacher","degradation_eur_mwh","cycling_penalty_eur_mwh",
              "in_day_total_throughput_penalty_eur_mwh","feasibility_recovery","seed_terminal_eur_kwh")}
    for name in ("models.json","intraday_model.json","intraday_time_mean.json","d1_model.json"):
        path=args.out/name
        if not path.exists(): continue
        model=json.loads(path.read_text(encoding="utf-8"))
        if name=="models.json":
            for entry in model.values(): entry["teacher_settings"]=settings
        else: model["teacher_settings"]=settings
        write_json(path,model)
    meta.update(complete=True,points=len(rows),extra_counts={k:len(v) for k,v in extra.items()});write_json(args.out/"manifest.json",meta)


if __name__=="__main__":
    main()

