"""Stage 1: common offline continuation data, parallel value regression, native MPC.

No learned action policy. No test split used. Forecast context is taken at
the MPC decision, while the terminal SOC is the candidate future state.
Training targets are realized continuation returns under a fixed native
remaining-day DAM-MPC teacher, not a perfect-foresight optimizer.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from joblib import Parallel, delayed, parallel_config

from pv_bess_gym.benchmark.tasks import make_task_env,load_protocol,split_days
from pv_bess_gym.benchmark.episodes import run_episode
from features_stage2 import VintageFeatureSpace
from run_stage3_skill import eligible_days
from run_native_mpc import NativeEconomicAgent, TERMINAL_PENALTY
from run_approach_a import paired_block_ci
from value_estimators import METHODS,fit_one,value_curve

ROOT=Path(__file__).resolve().parent.parent
HORIZONS={"A":8,"B":16}
SEED=0
SCHEMA="stage1-v1"


def context_at_gate(agent,obs,end):
    """Fixed-size, causal context for a terminal SOC at 'end'.

    All prices/forecasts and existing positions are taken at current gate,
    not from observations at the terminal instant. Four remaining-day bins
    preserve some time structure while keeping the sample dimension small.
    """
    t,L=int(agent.env.t),int(agent.env.episode_len)
    if not t<end<L:
        raise ValueError("Terminal context only for a non-midnight future state")
    p=agent.battery_cfg.p_pcs_kw
    x=np.asarray(obs["physical"],float)
    dam,_=agent.forecast_cache[(int(agent.env._i0),t)]
    pv=agent._day_ahead_context_chunks(obs)[:,0]
    schedule=np.asarray(agent._day_ahead_schedule,float)
    ids=np.asarray(agent.env.id_adjustment_profile_kw,float)
    # Include existing ID commitments for schema stability. They are zero
    # in Stage 1; Stage 2 must collect varied commercial positions.
    out=[t/L,end/L,(end-t)/L,agent._d1_cap_up_kw/p,agent._d1_cap_down_kw/p,
         x[2]/p,x[12],x[13]]
    # DAM cache starts at the current gate; other profiles start at midnight.
    for arr,scale,offset in ((dam,100.,t),(pv,p,0),(schedule,p,0),(ids,p,0)):
        tail=np.asarray(arr[end-offset:L-offset],float)/scale
        if not len(tail) or not np.isfinite(tail).all():
            raise ValueError("Invalid observed tail context")
        out.extend([float(tail.mean()),float(tail.min()),float(tail.max())])
        # Resample by index: defined even for a two-step tail.
        for b in range(4):
            lo=b*len(tail)//4; hi=max(lo+1,(b+1)*len(tail)//4)
            out.append(float(tail[lo:hi].mean()))
    return np.asarray(out,float)


def day_cache(fs,day,start):
    s=start(day); cache={}
    for t in range(0,fs.L,2):
        X,_=fs.block_features(s,t,fs.L)
        dam=X[:,fs.feat_names.index("dam_t")]
        if not np.isfinite(dam).all():
            raise RuntimeError(f"DAM not observable at {day}/{t}")
        cache[(s,t)]=(dam,np.zeros(min(32,len(dam))))
    return cache


class Teacher(NativeEconomicAgent):
    def reset(self):
        super().reset()
        self.contexts={}

    def _rbc_realtime_dispatch_kw(self,obs):
        t,L=int(self.env.t),int(self.env.episode_len)
        if t%2==0:
            for case,h in HORIZONS.items():
                end=t+h
                if end<L:
                    self.contexts[(t,end)]=context_at_gate(self,obs,end)
        return super()._rbc_realtime_dispatch_kw(obs)


def continuation_targets(rewards, final_energy, target_energy):
    """Tail reward minus the same soft midnight deviation cost as MPC."""
    r=np.asarray(rewards,float)
    if r.ndim!=1 or not np.isfinite(r).all():
        raise ValueError("Invalid reward trajectory")
    return np.r_[np.cumsum(r[::-1])[::-1],0.] - TERMINAL_PENALTY*abs(final_energy-target_energy)


def collect_episode(env,fs,cache,day,value,soc,branch=None,branch_soc=None):
    """Intervene on battery SOC once, offline only, after D-1 commitment.

    No samples whose return interval straddles the intervention are used.
    A terminal state exactly at intervention is a useful counterfactual.
    Each return after that state follows the fixed causal teacher.
    """
    teacher=Teacher(env,fs,cache,"E",False,value,soc)
    teacher.reset()
    obs,_=env.reset(options={"day":int(day),"soc_init":soc,"activation_seed":SEED})
    L=env.episode_len
    E=env.plant.battery.e_max_kwh
    rewards=[]; states=np.empty(L+1)
    for t in range(L):
        if branch==t:
            # Offline state-space coverage, not an available execution action.
            # Keep original D-1 commercial plan and activation sequence.
            env.battery.soc=float(branch_soc)
            obs=env._get_obs()
        states[t]=float(obs["physical"][0])
        action=teacher.act(obs)
        obs,reward,terminated,truncated,info=env.step(action)
        # Exclude committed DAM and capacity revenue. No SIDC in Stage 1.
        rewards.append(float(reward-info["dam_eur"]-info["afrr_capacity_eur"]))
        if (terminated or truncated)!=(t==L-1):
            raise RuntimeError("Unexpected episode length")
    states[L]=float(env.battery.soc)
    G=continuation_targets(rewards,states[L]*E,soc*E)
    X=[]; y=[]
    for (t,end),z in teacher.contexts.items():
        if branch is not None and end<branch:
            continue
        if branch is not None and t<branch<end:
            continue
        X.append(np.r_[states[end],z]); y.append(G[end])
    return np.asarray(X),np.asarray(y),teacher.solve_failures


def collect(env,fs,days,value,soc,rollouts):
    rng=np.random.default_rng(SEED)
    X=[]; y=[]; group=[]; failures=0
    for day in days:
        cache=day_cache(fs,day,env.day_start_index)
        for k in range(rollouts):
            if k==0:
                branch=branch_soc=None
            else:
                branch=int(rng.integers(4,fs.L//2-2))*2
                # Alternate low/high counterfactual SOCs, vary across days.
                branch_soc=float(rng.uniform(.10,.40) if k%2 else rng.uniform(.60,.90))
            a,b,n=collect_episode(env,fs,cache,day,value,soc,branch,branch_soc)
            if len(b):
                X.append(a); y.append(b); group.extend([int(day)]*len(b))
            failures+=n
        print(f"Collected {env.day_date(day)} rows={len(group)} cumulative_teacher_failures={failures}",flush=True)
    return np.vstack(X),np.concatenate(y),np.asarray(group),failures


class LearnedAgent(NativeEconomicAgent):
    def __init__(self,*args,model,**kwargs):
        self.model=model
        super().__init__(*args,**kwargs)

    def _terminal_curve(self,obs,end):
        z=context_at_gate(self,obs,end)
        b=self.battery_cfg
        return value_curve(self.model,z,b.soc_min*b.e_max_kwh,b.soc_max*b.e_max_kwh,b.e_max_kwh)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phase",choices=["all","collect","fit-eval"],default="all")
    parser.add_argument("--smoke",action="store_true")
    parser.add_argument("--rollouts",type=int,default=3)
    parser.add_argument("--jobs",type=int,default=3,help="Parallel estimator-fit workers")
    parser.add_argument("--xlsx",type=Path,default=ROOT/"data/manakidis/System_Imbalance_Forecasting_Sensitivity_Analysis_Data_2025.xlsx")
    args=parser.parse_args()
    if args.rollouts<1 or args.jobs<1:
        parser.error("Positive rollout/worker counts required")
    proto=load_protocol(); env=make_task_env("T1-Nominal",protocol=proto)
    fs=VintageFeatureSpace(env,env.episode_len,args.xlsx); start=env.day_start_index
    train0=sorted(split_days(env,"train",proto)); dev0=sorted(split_days(env,"validation",proto))
    july=[d for d in train0 if env._ts[start(d)].month==7]
    earlier=[d for d in train0 if env._ts[start(d)].month<7]
    cutoff=pd.Timestamp("2025-10-01",tz=env._ts.tz)-pd.Timedelta(minutes=fs.horizon_min)
    train=eligible_days(fs,earlier,start,fs.decision_time(start(july[0]),0),14*1440)
    dev=eligible_days(fs,dev0,start,cutoff,14*1440)
    if args.smoke:
        train,dev=train[:2],dev[:1]
    if not train or not dev or set(train)&set(dev):
        raise RuntimeError("Invalid train/development split")
    # Keep fixed energy price identical in smoke and full runs (full eligible train).
    reftrain=eligible_days(fs,earlier,start,fs.decision_time(start(july[0]),0),14*1440)
    ix=np.concatenate([np.arange(start(d),start(d)+fs.L) for d in reftrain])
    battery_cfg,grid_cfg=env.plant.battery,env.plant.grid
    value=float(np.nanmedian(fs.dam[ix])*battery_cfg.eta_nom*(1-grid_cfg.loss_frac)/1000)
    soc=float(proto["episode"]["soc_init"])
    out=ROOT/"outputs"/f"stage1_value_{'smoke' if args.smoke else 'development'}_r{args.rollouts}"
    out.mkdir(parents=True,exist_ok=True)
    meta={"schema":SCHEMA,"train":list(map(int,train)),"dev":list(map(int,dev)),
          "rollouts":args.rollouts,"value":value,"target_soc":soc,"activation_seed":SEED,
          "protocol":proto["name"]}
    print(f"Stage 1: train={len(train)}, development={len(dev)}, rollouts/day={args.rollouts}",flush=True)
    if args.phase in ("all","collect"):
        X,y,days,fail=collect(env,fs,train,value,soc,args.rollouts)
        V,v,vdays,vfail=collect(env,fs,dev,value,soc,args.rollouts)
        np.savez_compressed(out/"data.npz",X=X,y=y,days=days,V=V,v=v,vdays=vdays)
        (out/"data_meta.json").write_text(json.dumps({**meta,"teacher_failures":fail,"dev_teacher_failures":vfail},indent=2),encoding="utf-8")
        print(f"Dataset: train rows={len(y)}, development rows={len(v)}; saved {out}",flush=True)
        if args.phase=="collect":
            return
    else:
        saved=json.loads((out/"data_meta.json").read_text(encoding="utf-8"))
        if any(saved.get(k)!=val for k,val in meta.items()):
            raise RuntimeError("Cached data settings mismatch; recollect")
        with np.load(out/"data.npz",allow_pickle=False) as data:
            X,y,V,v=data["X"],data["y"],data["V"],data["v"]
    for label,features,targets in (("train",X,y),("development",V,v)):
        if features.ndim!=2 or targets.shape!=(len(features),) or not np.isfinite(features).all() or not np.isfinite(targets).all():
            raise RuntimeError(f"Invalid {label} dataset")
        print(f"{label} target range EUR: [{targets.min():.2f}, {targets.max():.2f}]; rows={len(targets)}",flush=True)
    # Diagnostic only: quantify extrapolation using the previous scaling rule.
    std=X.std(axis=0); scale=np.where(std>0,std,1.)
    with np.errstate(over="ignore",invalid="ignore"):
        old_z=np.max(np.abs((V-X.mean(axis=0))/scale),axis=0)
    worst=np.argsort(old_z)[-5:][::-1]
    diagnostic=[{"column":int(i),"train_std":float(std[i]),"old_max_abs_z":float(old_z[i])} for i in worst]
    print(f"Largest old-scaling development shifts: {diagnostic}",flush=True)
    print(f"Training near-constant columns: {np.flatnonzero(np.ptp(X,axis=0)<=1e-5).tolist()}",flush=True)
    print(f"Fitting {len(METHODS)} estimators with {args.jobs} parallel workers",flush=True)
    with parallel_config(backend="loky",inner_max_num_threads=1):
        models=dict(Parallel(n_jobs=args.jobs)(delayed(fit_one)(name,X,y) for name in METHODS))
    joblib.dump(models,out/"models.joblib")
    accuracy={}
    for name,model in models.items():
        pred=np.asarray(model.predict(V),float)
        if pred.shape!=v.shape or not np.isfinite(pred).all():
            raise RuntimeError(f"{name}: nonfinite or invalid predictions")
        # Fail fast before dispatch if predictions are grossly out of scale.
        limit=100*max(1.,float(np.max(np.abs(y))))
        if np.max(np.abs(pred))>limit:
            raise RuntimeError(f"{name}: prediction magnitude exceeds sanity limit {limit:.2f} EUR")
        error=pred-v
        accuracy[name]={"MAE_eur":float(np.abs(error).mean()),"RMSE_eur":float(np.sqrt(np.mean(error**2)))}
        print(name,accuracy[name],flush=True)
    rows=[]
    for day in dev:
        cache=day_cache(fs,day,start)
        daily={}
        configs=[("E","fixed")]+[(case,name) for case in HORIZONS for name in ("fixed",*METHODS)]
        for case,name in configs:
            common=(env,fs,cache,case,False,value,soc)
            agent=NativeEconomicAgent(*common) if name=="fixed" else LearnedAgent(*common,model=models[name])
            row=run_episode(env,agent,day,SEED,soc)
            row.update(controller=f"{case}_{name}",case=case,estimator=name,
                inventory_adjusted_eur=float(row["profit_eur"]+value*battery_cfg.e_max_kwh*(row["final_soc"]-soc)),
                solve_failures=agent.solve_failures,fallback_steps=agent.fallback_steps,
                guard_interventions=agent.guard_interventions,guard_infeasible=agent.guard_infeasible)
            rows.append(row); daily[row["controller"]]=row["profit_eur"]
        print(env.day_date(day)+" "+" ".join(f"{k}={v:.2f}" for k,v in daily.items()),flush=True)
    df=pd.DataFrame(rows); df.to_csv(out/"episodes.csv",index=False)
    summary=[]
    for name,sub in df.groupby("controller",sort=False):
        sub=sub.set_index("day").sort_index()
        fixed=df[df.controller==name.split("_")[0]+"_fixed"].set_index("day").sort_index()
        delta=(sub.profit_eur-fixed.profit_eur).to_numpy()
        adj=(sub.inventory_adjusted_eur-fixed.inventory_adjusted_eur).to_numpy()
        e={"controller":name,"mean_profit_eur":float(sub.profit_eur.mean()),
           "delta_vs_fixed":float(delta.mean()),"adjusted_delta_vs_fixed":float(adj.mean()),
           "paired_ci95":{str(k):paired_block_ci(delta,k) for k in (3,7,14) if k<=len(delta)}}
        for col in ("final_soc","throughput_kwh","shortfall_mwh","violation_kw_sum","decision_seconds_per_step","solve_failures","fallback_steps","guard_interventions","guard_infeasible"):
            e["mean_"+col]=float(sub[col].mean())
        req=float(sub.activation_requested_kwh.sum())
        e["reserve_deliverability"]=float(sub.activation_delivered_kwh.sum()/req) if req else None
        summary.append(e)
        print(f"{name:12s} {e['mean_profit_eur']:8.2f} delta={e['delta_vs_fixed']:+7.2f} adjusted={e['adjusted_delta_vs_fixed']:+7.2f} SOC={e['mean_final_soc']:.3f} failures={e['mean_solve_failures']:.2f}",flush=True)
    (out/"summary.json").write_text(json.dumps({"meta":meta,"value_prediction":accuracy,"scaling_diagnostics":diagnostic,"rows":summary},indent=2,allow_nan=False),encoding="utf-8")
    print(f"Saved {out}",flush=True)


if __name__=="__main__":
    main()
