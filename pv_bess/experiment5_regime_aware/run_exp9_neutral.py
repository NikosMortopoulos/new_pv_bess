"""Experiment 9: risk-neutral joint MPC ablation and newly trained HGB.

Original T1 simulator, original daily D1 reserve allocation. No D1 learning,
no global CVaR, no absolute imbalance fee in the new controller variants.
"""
from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path
import joblib
import numpy as np
import pandas as pd

from pv_bess_gym import build_registered_algorithm
from pv_bess_gym.benchmark.tasks import make_task_env,load_protocol,split_days
from pv_bess_gym.benchmark.episodes import run_episode
from features_stage2 import VintageFeatureSpace
from run_stage3_skill import eligible_days
from run_mpc_horizons import fit_lookahead_regime
from run_approach_a import paired_block_ci
from run_exp6_native import PilotAgent,historical_library
from run_exp7_hedging import lower_cvar
from run_exp8_joint import (RiskAgent,price_pv_library,cache_day,select_days,
                            collect_value_episode,H,S,EPS_KWH,MISSES,RISK,BASELINES)
from value_estimators import fit_one
from mpc_decision_trace import write_episode

ROOT=Path(__file__).resolve().parents[1]
# Point vs scenario: same objective and solver. Delivery constraint only
# changes at 9C, then future trade planning, then learned continuation.
CONFIGS={
    "9A_point":("point",False,False,False),
    "9B_scenario":("historical",False,False,False),
    "9C_backed":("historical",True,False,False),
    "9D_future":("historical",True,True,False),
    "9E_hgb":("historical",True,True,True),
}
TEACHER="9D_future"
SCHEMA_VERSION=1


def make_agent(name,env,fs,cache,lib,slib,value,soc,model=None):
    if name in BASELINES:
        return build_registered_algorithm(name,env)
    if name=="original_joint":
        return PilotAgent(env,fs,cache,lib,"original",True,True,value,soc,RISK)
    scenario,delivery,future,learned=CONFIGS[name]
    if learned and model is None:
        raise ValueError("9E requires its own risk-neutral teacher value model")
    # Keep D1 at original 50% maximum, no flex model. Fallback also has
    # zero regularizer, unlike the Experiment 8 comparator.
    return RiskAgent(env,fs,cache,lib,slib,value,soc,0.,future,
        terminal_model=model if learned else None,fraction=.5,
        scenario_mode=scenario,enforce_delivery=delivery,fallback_risk=0.)


def settlement_terms(info,dt):
    """Exact algebraic decomposition of native v2 energy settlement.

    Uses realized prices only AFTER env.step. Powers kW, prices EUR/MWh.
    No contribution is provided to the online controller.
    """
    k=dt/1000.
    dam=float(info["price_dam_eur_mwh"]); idp=float(info["price_id_eur_mwh"])
    imb=float(info["price_imb_eur_mwh"])
    x=float(info["dam_position_kw"]); y=float(info["id_adjustment_kw"])
    a=float(info["act_up_kw"])-float(info["act_down_kw"])
    m=float(info["metered_kw"])
    return dict(physical_energy_eur=k*imb*(m-a),
        da_spread_eur=k*(dam-imb)*x,
        id_spread_eur=k*(idp-imb)*y,
        id_sell_kwh=dt*max(y,0.),id_buy_kwh=dt*max(-y,0.),
        absolute_imbalance_kwh=dt*abs(m-a-x-y),
        positive_imbalance_kwh=dt*max(m-a-x-y,0.),
        negative_imbalance_kwh=dt*max(x+y+a-m,0.))


class MeteredEpisode:
    """Read-only observation of executed steps, delegates native simulation."""
    def __init__(self,env,trace=False):
        self.env=env; self.trace=trace; self.records=[]; self.totals={}
    def __getattr__(self,key):
        return getattr(self.env,key)
    def reset(self,*args,**kwargs):
        self.records=[]; self.totals={}
        return self.env.reset(*args,**kwargs)
    def step(self,action):
        result=self.env.step(action)
        _,reward,_,_,info=result
        terms=settlement_terms(info,self.env.market.dt_h)
        predicted=sum(terms[k] for k in ("physical_energy_eur","da_spread_eur","id_spread_eur"))
        actual=sum(float(info[k]) for k in ("dam_eur","id_eur","imbalance_eur"))
        if not np.isclose(predicted,actual,atol=1e-5,rtol=1e-8):
            raise RuntimeError(f"Native v2 settlement identity mismatch: {predicted} vs {actual}")
        for k,v in terms.items(): self.totals[k]=self.totals.get(k,0.)+v
        if self.trace:
            # Scalar native step info and decomposition, after execution.
            self.records.append({**{k:v for k,v in info.items()
                if isinstance(v,(str,int,float,bool,np.integer,np.floating))},**terms})
        return result


def file_hash(path):
    h=hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda:f.read(1024*1024),b""): h.update(chunk)
    return h.hexdigest()


def metadata(env,train,cal,value,xlsx):
    return dict(schema=SCHEMA_VERSION,teacher=TEACHER,teacher_settings=CONFIGS[TEACHER],
        horizon=H,scenarios=S,eps_kwh=EPS_KWH,allowed_misses=MISSES,
        value=float(value),train_dates=[env.day_date(d) for d in train],
        cal_dates=[env.day_date(d) for d in cal],
        protocol_sha256=file_hash(ROOT/"configs/journal.yaml"),
        xlsx_sha256=file_hash(xlsx),
        exp8_sha256=file_hash(Path(__file__).with_name("run_exp8_joint.py")),
        exp9_sha256=file_hash(__file__))


def train_value(env,fs,clf,delta,lib,slib,value,soc,days,rollouts,path,meta):
    rng=np.random.default_rng(42); X=[]; Y=[]; groups=[]; stats=[]
    for day in days:
        cache=cache_day(fs,clf,delta,env,day)
        # Exclude teacher day from scenario selection; all observations
        # used for value fitting are retrospective TRAIN-period data.
        prior_library=[r for r in slib if r["day"]!=day]
        for k in range(rollouts):
            agent=make_agent(TEACHER,env,fs,cache,lib,prior_library,value,soc)
            branch=None if k==0 else int(rng.integers(8,44))*2
            bs=None if k==0 else float(rng.uniform(.10,.40) if k%2 else rng.uniform(.60,.90))
            a,b,n=collect_value_episode(env,agent,day,soc,branch,bs)
            if len(b):
                X.append(a); Y.append(b); groups.extend([day]*len(b))
            stats.append(dict(day=day,rollout=k,branch=branch,branch_soc=bs,rows=len(b),
                solve_failures=n,limited_solves=agent.limited_solves))
        print(f"value training {env.day_date(day)} rows={len(groups)} failures={sum(s['solve_failures'] for s in stats)}",flush=True)
    if len(groups)<100: raise RuntimeError("Insufficient continuation samples")
    xx,yy=np.vstack(X),np.concatenate(Y)
    if not np.isfinite(xx).all() or not np.isfinite(yy).all():
        raise RuntimeError("Nonfinite value training data")
    _,model=fit_one("hgb",xx,yy)
    # Own artifact, never overwrite experiment 8's CVaR teacher model.
    path.parent.mkdir(parents=True,exist_ok=True)
    joblib.dump(dict(model=model,metadata=meta,teacher=TEACHER,days=list(days),
        rows=len(yy),rollouts=rollouts,stats=stats),path)
    np.savez_compressed(path.with_suffix(".npz"),X=xx,y=yy,day=np.asarray(groups))
    pd.DataFrame(stats).to_csv(path.with_name("training_rollouts.csv"),index=False)
    print(f"Saved {path}: {len(yy)} samples from {len(days)} days",flush=True)


def load_value(path,meta):
    artifact=joblib.load(path)
    if artifact.get("teacher")!=TEACHER or artifact.get("metadata")!=meta:
        raise ValueError("Incompatible model artifact; retrain Experiment 9 teacher")
    return artifact["model"]


def evaluate(env,fs,clf,delta,lib,slib,value,soc,days,seeds,names,model,out,trace=False,mpc_trace=False):
    rows=[]; traces=[]
    trace=trace or mpc_trace
    monitored=MeteredEpisode(env,trace)
    for day in days:
        regime_trace={} if mpc_trace else None
        cache=cache_day(fs,clf,delta,env,day,regime_trace)
        for seed in seeds:
            for name in names:
                agent=make_agent(name,env,fs,cache,lib,slib,value,soc,model)
                if mpc_trace and isinstance(agent,RiskAgent):
                    agent.decision_trace=True; agent.regime_trace=regime_trace
                r=run_episode(monitored,agent,day,seed,soc)
                r.update(monitored.totals)
                r.update(controller=name,inventory_adjusted_eur=float(r["profit_eur"]+value*env.plant.battery.e_max_kwh*(r["final_soc"]-soc)))
                if isinstance(agent,PilotAgent):
                    r.update(cap_up_kw=agent._d1_cap_up_kw,cap_down_kw=agent._d1_cap_down_kw,
                        id_abs_kwh=agent.id_abs_kwh,solve_failures=agent.solve_failures,id_failures=agent.id_failures,
                        guard_interventions=agent.guard_interventions,guard_infeasible=agent.guard_infeasible,
                        fallback_steps=agent.fallback_steps)
                else:
                    r["id_abs_kwh"]=r["id_sell_kwh"]+r["id_buy_kwh"]
                if isinstance(agent,RiskAgent):
                    r.update(limited_solves=agent.limited_solves,risk_fallbacks=agent.risk_fallbacks,
                             prospective_trades=agent.prospective_trades)
                rows.append(r)
                if mpc_trace:
                    folder=out.with_name(out.name+"_mpc")/str(r["date"])/f"{name}_seed{seed}"
                    start=env.day_start_index(day)
                    key=dict(controller=name,date=r["date"],day=day,activation_seed=seed)
                    decisions=agent.decisions if isinstance(agent,RiskAgent) else []
                    if isinstance(agent,RiskAgent):
                        write_episode(folder,decisions,key,env._ts[start:start+env.episode_len],monitored.records)
                    folder.mkdir(parents=True,exist_ok=True)
                    gate_slots=[d["gate_t"] for d in decisions]
                    actual=[]
                    for step,rec in enumerate(monitored.records):
                        gate=max((g for g in gate_slots if g<=step),default=None)
                        actual.append(dict(rec,**key,delivery_t=step,gate_t=gate))
                    pd.DataFrame(actual).to_csv(folder/"executed_steps.csv",index=False)
                if trace:
                    traces.extend(dict(rec,controller=name,date=r["date"],day=day,activation_seed=seed) for rec in monitored.records)
                print(f"{r['date']} seed={seed} {name:20s} EUR={r['profit_eur']:.2f} adj={r['inventory_adjusted_eur']:.2f} failures={r.get('solve_failures',0)}",flush=True)
        pd.DataFrame(rows).to_csv(out.with_suffix(".csv"),index=False)
        if trace: pd.DataFrame(traces).to_csv(out.with_name(out.name+"_steps.csv"),index=False)
    return pd.DataFrame(rows)


def summarize(df,names,days,env,seeds,value,out,full):
    summary=[]; comparisons=[]
    metrics=["profit_eur","inventory_adjusted_eur","dam_eur","id_eur","imbalance_eur","afrr_capacity_eur",
        "afrr_activation_eur","penalties_eur","degradation_eur","final_soc","throughput_kwh",
        "equivalent_full_cycles","shortfall_mwh","cap_up_kw","cap_down_kw","id_abs_kwh",
        "id_sell_kwh","id_buy_kwh","absolute_imbalance_kwh","physical_energy_eur","da_spread_eur",
        "id_spread_eur","solve_failures","limited_solves","risk_fallbacks","guard_infeasible",
        "decision_seconds_per_step"]
    for name,s in df.groupby("controller",sort=False):
        vals={k:float(s[k].mean()) for k in metrics if k in s and s[k].notna().all()}
        req=s.activation_requested_kwh.sum()
        vals["deliverability"]=float(s.activation_delivered_kwh.sum()/req) if req else None
        vals["cvar5"]=lower_cvar(s.profit_eur.to_numpy(),.05)
        summary.append(dict(controller=name,**vals))
        print(f"{name:20s} EUR/day={vals['profit_eur']:.2f} adjusted={vals['inventory_adjusted_eur']:.2f} CVaR5={vals['cvar5']:.2f}",flush=True)
    pairs=[("9A_point","original_joint"),("9B_scenario","9A_point"),("9C_backed","9B_scenario"),
           ("9D_future","9C_backed"),("9E_hgb","9D_future")]
    pairs += [(n,"da-only") for n in names if n!="da-only"]
    pairs += [(n,"da-opt-id-mpc") for n in CONFIGS if n in names]
    for a,b in pairs:
        if a not in names or b not in names: continue
        aa=df[df.controller==a].set_index(["day","activation_seed"]).sort_index()
        bb=df[df.controller==b].set_index(["day","activation_seed"]).sort_index()
        if not aa.index.equals(bb.index): raise RuntimeError("Unpaired comparison")
        d=(aa.profit_eur-bb.profit_eur).groupby(level="day").mean().to_numpy()
        ad=(aa.inventory_adjusted_eur-bb.inventory_adjusted_eur).groupby(level="day").mean().to_numpy()
        comp=dict(a=a,b=b,delta=float(d.mean()),adjusted_delta=float(ad.mean()),positive_days=int(np.sum(d>0)),
            **{"delta_"+k:float((aa[k]-bb[k]).mean()) for k in
                ("physical_energy_eur","da_spread_eur","id_spread_eur","afrr_capacity_eur",
                 "afrr_activation_eur","penalties_eur","degradation_eur","throughput_kwh")})
        if full and len(d)>7:
            comp["ci7"]=paired_block_ci(d,7); comp["adjusted_ci7"]=paired_block_ci(ad,7)
        comparisons.append(comp)
        print(f"{a} minus {b}: {d.mean():+.2f} EUR/day (adj {ad.mean():+.2f}); "
              f"physical {comp['delta_physical_energy_eur']:+.2f}, commercial ID {comp['delta_id_spread_eur']:+.2f}",flush=True)
    out.with_suffix(".json").write_text(json.dumps(dict(days=[env.day_date(d) for d in days],
        seeds=list(map(int,seeds)),value=value,configurations=CONFIGS,summary=summary,comparisons=comparisons),
        indent=2,allow_nan=False),encoding="utf-8")
    print(f"Saved {out}.csv and .json",flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--phase",choices=["pilot","train-value"],default="pilot")
    p.add_argument("--days",type=int,default=8,help="0=all eligible evaluation days")
    p.add_argument("--seeds",type=int,default=1)
    p.add_argument("--smoke",action="store_true")
    p.add_argument("--split",choices=["validation","test"],default="validation")
    p.add_argument("--train-days",type=int,default=16,help="0=all eligible teacher dates")
    p.add_argument("--rollouts",type=int,default=3,help="Base and alternating low/high SOC interventions")
    p.add_argument("--with-learned",action="store_true")
    p.add_argument("--trace",action="store_true",help="Save 15-min native step logs")
    p.add_argument("--mpc-trace",action="store_true",help="Save internal MPC CSVs per day/controller/seed; implies --trace")
    p.add_argument("--models-dir",type=Path,default=ROOT/"outputs/exp9_models")
    p.add_argument("--xlsx",type=Path,default=ROOT/"data/manakidis/System_Imbalance_Forecasting_Sensitivity_Analysis_Data_2025.xlsx")
    args=p.parse_args()
    if args.days<0 or args.seeds<1 or args.rollouts<1 or args.train_days<0: p.error("Invalid counts")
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
    path=args.models_dir/"risk_neutral_hgb.joblib"
    meta=metadata(env,train,cal,value,args.xlsx)
    if args.phase=="train-value":
        teacher_days=select_days(train,args.train_days)
        train_value(env,fs,clf,delta,lib,slib,value,soc,teacher_days,args.rollouts,path,meta)
        return
    model=load_value(path,meta) if args.with_learned else None
    days=select_days(dev if args.split=="validation" else split_days(env,"test",proto),args.days)
    if args.smoke: days=days[:1]
    if not days: raise RuntimeError("Empty evaluation split")
    seeds=proto["episode"]["activation_seeds"][:args.seeds]
    if len(seeds)!=args.seeds: p.error("Too many seeds")
    names=BASELINES+("original_joint",)+tuple(n for n in CONFIGS if n!="9E_hgb" or args.with_learned)
    out=ROOT/"outputs"/f"exp9_{args.split}_d{len(days)}_s{len(seeds)}_{'learned' if args.with_learned else 'fixed'}"
    out.parent.mkdir(parents=True,exist_ok=True)
    print(f"Experiment 9 {args.split}: {len(days)} days, seeds={seeds}, original D1, {names}",flush=True)
    df=evaluate(env,fs,clf,delta,lib,slib,value,soc,days,seeds,names,model,out,args.trace,args.mpc_trace)
    summarize(df,names,days,env,seeds,value,out,args.days==0 and not args.smoke)


if __name__=="__main__":
    main()
