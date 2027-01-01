"""Experiment 22: day-level fitted-Q strategic allocation above Combined-60.

Train on consecutive days; preserve SOC. Development compares frozen learned
policy with exact Combined-60 and with static single-action controls. No
validation dates are used for RL or model selection. Run from pv_bess.
"""
from __future__ import annotations
import argparse
import datetime as dt
import json
from pathlib import Path
import shutil
import time
import numpy as np
import pandas as pd
import cvxpy as cp
from strategic_rl import ACTIONS,N_ACTIONS,TAIL,DAM_PENALTY,TARGET_PENALTY,terminal_curve,FittedQ,reward_cash
from run_20_continuation import ROOT,month_bank,make_teacher
from run_15a import native_rollout,file_hash
from run_seasonal_values import read,write
from run_21_iteration import blocks
from run_exp6_native import PilotAgent
from run_exp8_joint import cache_day
from features_stage2 import VintageFeatureSpace
from pv_bess_gym.benchmark.tasks import load_protocol,make_task_env


class StrategicAgent(PilotAgent):
    """Only add D1 allocation preferences and a matched soft midnight target."""
    def _d1_problem(self,n):
        base,h=super()._d1_problem(n)
        a=self.strategy
        c=list(base.constraints)
        c += [h["cap_up"]<=a["up"]*self.reserve_power_cap_kw,
              h["cap_down"]<=a["down"]*self.reserve_power_cap_kw]
        obj=base.objective.expr
        if a["dam"] is not None:
            b=self.battery_cfg
            budget=a["dam"]*(b.soc_max-b.soc_min)*b.e_max_kwh
            obj-=DAM_PENALTY*cp.pos(self.dt_hours*cp.sum(h["p_dis"])-budget)
        return cp.Problem(cp.Maximize(obj),c),h
    def _terminal_curve_for_gate(self,obs,end):
        if end==self.env.episode_len and self.strategy["target"] is not None:
            return self._d1_terminal_curve
        return None


def agent_for(env,fs,cache,probs,policy,value,action,audit=False):
    if action==0:
        a=make_teacher(env,fs,cache,probs,policy,value)
    else:
        a=StrategicAgent(env,fs,cache,[],"original",True,True,value,.5,25.,
            backed_trade=False,rt_tracking="all",imbalance_reward=False,
            synthetic_policy=policy,synthetic_probabilities=probs,
            audit_sidc=audit,midnight_value=TAIL,feasibility_recovery=True,
            cycling_penalty_eur_mwh=40.)
        a.config.reserve_buffer_mode="proportional";a.config.feasibility_recovery=True
        a.config.terminal_energy_value_eur_per_kwh=TAIL
        a.config.throughput_penalty_eur_mwh+=20.
        a.strategy=ACTIONS[action]
        if a.strategy["target"] is not None:
            a._d1_terminal_curve=terminal_curve(a.battery_cfg,a.strategy["target"])
    a.audit_sidc=audit
    return a


def stats(x,scale):
    x=np.asarray(x,float);valid=np.isfinite(x);f=x[valid]
    if not len(f):return [0.,0.,0.,0.]
    return [float(f.mean()/scale),float(f.std()/scale),float((f.max()-f.min())/scale),float(valid.mean())]


def daily_state(env,fs,day,seed,soc,cache,probs,policy,value):
    """Use only the original D1 forecast products, known calendar, incoming
    SOC and conservative next-day published forecast coverage. No actual
    next-day prices, PV, or imbalance labels."""
    a=make_teacher(env,fs,cache,probs,policy,value)
    a.reset()
    obs,_=env.reset(options={"day":int(day),"soc_init":float(soc),"activation_seed":int(seed)})
    pv=a._episode_forecast_pv_kw(obs);dam=a._episode_dam_prices(obs)
    up,dn=a._episode_afrr_cap_prices(obs)
    daydate=dt.date.fromisoformat(str(env.day_date(day)))
    angle=2*np.pi*(daydate.timetuple().tm_yday-1)/365
    state=[float(soc),float(np.sin(angle)),float(np.cos(angle)),float(daydate.weekday()>=5)]
    for x,scale in ((pv,550.),(dam,200.),(up,100.),(dn,100.)):
        state+=stats(x,scale)
    # Day shape matters: four six-hour blocks of known forecast inputs.
    for x,scale in ((pv,550.),(dam,200.)):
        for q in np.array_split(x,4):
            q=q[np.isfinite(q)]
            state.append(float(q.mean()/scale) if len(q) else 0.)
    # Conservative earlier vintage for tomorrow: 48h before tomorrow delivery.
    # This can be empty, and missingness is an explicit feature, not imputed
    # future truth. Calendar is known regardless.
    nxt=day+1
    if nxt<env.num_days and dt.date.fromisoformat(str(env.day_date(nxt)))==daydate+dt.timedelta(days=1):
        try:
            s=env.day_start_index(nxt);ix=s+np.arange(fs.L)
            cutoff=fs._delivery_ts[s]-pd.Timedelta(hours=48)
            tomorrow_pv=fs._pv_values(ix,cutoff)
            tomorrow_dam=fs._market_values(ix,cutoff)[0]
            state+=stats(tomorrow_pv,550.)+stats(tomorrow_dam,200.)
        except (ValueError,IndexError):
            state += [0.]*8
    else:state += [0.]*8
    return np.clip(np.asarray(state,float),-5.,5.)


def train_windows(env,fs,manifest,length,per_month):
    # Use only fitting months with mature causal forecast banks, exclude ALL
    # original development dates, plus any incomplete/native-gap day.
    rows=manifest["settings"]["rows"]
    forbidden={r["date"] for r in rows if r["split"]!="train"}
    months={int(k) for k,v in manifest["fit"].items() if v["mode"]=="combined"
            and int(k) in manifest["settings"]["train_months"]}
    groups={}
    for d in range(env.num_days):
        date=dt.date.fromisoformat(str(env.day_date(d)))
        if date.year==2025 and date.month in months and date.isoformat() not in forbidden:
            start=env.day_start_index(d)
            cutoff=pd.Timestamp(manifest["fit"][str(date.month)]["cutoff"])
            if fs.decision_time(start,0)<cutoff:continue
            x,_=fs.block_features(start,0,fs.L)
            if not np.isfinite(x[:,fs.feat_names.index("dam_t")]).all():continue
            groups.setdefault(date.month,[]).append((date,d))
    windows=[]
    for month,rr in sorted(groups.items()):
        candidates=[];run=[]
        for date,d in rr:
            if run and (date-run[-1][0]!=dt.timedelta(days=1) or
                        env.day_start_index(d)-env.day_start_index(run[-1][1])!=env.episode_len):run=[]
            run.append((date,d))
            if len(run)==length:
                candidates.append(dict(month=month,origin=run[0][0].isoformat(),days=[x[1] for x in run]));run=[]
        if per_month and len(candidates)>per_month:
            candidates=[candidates[i] for i in np.linspace(0,len(candidates)-1,per_month,dtype=int)]
        windows.extend(candidates)
    if not windows:raise RuntimeError("No consecutive training windows")
    return windows


class Bank:
    def __init__(self,env,fs,manifest):
        self.env,self.fs,self.m=env,fs,manifest;self.banks={};self.caches={}
    def day(self,day):
        month=dt.date.fromisoformat(str(self.env.day_date(day))).month
        if month not in self.banks:
            rows=self.m["settings"]["rows"];group=[r for r in rows if r["month"]==month]
            bank,meta=month_bank(self.env,self.fs,group,rows)
            original=self.m["fit"][str(month)]
            if bank is None or any(meta[k]!=original[k] for k in ("train_dates","calibration_dates","cutoff","mode")):
                raise RuntimeError("Forecast vintage differs from Exp20")
            np.testing.assert_allclose(meta["regime_spreads_eur_mwh"],original["regime_spreads_eur_mwh"],atol=1e-6,rtol=1e-7)
            self.banks[month]=bank
        clf,delta,policy,value=self.banks[month]
        # Newly selected training dates must lie at or after the monthly fit cutoff.
        cutoff=pd.Timestamp(self.m["fit"][str(month)]["cutoff"])
        if self.fs.decision_time(self.env.day_start_index(day),0)<cutoff:
            raise RuntimeError("Training day precedes causal fit cutoff")
        if day not in self.caches:
            probs={};cache=cache_day(self.fs,clf,delta,self.env,day,regime_trace=probs)
            self.caches[day]=(cache,probs)
        return (*self.caches[day],policy,value)


def rollout_day(env,fs,bank,day,seed,soc,action,folder,done,audit):
    cache,probs,policy,value=bank.day(day)
    agents=[]
    def factory(d,incoming):
        a=agent_for(env,fs,cache,probs,policy,value,action,audit);agents.append(a);return a
    if folder.exists():shutil.rmtree(folder)
    folder.mkdir(parents=True)
    r=native_rollout(env,[day],seed,float(soc),factory,folder)
    trace=pd.read_csv(folder/"native_steps_1.csv")
    agent=agents[0]
    audits=agent.sidc_speculation_records
    if audit and audits:pd.DataFrame(audits).to_csv(folder/"speculation.csv",index=False)
    flags=0;net=0
    for a in audits:
        prof=a["forecast_settlement_trade_delta_eur"]>1e-6 and a["fixed_delivery_added_imbalance_kwh"]>.001
        flags+=int(prof and a.get("target_delta_kwh",0.)>.001)
        net+=int(prof and a["planned_target_imbalance_kwh"]-a["fixed_delivery_no_trade_imbalance_kwh"]>.001)
    final=r["native_final_soc"]
    reward=reward_cash(r["native_cash_eur"],r["native_imbalance_eur"],
        trace.imbalance_kwh.to_numpy(),trace.price_id_eur_mwh.to_numpy(),
        r["native_ac_throughput_kwh"],r["native_solve_failures"]+r["native_d1_fallback"],
        r["native_shortfall_mwh"],r["native_violation_kw_sum"],final if done else None,
        env.plant.battery.e_max_kwh)
    return dict(**r,date=str(env.day_date(day)),action=action,strategy=ACTIONS[action]["name"],
        initial_soc=float(soc),reward_eur=reward,
        committed_up_kw=float(trace.d1_cap_up_kw.iloc[0]),committed_down_kw=float(trace.d1_cap_down_kw.iloc[0]),
        positive_imbalance_cash_eur=float(trace.imbalance_eur.clip(lower=0).sum()),
        negative_imbalance_cash_eur=float(-trace.imbalance_eur.clip(upper=0).sum()),
        audit_gates=len(audits),audit_ref_flags=flags,audit_net_flags=net,
        audit_reference_failures=sum(a["reference_status"]!="ok" for a in audits))


def episode(env,fs,bank,block,seed,q,folder,epsilon,training,static=None,keep=False):
    soc=.5;records=[];days=block["days"]
    day=days[0];s=daily_state(env,fs,day,seed,soc,*bank.day(day))
    for i,day in enumerate(days):
        done=i==len(days)-1
        action=static if static is not None else q.act(s,epsilon if training else 0.)
        dest=folder/f"day{i+1}"
        r=rollout_day(env,fs,bank,day,seed,soc,action,dest,done,not training)
        soc=r["native_final_soc"]
        ns=np.zeros_like(s) if done else daily_state(env,fs,days[i+1],seed,soc,*bank.day(days[i+1]))
        if training:q.observe(s,action,r["reward_eur"],ns,done)
        records.append(dict(**r,origin=block["origin"],seed=seed,step=i,state=s.tolist()))
        if training and not keep:shutil.rmtree(dest)
        s=ns
    return records


def summaries(records,e):
    d=pd.DataFrame(records)
    out=[]
    for v,g in d.groupby("variant"):
        # Salvage is an evaluation adjustment at each block endpoint only.
        end=g.sort_values("step").groupby(["origin","seed"]).tail(1)
        cash=g.native_cash_eur.sum();adj=cash+TAIL*e*sum(end.native_final_soc-.5)
        out.append(dict(variant=v,days=len(g),adjusted_eur_day=adj/len(g),
            adjusted_excl_positive_imbalance_eur_day=(adj-g.positive_imbalance_cash_eur.sum())/len(g),
            cash_eur_day=cash/len(g),abs_imbalance_kwh_day=g.native_abs_imbalance_kwh.mean(),
            throughput_kwh_day=g.native_ac_throughput_kwh.mean(),reward_eur_day=g.reward_eur.mean(),
            mean_up_kw=g.committed_up_kw.mean(),mean_down_kw=g.committed_down_kw.mean(),
            shortfall_mwh=g.native_shortfall_mwh.sum(),violations_kw=g.native_violation_kw_sum.sum(),
            failures=g.native_solve_failures.sum(),d1_fallbacks=g.native_d1_fallback.sum(),
            audit_gates=g.audit_gates.sum(),audit_ref_flags=g.audit_ref_flags.sum(),
            audit_net_flags=g.audit_net_flags.sum(),audit_reference_failures=g.audit_reference_failures.sum()))
    return pd.DataFrame(out)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data",type=Path,required=True,help="Original Exp20 output directory")
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--xlsx",type=Path,default=ROOT/"data/manakidis/System_Imbalance_Forecasting_Sensitivity_Analysis_Data_2025.xlsx")
    p.add_argument("--phase",choices=["train","development","confirmation"],default="train")
    p.add_argument("--policy",type=Path,help="Frozen checkpoint.json for evaluation")
    p.add_argument("--episode-days",type=int,default=7)
    p.add_argument("--windows-per-month",type=int,default=2)
    p.add_argument("--epochs",type=int,default=2)
    p.add_argument("--epsilon",type=float,default=.4)
    p.add_argument("--seed",type=int,default=0,help="RL exploration seed")
    p.add_argument("--smoke",action="store_true")
    p.add_argument("--resume",action="store_true")
    p.add_argument("--plan-only",action="store_true")
    p.add_argument("--keep-traces",action="store_true")
    p.add_argument("--static",action="store_true",help="Also evaluate all static allocation strategies (development only)")
    p.add_argument("--max-episodes",type=int,default=0,help="Limit new completed episodes; resume with same configuration")
    a=p.parse_args()
    if a.episode_days<2 or a.epochs<1 or a.windows_per_month<0 or not 0<=a.epsilon<=1 or a.max_episodes<0:p.error("Invalid training settings")
    m=read(a.data/"manifest.json")
    if not m.get("complete") or m["settings"]["teacher"]!="19B_combined_thr60":
        p.error("Use original completed Exp20 Combined-60 dataset")
    proto_path=ROOT/"configs/journal.yaml"
    if file_hash(proto_path)!=m["settings"]["protocol_sha256"] or file_hash(a.xlsx)!=m["settings"]["workbook_sha256"]:
        raise RuntimeError("Dataset/protocol mismatch")
    proto=load_protocol(proto_path)
    env=make_task_env("T1-Nominal",protocol=proto,c_thr_eur_mwh=20.)
    fs=VintageFeatureSpace(env,96,a.xlsx)
    if env.episode_len!=96 or not np.isclose(env.market.dt_h,.25) or env.options.settlement!="v2":raise RuntimeError("Native parity required")
    bank=Bank(env,fs,m);seed=int(m["settings"]["seeds"][0])
    if a.phase=="train":
        bb=train_windows(env,fs,m,3 if a.smoke else a.episode_days,a.windows_per_month)
        if a.smoke:bb=bb[:1]
        plan=[]
        rng=np.random.default_rng(a.seed)
        for epoch in range(1 if a.smoke else a.epochs):
            for ix in rng.permutation(len(bb)):
                plan.append(dict(epoch=epoch,variant="rl",block=bb[ix],static=None))
    else:
        if not a.policy:p.error("--policy required for evaluation")
        if a.static and a.phase!="development":p.error("Static comparisons are development-only")
        bb=blocks(m,"development" if a.phase=="development" else "validation")
        if a.smoke:bb=bb[:1]
        plan=[dict(variant=name,block=b,static=action,epoch=0) for b in bb
              for name,action in [("teacher",0),("rl",None)]+
              ([(x["name"],i) for i,x in enumerate(ACTIONS) if i] if a.static else [])]
    print(f"{a.phase}: {len(plan)} episodes, {sum(len(x['block']['days']) for x in plan)} native days",flush=True)
    if a.plan_only:
        for x in plan:print(x["variant"],x["block"]["origin"],len(x["block"]["days"]))
        return
    settings=dict(phase=a.phase,plan=plan,smoke=a.smoke,seed=a.seed,activation_seed=seed,epsilon=a.epsilon,
        manifest_sha256=file_hash(a.data/"manifest.json"),policy_sha256=file_hash(a.policy) if a.policy else None,
        actions=ACTIONS,source_hashes={f:file_hash(Path(__file__).with_name(f)) for f in ("run_22_strategic_rl.py","strategic_rl.py")})
    ck=a.out/"checkpoint.json"
    if a.resume:
        saved=read(ck)
        if saved["settings"]!=settings:raise RuntimeError("Resume configuration differs")
        q=FittedQ.restore(saved["q"]);start=saved["completed"];records=saved["records"]
    else:
        a.out.mkdir(parents=True,exist_ok=False)
        if a.phase=="train":
            b=plan[0]["block"];d=b["days"][0];s=daily_state(env,fs,d,seed,.5,*bank.day(d))
            q=FittedQ(len(s),a.seed)
        else:
            saved=read(a.policy)
            if saved["settings"]["phase"]!="train" or saved["settings"]["manifest_sha256"]!=settings["manifest_sha256"] or saved["settings"]["actions"]!=ACTIONS:
                raise RuntimeError("Policy/data mismatch")
            if saved["completed"]!=len(saved["settings"]["plan"]):raise RuntimeError("Incomplete training checkpoint")
            if saved["settings"]["source_hashes"]!=settings["source_hashes"]:
                raise RuntimeError("Frozen policy source mismatch")
            if saved["settings"]["smoke"] and not a.smoke:raise RuntimeError("Smoke policy is not a trained policy")
            q=FittedQ.restore(saved["q"])
        start=0;records=[];write(ck,dict(settings=settings,q=q.state(),records=records,completed=0))
    began=time.perf_counter()
    for i in range(start,len(plan)):
        if a.max_episodes and i-start>=a.max_episodes:break
        job=plan[i];folder=a.out/"runs"/f"{i:04d}_{job['variant']}"
        rr=episode(env,fs,bank,job["block"],seed,q,folder,a.epsilon,a.phase=="train",job["static"],a.keep_traces)
        if a.phase=="train":q.fit()
        records.extend(dict(**r,variant=job["variant"],epoch=job["epoch"],episode=i) for r in rr)
        write(ck,dict(settings=settings,q=q.state(),records=records,completed=i+1))
        pd.DataFrame(records).drop(columns=["state"]).to_csv(a.out/"daily.csv",index=False)
        print(f"{i+1}/{len(plan)} {job['variant']} {job['block']['origin']} "
              f"actions={[r['strategy'] for r in rr]} reward={sum(r['reward_eur'] for r in rr):.2f} "
              f"elapsed={(time.perf_counter()-began)/60:.1f}min",flush=True)
    if a.phase!="train" and records:
        s=summaries(records,env.plant.battery.e_max_kwh)
        s.to_csv(a.out/"summary.csv",index=False);print(s.round(3).to_string(index=False))
        if len(records)==sum(len(x["block"]["days"]) for x in plan) and not a.smoke:
            table=s.set_index("variant");base=table.loc["teacher"];rl=table.loc["rl"]
            checks=dict(profit_improved=bool(rl.adjusted_eur_day>base.adjusted_eur_day+.01),
                profit_excluding_positive_imbalance_improved=bool(rl.adjusted_excl_positive_imbalance_eur_day>base.adjusted_excl_positive_imbalance_eur_day+.01),
                imbalance_not_increased=bool(rl.abs_imbalance_kwh_day<=base.abs_imbalance_kwh_day+1e-5),
                throughput_within_5pct=bool(rl.throughput_kwh_day<=1.05*base.throughput_kwh_day+1e-5),
                native_feasibility_not_worse=bool(all(rl[k]<=base[k]+1e-5 for k in ("shortfall_mwh","violations_kw","failures","d1_fallbacks"))),
                audit_flags_not_worse=bool(rl.audit_ref_flags<=base.audit_ref_flags and rl.audit_net_flags<=base.audit_net_flags),
                audit_coverage_not_worse=bool(rl.audit_gates>=base.audit_gates and rl.audit_reference_failures<=base.audit_reference_failures))
            write(a.out/"comparison.json",dict(checks=checks,passes_relative_safeguards=all(checks.values()),
                  audit_complete=bool(rl.audit_gates==23*rl.days and rl.audit_reference_failures==0),
                  note="Relative safeguards only; audit flags are diagnostics, not proof of intent. No automatic promotion."))
    if a.phase=="train":print("Action visit counts:",dict(zip([x["name"] for x in ACTIONS],q.count.tolist())))


if __name__=="__main__":main()
