"""Exp23: multi-discrete, action-conditioned finite-horizon strategic MPC.
Use original Exp20 causal bank; paired training rollouts, frozen development and confirmation.
Run from pv_bess. No changes to native settlement or RT safety logic.
"""
from __future__ import annotations
import argparse
from pathlib import Path
import shutil
import time
import numpy as np
import pandas as pd
import cvxpy as cp
from parameter_rl import ACTIONS,TAIL,ParameterQ,candidates
from strategic_rl import DAM_PENALTY,reward_cash
from run_22_strategic_rl import Bank,train_windows,daily_state,summaries
from run_20_continuation import ROOT,make_teacher
from run_15a import native_rollout,file_hash
from run_seasonal_values import read,write
from run_21_iteration import blocks
from run_exp6_native import PilotAgent
from features_stage2 import VintageFeatureSpace
from pv_bess_gym.benchmark.tasks import load_protocol,make_task_env

class ParameterAgent(PilotAgent):
    def _d1_problem(self,n):
        base,h=super()._d1_problem(n)
        a=self.parameters
        c=list(base.constraints)
        c += [h["cap_up"]<=a["up"]*self.reserve_power_cap_kw,
              h["cap_down"]<=a["down"]*self.reserve_power_cap_kw]
        obj=base.objective.expr
        if a["dam"] is not None:
            b=self.battery_cfg
            budget=a["dam"]*(b.soc_max-b.soc_min)*b.e_max_kwh
            obj-=DAM_PENALTY*cp.pos(self.dt_hours*cp.sum(h["p_dis"])-budget)
        return cp.Problem(cp.Maximize(obj),c),h

def agent_for(env,fs,cache,probs,policy,value,action,audit=False):
    if action==0:
        a=make_teacher(env,fs,cache,probs,policy,value)
    else:
        par=ACTIONS[action]
        a=ParameterAgent(env,fs,cache,[],"original",True,True,value,.5,25.,
            backed_trade=False,rt_tracking="all",imbalance_reward=False,
            synthetic_policy=policy,synthetic_probabilities=probs,
            audit_sidc=audit,midnight_value=par["midnight"],feasibility_recovery=True,
            cycling_penalty_eur_mwh=40.)
        a.config.reserve_buffer_mode="proportional";a.config.feasibility_recovery=True
        a.config.terminal_energy_value_eur_per_kwh=par["midnight"]
        a.config.throughput_penalty_eur_mwh+=20.
        a.parameters=par
    a.audit_sidc=audit
    return a

def rollout_day(env,fs,bank,day,seed,soc,action,folder,audit):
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
        r["native_shortfall_mwh"],r["native_violation_kw_sum"],None,
        env.plant.battery.e_max_kwh)
    reward+=TAIL*env.plant.battery.e_max_kwh*(final-soc)
    return dict(**r,**{k:v for k,v in ACTIONS[action].items() if k != "name"},date=str(env.day_date(day)),action=action,strategy=ACTIONS[action]["name"],
        initial_soc=float(soc),reward_eur=reward,
        committed_up_kw=float(trace.d1_cap_up_kw.iloc[0]),committed_down_kw=float(trace.d1_cap_down_kw.iloc[0]),
        positive_imbalance_cash_eur=float(trace.imbalance_eur.clip(lower=0).sum()),
        negative_imbalance_cash_eur=float(-trace.imbalance_eur.clip(upper=0).sum()),
        audit_gates=len(audits),audit_ref_flags=flags,audit_net_flags=net,
        audit_reference_failures=sum(a["reference_status"]!="ok" for a in audits))


def experiment_block(env,fs,bank,job,seed,q,counts,rng,folder,training,n_candidates,keep,episode_no):
    soc=.5; records=[]; days=job["block"]["days"]
    for i,day in enumerate(days):
        s=daily_state(env,fs,day,seed,soc,*bank.day(day))
        h=len(days)-i
        if training:
            ids=candidates(counts,rng,n_candidates)
            # Teacher-biased exploratory behavior; every branch is recorded.
            chosen=0 if rng.random()<.5 else int(rng.choice(ids[1:]))
        else:
            chosen=0 if job["variant"]=="teacher" else q.act(s,h)
            ids=[chosen]
        branches=[]
        for action in ids:
            dest=folder/f"day{i+1}"/f"a{action:03d}"
            r=rollout_day(env,fs,bank,day,seed,soc,action,dest,not training)
            final=r["native_final_soc"]
            ns=None
            if training and h>1:
                ns=daily_state(env,fs,days[i+1],seed,final,*bank.day(days[i+1])).tolist()
            branches.append(dict(**r,origin=job["block"]["origin"],seed=seed,step=i,
                state=s.tolist(),next_state=ns,pair_id=f"{episode_no}:{i}",
                selected=action==chosen,variant=job["variant"],epoch=job["epoch"],episode=episode_no,
                horizon=h))
            if training:
                counts[action]+=1
                if not keep:shutil.rmtree(dest)
        ref=next((x for x in branches if x["action"]==0),None)
        for r in branches:
            if ref is not None:
                r["paired_reward_delta_eur"]=r["reward_eur"]-ref["reward_eur"]
                r["paired_imbalance_delta_kwh"]=r["native_abs_imbalance_kwh"]-ref["native_abs_imbalance_kwh"]
            if not training and job["variant"]=="rl":
                v=q.values(s,h);r["predicted_advantage_eur"]=float(v[chosen]-v[0])
        soc=next(x["native_final_soc"] for x in branches if x["selected"])
        records.extend(branches)
    return records

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data",type=Path,required=True,help="Original complete Exp20 directory")
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--xlsx",type=Path,default=ROOT/"data/manakidis/System_Imbalance_Forecasting_Sensitivity_Analysis_Data_2025.xlsx")
    p.add_argument("--phase",choices=["train","development","confirmation"],default="train")
    p.add_argument("--policy",type=Path)
    p.add_argument("--episode-days",type=int,default=7)
    p.add_argument("--windows-per-month",type=int,default=2)
    p.add_argument("--epochs",type=int,default=1)
    p.add_argument("--candidates",type=int,default=2,help="Non-teacher branches per training state")
    p.add_argument("--margin-eur",type=float,default=10.)
    p.add_argument("--min-pair",type=int,default=2)
    p.add_argument("--seed",type=int,default=0)
    p.add_argument("--activation-seeds",type=int,nargs="+")
    p.add_argument("--smoke",action="store_true")
    p.add_argument("--resume",action="store_true")
    p.add_argument("--plan-only",action="store_true")
    p.add_argument("--keep-traces",action="store_true")
    p.add_argument("--max-episodes",type=int,default=0)
    a=p.parse_args()
    if a.episode_days<2 or a.windows_per_month<0 or a.epochs<1 or not 1<=a.candidates<len(ACTIONS) or a.margin_eur<0 or a.min_pair<1 or a.max_episodes<0:
        p.error("Invalid experiment settings")
    m=read(a.data/"manifest.json")
    if not m.get("complete") or m["settings"]["teacher"]!="19B_combined_thr60":
        p.error("Use original completed Exp20 dataset")
    proto_path=ROOT/"configs/journal.yaml"
    if file_hash(proto_path)!=m["settings"]["protocol_sha256"] or file_hash(a.xlsx)!=m["settings"]["workbook_sha256"]:
        raise RuntimeError("Dataset/protocol mismatch")
    env=make_task_env("T1-Nominal",protocol=load_protocol(proto_path),c_thr_eur_mwh=20.)
    fs=VintageFeatureSpace(env,96,a.xlsx)
    if env.episode_len!=96 or not np.isclose(env.market.dt_h,.25) or env.options.settlement!="v2":
        raise RuntimeError("Native parity required")
    bank=Bank(env,fs,m)
    seeds=a.activation_seeds or [int(m["settings"]["seeds"][0])]
    if len(set(seeds))!=len(seeds):p.error("Activation seeds must be unique")
    rng=np.random.default_rng(a.seed)
    training=a.phase=="train"
    if training:
        bb=train_windows(env,fs,m,3 if a.smoke else a.episode_days,a.windows_per_month)
        if a.smoke:bb=bb[:1]
        plan=[dict(epoch=e,variant="paired",block=bb[j],seed=seed)
              for e in range(1 if a.smoke else a.epochs)
              for j in rng.permutation(len(bb)) for seed in seeds]
    else:
        if not a.policy:p.error("--policy required for evaluation")
        bb=blocks(m,"development" if a.phase=="development" else "validation")
        if a.smoke:bb=bb[:1]
        plan=[dict(epoch=0,variant=v,block=b,seed=seed)
              for b in bb for seed in seeds for v in ("teacher","rl")]
    n_days=sum(len(x["block"]["days"]) for x in plan)
    print(f"{a.phase}: {len(plan)} episodes, {n_days*(1+a.candidates if training else 1)} native rollout days",flush=True)
    if a.plan_only:
        for x in plan:print(x["variant"],x["block"]["origin"],x["seed"],len(x["block"]["days"]))
        return
    sources=("run_23_parameter_rl.py","parameter_rl.py","run_22_strategic_rl.py","strategic_rl.py","run_20_continuation.py")
    settings=dict(phase=a.phase,plan=plan,smoke=a.smoke,seed=a.seed,candidates=a.candidates,
        margin=a.margin_eur,min_pair=a.min_pair,manifest_sha256=file_hash(a.data/"manifest.json"),
        policy_sha256=file_hash(a.policy) if a.policy else None,actions=ACTIONS,
        source_hashes={f:file_hash(Path(__file__).with_name(f)) for f in sources})
    ck=a.out/"checkpoint.json"
    if a.resume:
        saved=read(ck)
        if saved["settings"]!=settings:raise RuntimeError("Resume configuration differs")
        records=saved["records"];start=saved["completed"]
        counts=np.asarray(saved["counts"],int);rng.bit_generator.state=saved["rng"]
        q=ParameterQ.restore(saved["q"]) if saved["q"] else None
    else:
        a.out.mkdir(parents=True,exist_ok=False)
        start=0;records=[];counts=np.zeros(len(ACTIONS),int);q=None
        if not training:
            saved=read(a.policy); ss=saved["settings"]
            if ss["phase"]!="train" or ss["manifest_sha256"]!=settings["manifest_sha256"] or ss["source_hashes"]!=settings["source_hashes"] or ss["actions"]!=ACTIONS:
                raise RuntimeError("Policy/data/source mismatch")
            if saved["completed"]!=len(ss["plan"]) or not saved["q"] or (ss["smoke"] and not a.smoke):
                raise RuntimeError("Complete non-smoke training policy required")
            q=ParameterQ.restore(saved["q"])
            if len(q.weights)<max(len(x["block"]["days"]) for x in plan):raise RuntimeError("Policy horizon too short")
        write(ck,dict(settings=settings,records=records,completed=0,counts=counts.tolist(),rng=rng.bit_generator.state,q=q.state() if q else None))
    began=time.perf_counter(); completed=start
    for i in range(start,len(plan)):
        if a.max_episodes and i-start>=a.max_episodes:break
        j=plan[i];folder=a.out/"runs"/f"{i:04d}_{j['variant']}"
        rr=experiment_block(env,fs,bank,j,j["seed"],q,counts,rng,folder,training,a.candidates,a.keep_traces,i)
        records.extend(rr);completed=i+1
        write(ck,dict(settings=settings,records=records,completed=completed,counts=counts.tolist(),rng=rng.bit_generator.state,q=q.state() if q else None))
        pd.DataFrame(records).drop(columns=["state","next_state"]).to_csv(a.out/"daily.csv",index=False)
        selected=[r for r in rr if r["selected"]]
        print(f"{completed}/{len(plan)} {j['variant']} {j['block']['origin']} actions={[r['action'] for r in selected]} reward={sum(r['reward_eur'] for r in selected):.2f} elapsed={(time.perf_counter()-began)/60:.1f}min",flush=True)
    if records:
        # Regenerate CSV even when resuming after final fit/output interruption.
        pd.DataFrame(records).drop(columns=["state","next_state"]).to_csv(a.out/"daily.csv",index=False)
    if training and completed==len(plan):
        q=ParameterQ(len(records[0]["state"]),a.margin_eur,a.min_pair)
        q.fit(records,max(len(x["block"]["days"]) for x in plan))
        write(ck,dict(settings=settings,records=records,completed=completed,counts=counts.tolist(),rng=rng.bit_generator.state,q=q.state()))
        pd.DataFrame([dict(**par,action=i,visits=int(counts[i]),supported=bool(q.supported()[i])) for i,par in enumerate(ACTIONS)]).to_csv(a.out/"action_support.csv",index=False)
        d=pd.DataFrame(records)
        d[d.action!=0].groupby("action").agg(visits=("action","size"),
            mean_paired_reward_delta_eur=("paired_reward_delta_eur","mean"),
            mean_paired_imbalance_delta_kwh=("paired_imbalance_delta_kwh","mean"),
            positive_reward_fraction=("paired_reward_delta_eur",lambda x:float((x>0).mean()))
            ).reset_index().merge(pd.DataFrame([dict(**par,action=i) for i,par in enumerate(ACTIONS)]),on="action").to_csv(a.out/"paired_summary.csv",index=False)
        terminal_error=np.array([q.values(r["state"],1)[r["action"]]-r["reward_eur"] for r in records])
        write(a.out/"fit_diagnostics.json",dict(in_sample_one_day_mae_eur=float(np.mean(abs(terminal_error))),
            in_sample_one_day_bias_eur=float(np.mean(terminal_error)),training_transitions=len(records),
            distinct_dates=int(d.date.nunique()),supported_actions=int(q.supported().sum()),
            note="In-sample diagnostics only; not evidence of generalization."))
        print(f"Fitted {len(q.weights)} horizons; {q.supported().sum()}/{len(ACTIONS)} supported combinations")
    if not training and records:
        s=summaries(records,env.plant.battery.e_max_kwh);s.to_csv(a.out/"summary.csv",index=False)
        print(s.round(3).to_string(index=False))
        if completed==len(plan) and not a.smoke:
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
                note="Relative safeguards, not proof of intent; no automatic promotion."))

if __name__=="__main__":main()
