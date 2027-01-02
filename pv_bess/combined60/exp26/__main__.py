"""Experiment 26: bounded, optimization-constrained SIDC residual RL.

Collect native gate transitions, fit offline gate-level Q iteration, then
evaluate frozen policies on matched two-day development episodes.
"""
from __future__ import annotations

import argparse
from pathlib import Path
import shutil
import time
import json
import hashlib

import joblib
import numpy as np
import pandas as pd

from .learning import ACTIONS_KW, FEATURES, FittedQ, training_arrays
from .residual import attach

ROOT=Path(__file__).resolve().parents[2]
IMBALANCE_COST_EUR_MWH=50.
TAIL=.10626


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write(path,value):
    path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix(path.suffix+".tmp")
    tmp.write_text(json.dumps(value,indent=2,default=lambda x:x.item() if isinstance(x,np.generic) else str(x)),encoding="utf-8")
    tmp.replace(path)


def sha(path):
    h=hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda:f.read(2**20),b""):
            h.update(chunk)
    return h.hexdigest()


def source_hashes():
    here=Path(__file__).parent
    files=list(here.parent.glob("*.py"))+[here/n for n in ("__main__.py","learning.py","residual.py")]
    return {str(p.relative_to(ROOT)):sha(p) for p in sorted(files)}


def reward_steps(trace, initial_soc, capacity, penalty=IMBALANCE_COST_EUR_MWH):
    """Native cash excluding *all* imbalance-price cash, plus fixed physical
    deviation cost and SOC inventory change. No realized future price in state.
    Native physical degradation and native penalties are already in reward.
    """
    soc=np.r_[initial_soc,trace.soc.to_numpy(float)]
    return (trace.reward.to_numpy(float)-trace.imbalance_eur.to_numpy(float)
            -penalty/1000.*trace.absolute_imbalance_kwh.to_numpy(float)
            +TAIL*capacity*np.diff(soc))


def transitions(gates,rewards):
    """Real executed trajectories, not the optimizer's predicted objective.
    A failed baseline gate has no RL action; rewards flow through it to the next
    successful decision. The last decision receives remainder of the episode.
    """
    if not gates:
        return pd.DataFrame()
    g=sorted(gates,key=lambda r:r["episode_t"])
    ts=[int(r["episode_t"]) for r in g]
    if ts!=sorted(set(ts)) or ts[0]<0 or ts[-1]>=len(rewards):
        raise ValueError("Invalid gate timestamps")
    result=[]
    for i,row in enumerate(g):
        done=i==len(g)-1
        end=len(rewards) if done else ts[i+1]
        q=dict(row, reward_eur=float(np.sum(rewards[ts[i]:end])),
               duration_slots=end-ts[i],done=done)
        q.update({"next_"+k:0. if done else g[i+1]["s_"+k] for k in FEATURES})
        result.append(q)
    return pd.DataFrame(result)


def run_day(env,fs,bank,day,seed,soc,folder,choose,step,variant,audit):
    from combined60.benchmark import native_rollout
    from combined60.controller import make_controller
    cache,probs,policy,value=bank.day(day)
    agents=[]
    records=[]
    def factory(d,incoming):
        a=make_controller(env,fs,cache,probs,policy,value,audit=audit)
        a.backed_trade=True
        records.append(attach(a,choose,step))
        agents.append(a)
        return a
    if folder.exists():
        shutil.rmtree(folder)
    folder.mkdir(parents=True)
    r=native_rollout(env,[day],seed,float(soc),factory,folder)
    trace=pd.read_csv(folder/"native_steps_1.csv")
    if len(agents)!=1 or len(records)!=1:
        raise RuntimeError("Unexpected native agent count")
    if not np.isclose(trace.reward.sum(),r["native_cash_eur"],atol=1e-4,rtol=1e-7):
        raise RuntimeError("Native step profit mismatch")
    rows=records[0]
    for g in rows:
        mask=trace.t.between(g["delivery_start"],g["delivery_stop"]-1)
        g.update(episode_t=step*env.episode_len+g["gate_t"],
                 realized_id_kw=float(trace.loc[mask,"id_adjustment_kw"].mean()),
                 realized_target_imbalance_kwh=float(trace.loc[mask,"absolute_imbalance_kwh"].sum()))
    pd.DataFrame(rows).to_csv(folder/"residual_gates.csv",index=False)
    audits=agents[0].sidc_speculation_records
    if audits:
        pd.DataFrame(audits).to_csv(folder/"speculation.csv",index=False)
    flags=net=0
    for a in audits:
        prof=a["forecast_settlement_trade_delta_eur"]>1e-6 and a["fixed_delivery_added_imbalance_kwh"]>.001
        flags+=int(prof and a.get("target_delta_kwh",0.)>.001)
        net+=int(prof and a["planned_target_imbalance_kwh"]-a["fixed_delivery_no_trade_imbalance_kwh"]>.001)
    positive=float(trace.imbalance_eur.clip(lower=0).sum())
    rw=reward_steps(trace,soc,env.plant.battery.e_max_kwh)
    adjusted=r["native_cash_eur"]+TAIL*env.plant.battery.e_max_kwh*(r["native_final_soc"]-soc)
    result=dict(**r,variant=variant,date=str(env.day_date(day)),initial_soc=float(soc),
        adjusted_eur=float(adjusted),adjusted_excl_positive_eur=float(adjusted-positive),
        reward_eur=float(rw.sum()),positive_imbalance_cash_eur=positive,
        committed_up_kw=float(trace.d1_cap_up_kw.iloc[0]),committed_down_kw=float(trace.d1_cap_down_kw.iloc[0]),
        id_sell_kwh=float(trace.id_sell_kwh.sum()),id_buy_kwh=float(trace.id_buy_kwh.sum()),
        gates=len(rows),proposals=sum(g["action_index"]!=0 for g in rows),
        accepted=sum(g["accepted"] for g in rows),rejected=sum(g["status"]=="rejected" for g in rows),
        mean_abs_submitted_residual_kw=float(np.mean([abs(g["executed_delta_kw"]) for g in rows])) if rows else 0.,
        audit_gates=len(audits),audit_ref_flags=flags,audit_net_flags=net,
        audit_reference_failures=sum(a["reference_status"]!="ok" for a in audits))
    return result,rows,rw


def report(rows,out,complete,n_blocks):
    d=pd.DataFrame(rows)
    d.to_csv(out/"daily.csv",index=False)
    summary=[]
    for v,g in d.groupby("variant"):
        summary.append(dict(variant=v,days=len(g),adjusted_eur_day=g.adjusted_eur.mean(),
            adjusted_excl_positive_eur_day=g.adjusted_excl_positive_eur.mean(),
            training_reward_eur_day=g.reward_eur.mean(),cash_eur_day=g.native_cash_eur.mean(),
            abs_imbalance_kwh_day=g.native_abs_imbalance_kwh.mean(),
            ac_throughput_kwh_day=g.native_ac_throughput_kwh.mean(),
            id_sell_kwh_day=g.id_sell_kwh.mean(),id_buy_kwh_day=g.id_buy_kwh.mean(),
            shortfall_mwh=g.native_shortfall_mwh.sum(),violations_kw=g.native_violation_kw_sum.sum(),
            failures=g.native_solve_failures.sum(),baseline_backing_rejections=g.native_sidc_rejected.sum(),
            gates=g.gates.sum(),proposals=g.proposals.sum(),accepted=g.accepted.sum(),rejected=g.rejected.sum(),
            audit_ref_flags=g.audit_ref_flags.sum(),audit_net_flags=g.audit_net_flags.sum()))
    summary=pd.DataFrame(summary)
    summary.to_csv(out/"summary.csv",index=False)
    if set(d.variant)=={"teacher","rl"}:
        metrics=["adjusted_eur","adjusted_excl_positive_eur","reward_eur","native_abs_imbalance_kwh",
                 "native_ac_throughput_kwh","native_shortfall_mwh","native_violation_kw_sum"]
        paired=d.groupby(["origin","seed","variant"])[metrics].sum().unstack("variant")
        delta=paired.xs("rl",axis=1,level="variant")-paired.xs("teacher",axis=1,level="variant")
        delta.add_suffix("_rl_minus_teacher").to_csv(out/"paired_block_delta.csv")
    print(summary.round(3).to_string(index=False),flush=True)
    write(out/"summary.json",dict(complete=complete,completed_blocks=n_blocks,variants=summary.to_dict("records")))


def fit(args):
    ck=read(args.data/"checkpoint.json")
    if ck["settings"]["phase"]!="collect":
        raise RuntimeError("Expected collection output")
    if ck["completed"]!=len(ck["settings"]["plan"]):
        raise RuntimeError("Finish collection first (or use a complete smoke run)")
    files=[args.data/"transitions"/f"{i:04d}.csv" for i in range(ck["completed"])]
    parts=[pd.read_csv(x) for x in files if x.exists() and x.stat().st_size>1]
    if not parts:
        raise RuntimeError("No recorded gate transitions")
    frame=pd.concat(parts,ignore_index=True)
    if ck["settings"]["source_hashes"]!=source_hashes():
        raise RuntimeError("Source changed since collection; use a matching run")
    model=FittedQ(margin=args.margin,gamma=args.gamma,rounds=args.rounds,seed=args.seed,
                 min_action_samples=args.min_action_samples,min_leaf=args.min_leaf,trees=args.trees)
    model.fit(*training_arrays(frame))
    args.out.mkdir(parents=True,exist_ok=False)
    joblib.dump(dict(model=model,features=FEATURES,actions=ACTIONS_KW,
                     manifest_sha256=ck["settings"]["manifest_sha256"],
                     protocol_source_hashes=ck["settings"]["source_hashes"],
                     smoke=ck["settings"]["smoke"]),args.out/"policy.joblib")
    write(args.out/"fit.json",dict(transitions=len(frame),counts=model.counts.tolist(),
        rounds=args.rounds,margin=args.margin,gamma=args.gamma,
        bootstrap_change_mae_eur=model.history,smoke=ck["settings"]["smoke"],
        note="Training Bellman target change, not held-out policy performance."))
    print(f"Fitted Q: {len(frame)} transitions, action counts {model.counts.tolist()}",flush=True)
    print(f"Saved {args.out/'policy.joblib'}",flush=True)


def rollout(args):
    from combined60.benchmark import blocks
    from combined60.controller import CONTROLLER_NAME,NATIVE_DEGRADATION_EUR_MWH
    from combined60.forecasting import Bank
    from combined60.forecast_features import VintageFeatureSpace
    from pv_bess_gym.benchmark.tasks import load_protocol,make_task_env
    m=read(args.data/"manifest.json")
    if (not m.get("complete") or m["settings"]["teacher"]!=CONTROLLER_NAME
        or m["settings"].get("teacher_model") is not None):
        raise RuntimeError("Use original completed Exp20 dataset, no learned teacher")
    proto=ROOT/"configs/journal.yaml"
    if sha(proto)!=m["settings"]["protocol_sha256"] or sha(args.xlsx)!=m["settings"]["workbook_sha256"]:
        raise RuntimeError("Protocol/workbook differs from source bank")
    env=make_task_env("T1-Nominal",protocol=load_protocol(proto),c_thr_eur_mwh=NATIVE_DEGRADATION_EUR_MWH)
    if env.episode_len!=96 or not np.isclose(env.market.dt_h,.25) or env.options.settlement!="v2":
        raise RuntimeError("Native parity required")
    fs=VintageFeatureSpace(env,96,args.xlsx)
    bank=Bank(env,fs,m)
    collect=args.phase=="collect"
    model=None
    if not collect:
        if not args.policy:
            raise ValueError("--policy is required")
        p=joblib.load(args.policy)  # Only load own locally generated policy files.
        if (tuple(p["features"])!=FEATURES or not np.array_equal(p["actions"],ACTIONS_KW)
            or p["manifest_sha256"]!=sha(args.data/"manifest.json")
            or p["protocol_source_hashes"]!=source_hashes()):
            raise RuntimeError("Policy/bank/source mismatch")
        if p["smoke"] and not args.smoke:
            raise RuntimeError("Smoke-trained policy only allowed in smoke evaluation")
        model=p["model"]
    split={"collect":"train","development":"development","confirmation":"validation"}[args.phase]
    bb=blocks(m,split)
    if args.smoke:
        bb=bb[:1]
    seeds=args.activation_seeds or [int(m["settings"]["seeds"][0])]
    if not bb or len(seeds)!=len(set(seeds)):
        raise ValueError("No eligible blocks or duplicate seeds")
    jobs=[dict(block=b,seed=s,epoch=e) for e in range(args.epochs if collect and not args.smoke else 1)
          for b in bb for s in seeds]
    dates={r["day"]:r["date"] for r in m["settings"]["rows"]}
    for j in jobs:
        for day in j["block"]["days"]:
            if str(env.day_date(day))!=dates[day]:
                raise RuntimeError("Calendar mismatch")
        if np.any(np.diff([env.day_start_index(day) for day in j["block"]["days"]])!=env.episode_len):
            raise RuntimeError("Nonconsecutive delivery dates")
    settings=dict(phase=args.phase,plan=jobs,smoke=args.smoke,exploration_seed=args.seed,
        manifest_sha256=sha(args.data/"manifest.json"),policy_sha256=sha(args.policy) if args.policy else None,
        source_hashes=source_hashes())
    ck=args.out/"checkpoint.json"
    if args.resume:
        saved=read(ck)
        if saved["settings"]!=settings:
            raise RuntimeError("Resume configuration differs")
        start,rows=saved["completed"],saved["rows"]
    else:
        args.out.mkdir(parents=True,exist_ok=False)
        start,rows=0,[]
        write(ck,dict(settings=settings,completed=0,rows=[]))
    variants=("explore",) if collect else ("teacher","rl")
    completed=start
    began=time.monotonic()
    print(f"{args.phase}: {len(jobs)} two-day blocks, {len(jobs)*2*len(variants)} native days",flush=True)
    for i in range(start,len(jobs)):
        if args.max_blocks and i-start>=args.max_blocks:
            break
        j=jobs[i]
        rr=[]
        for variant in variants:
            rng=np.random.default_rng(np.random.SeedSequence([args.seed,i]))
            if variant=="explore":
                # Zero residual half the time, remaining mass on the four alternatives.
                choose=lambda x:int(rng.choice(len(ACTIONS_KW),p=[.5,.125,.125,.125,.125]))
            elif variant=="teacher":
                choose=lambda x:0
            else:
                choose=model.act
            soc=.5
            gate_rows,rewards=[],[]
            for step,day in enumerate(j["block"]["days"]):
                folder=args.out/"runs"/f"{i:04d}_{variant}"/f"day{step+1}"
                r,g,rw=run_day(env,fs,bank,day,j["seed"],soc,folder,choose,step,variant,not collect)
                soc=r["native_final_soc"]
                gate_rows.extend(g)
                rewards.extend(rw)
                rr.append(dict(**r,origin=j["block"]["origin"],step=step,seed=j["seed"],epoch=j["epoch"]))
                print(f"{i+1}/{len(jobs)} {variant} {r['date']} adjusted={r['adjusted_eur']:.2f} "
                      f"accepted={r['accepted']}/{r['proposals']} elapsed={(time.monotonic()-began)/60:.1f}min",flush=True)
            if collect:
                tr=transitions(gate_rows,rewards)
                if len(tr):
                    tr["origin"]=j["block"]["origin"]
                    tr["seed"]=j["seed"]
                    tr["epoch"]=j["epoch"]
                dest=args.out/"transitions"/f"{i:04d}.csv"
                dest.parent.mkdir(parents=True,exist_ok=True)
                tr.to_csv(dest,index=False)
        rows.extend(rr)
        completed=i+1
        write(ck,dict(settings=settings,completed=completed,rows=rows))
    if rows:
        report(rows,args.out,completed==len(jobs),completed)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--phase",choices=["collect","fit","development","confirmation"],required=True)
    p.add_argument("--data",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--policy",type=Path)
    p.add_argument("--xlsx",type=Path,default=ROOT/"data/manakidis/System_Imbalance_Forecasting_Sensitivity_Analysis_Data_2025.xlsx")
    p.add_argument("--smoke",action="store_true")
    p.add_argument("--resume",action="store_true")
    p.add_argument("--max-blocks",type=int,default=0)
    p.add_argument("--epochs",type=int,default=1)
    p.add_argument("--activation-seeds",type=int,nargs="+")
    p.add_argument("--seed",type=int,default=0)
    p.add_argument("--margin",type=float,default=1.)
    p.add_argument("--gamma",type=float,default=1.)
    p.add_argument("--rounds",type=int,default=20)
    p.add_argument("--min-action-samples",type=int,default=20)
    p.add_argument("--min-leaf",type=int,default=8)
    p.add_argument("--trees",type=int,default=64)
    args=p.parse_args()
    if args.max_blocks<0 or args.epochs<1 or args.seed<0:
        p.error("Invalid experiment settings")
    if args.phase=="fit":
        fit(args)
    else:
        rollout(args)


if __name__=="__main__":
    main()
