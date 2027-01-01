"""Exp20: Combined-60 counterfactual joint-MPC terminal value data only.

Run from pv_bess. No value model is fitted/deployed here. Branches at b use
independent SOC interventions; features are captured at the earlier MPC
decision g=b-32, not at b. Actual suffix cash is a supervised target only.
"""
from __future__ import annotations
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import datetime as dt
import json
import os
from pathlib import Path
import time
import numpy as np
import pandas as pd

from run_15a import ROOT, file_hash, summarize_visible, intraday_context
from run_seasonal_values import (TRAIN_MONTHS, HOLDOUT_MONTHS, read, write,
    windows, init_worker)
from fast_intraday_replay import clone, SnapshotUnavailable
from exact_solve_cache import configure as configure_solve, statistics as solve_statistics
from pv_bess_gym.benchmark.tasks import load_protocol, make_task_env
from features_stage2 import VintageFeatureSpace
from run_stage3_skill import eligible_days
from run_mpc_horizons import fit_lookahead_regime
from run_exp8_joint import cache_day
from run_exp6_native import PilotAgent
from imbalance_downside import fit_training_spreads
from synthetic_settlement import SyntheticPolicy

TEACHER = "19B_combined_thr60"
H = 32
TAIL = .10626
SOCS = [.05, .275, .5, .725, .95]
SLOTS = [40, 56, 72, 88]


def make_teacher(env, fs, cache, probs, policy, value, model=None, day=None):
    cls=PilotAgent
    if model is not None:
        from exp21_value import learned_class
        cls=learned_class()
    a = cls(env, fs, cache, [], "original", True, True, value, .5, 25.,
        backed_trade=False, rt_tracking="all", imbalance_reward=False,
        synthetic_policy=policy, synthetic_probabilities=probs,
        audit_sidc=False, midnight_value=TAIL, feasibility_recovery=True,
        cycling_penalty_eur_mwh=40.)
    if model is not None:
        a.value_model=model; a.value_day=int(day)
    a.config.reserve_buffer_mode = "proportional"
    a.config.feasibility_recovery = True
    a.config.terminal_energy_value_eur_per_kwh = TAIL
    a.config.throughput_penalty_eur_mwh += 20.
    return a


def month_bank(env, fs, rows, all_rows):
    """Seasonal split, causal forecast fit. No held-out months or dev days
    enter the forecast training/calibration pool. Skip cold starts explicitly:
    a strict-only fallback would be a different teacher."""
    month = rows[0]["month"]
    days = sorted({r["day"] for r in rows})
    dev = {r["day"] for r in all_rows if r["split"] == "development"}
    dates = [dt.date.fromisoformat(str(env.day_date(d))) for d in range(env.num_days)]
    pool = [d for d, date in enumerate(dates) if date.year == 2025
            and date.month in TRAIN_MONTHS and date.month != month and d not in dev]
    cut = fs.decision_time(env.day_start_index(days[0]), 0)
    available = eligible_days(fs, pool, env.day_start_index, cut, 120)
    cal = available[-14:]
    train = eligible_days(fs, available[:-14], env.day_start_index,
                           fs.decision_time(env.day_start_index(cal[0]), 0),
                           14*1440) if cal else []
    meta = dict(train_dates=[str(env.day_date(d)) for d in train],
                calibration_dates=[str(env.day_date(d)) for d in cal],
                cutoff=str(cut), mode="combined")
    if len(train) < 7 or len(cal) < 7:
        return None, dict(meta, mode="skipped", reason="insufficient causal forecast history")
    try:
        clf, delta = fit_lookahead_regime(fs, train, cal, env.day_start_index)
        policy = SyntheticPolicy(tuple(fit_training_spreads(fs, train, env.day_start_index)),
                                 epsilon=5., alpha=.10, beta=.025, confidence=.95)
    except ValueError as exc:
        return None, dict(meta, mode="skipped", reason=str(exc))
    ix = np.concatenate([np.arange(env.day_start_index(d), env.day_start_index(d)+fs.L)
                         for d in train])
    bat, grid = env.plant.battery, env.plant.grid
    value = float(np.nanmedian(fs.dam[ix])*bat.eta_nom*(1-grid.loss_frac)/1000)
    if not np.isfinite(value):
        raise RuntimeError("Nonfinite terminal baseline")
    meta.update(value_eur_kwh=value, regime_spreads_eur_mwh=delta.tolist())
    return (clf, delta, policy, value), meta


def features(env, fs, a, obs, day, g, b):
    """Only data observable at g. Summaries of the post-horizon period use
    forecasts issued by g; no measured future PV, prices, activation or SOC."""
    z = intraday_context(env, fs, a, obs, day, g)
    z.update(decision_slot=g, terminal_slot=b, slots_to_midnight=96-b,
             origin_soc=float(obs["physical"][0]))
    x, _ = fs.block_features(env.day_start_index(day), g, fs.L)
    j = b-g
    for name in ("pv_fc_t", "dam_t", "cup_t", "cdn_t", "id_spread_t"):
        z.update(summarize_visible(x[j:,fs.feat_names.index(name)], "tail_"+name))
    pos = np.asarray(a._day_ahead_schedule[g:],float)+np.asarray(env.id_adjustment_profile_kw[g:],float)
    z.update(summarize_visible(pos[j:],"tail_known_position"))
    # Same reference information as current teacher; deliberately preserves
    # Exp19's SIDC proxy assumption, not a genuine executable market quote.
    c = a._day_ahead_context_chunks(obs)[g:fs.L]
    z.update(summarize_visible(c[j:,0],"tail_teacher_pv"))
    z.update(summarize_visible(c[j:,2],"tail_teacher_id_reference"))
    return z


def reset(env, fs, day, seed, cache, probs, policy, value, model=None):
    a = make_teacher(env,fs,cache,probs,policy,value,model,day)
    a.reset()
    obs,_ = env.reset(options={"day":int(day),"soc_init":.5,"activation_seed":int(seed)})
    return a, obs


def step(e, a, o, t):
    o,r,term,trunc,info = e.step(a.act(o))
    if bool(term or trunc) != (t == e.episode_len-1):
        raise RuntimeError("Unexpected episode termination")
    return o, float(r), info


def suffix(e, a, o, b, soc):
    e.battery.soc=float(soc)
    o=e._get_obs()
    if not np.isclose(float(o["physical"][0]),soc,atol=1e-5):
        raise RuntimeError("SOC intervention failed")
    start_fail=int(a.solve_failures)
    start_conflict=int(a.rt_priority_conflicts)
    start_guard=int(a.guard_infeasible)
    start_id=int(a.id_failures)
    start_fallback=int(a.fallback_steps)
    cash=imb=through=short=violation=0.
    for t in range(b,e.episode_len):
        o,r,info=step(e,a,o,t)
        cash+=r-float(info["dam_eur"])-float(info["afrr_capacity_eur"])
        imb+=abs(float(info["imbalance_kwh"]))
        through+=float(info["throughput_kwh"])
        short+=float(info["shortfall_mwh"])
        violation=max(violation,abs(float(info["violation_kw"])))
    final=float(e.battery.soc)
    val=cash+TAIL*e.plant.battery.e_max_kwh*final
    return dict(initial_soc=float(soc), initial_energy_kwh=float(soc*e.plant.battery.e_max_kwh),
        final_soc=final, suffix_native_cash_eur=cash, suffix_value_eur=val,
        regularized_value_eur=val-.04*through,
        abs_imbalance_kwh=imb, throughput_kwh=through, native_shortfall_mwh=short, max_native_violation_kw=violation,
        id_failures=int(a.id_failures)-start_id, fallback_steps=int(a.fallback_steps)-start_fallback,
        solve_failures=int(a.solve_failures)-start_fail,
        rt_priority_conflicts=int(a.rt_priority_conflicts)-start_conflict,
        guard_infeasible=int(a.guard_infeasible)-start_guard,
        feasible_label=(int(a.solve_failures)==start_fail and
                        int(a.rt_priority_conflicts)==start_conflict and
                        int(a.guard_infeasible)==start_guard and int(a.id_failures)==start_id and
                        int(a.fallback_steps)==start_fallback and short<=1e-7 and violation<=1e-5))


def slow(env, fs, day, seed, cache, probs, policy, value, b, soc, prefix, model=None):
    a,o=reset(env,fs,day,seed,cache,probs,policy,value,model)
    for t in range(b):
        o,r,info=step(env,a,o,t)
        np.testing.assert_allclose([r,env.battery.soc,info["scheduled_position_kw"]],
                                  prefix[t],atol=1e-5,rtol=0.)
    return suffix(env,a,o,b,soc)


def collect(env,fs,row,seed,cache,probs,policy,value,args,verify=False):
    day=row["day"]; folder=args.out/"jobs"/row["date"]/f"seed{seed}"
    done=folder/"complete.json"
    if done.exists(): return 0
    start=time.perf_counter()
    # Do not let cache hits hide prefix-copy errors during parity verification.
    configure_solve(args.cache_identical_solves and not verify,args.profile_solves)
    a,o=reset(env,fs,day,seed,cache,probs,policy,value,args.teacher_spec)
    origins={b-H:b for b in args.branch_slots}
    contexts={}; prefix=[]; audit=None
    for t in range(max(args.branch_slots)+1):
        if t in origins:
            b=origins[t]
            contexts[b]=features(env,fs,a,o,day,t,b)
        if t in args.branch_slots:
            b=t; before=float(o["physical"][0])
            group=[]
            for soc in args.soc_grid:
                path=folder/f"slot{b}_soc{soc:g}.json"
                if path.exists(): label=read(path)["label"]
                else:
                    try:
                        e,branch,bo=clone(env,a,o,fs)
                    except SnapshotUnavailable as exc:
                        # Keep the main prefix intact: use separate native env.
                        proto=load_protocol(ROOT/"configs/journal.yaml")
                        e=make_task_env("T1-Nominal",protocol=proto,c_thr_eur_mwh=20.)
                        label=slow(e,fs,day,seed,cache,probs,policy,value,b,soc,prefix,args.teacher_spec)
                    else:
                        label=suffix(e,branch,bo,b,soc)
                    write(path,dict(label=label))
                if verify and audit is None:
                    audit=(b,soc,label,list(prefix))
                group.append(label)
            ref=next(x for x in group if np.isclose(x["initial_soc"],.5))
            rows=[dict(date=row["date"],split=row["split"],month=row["month"],
                       activation_seed=seed,decision_slot=b-H,terminal_slot=b,
                       observed_prebranch_soc=before,prefix_solve_failures=int(a.solve_failures),**x,
                       relative_value_eur=x["suffix_value_eur"]-ref["suffix_value_eur"],
                       relative_regularized_value_eur=x["regularized_value_eur"]-ref["regularized_value_eur"],
                       reference_feasible=ref["feasible_label"]) for x in group]
            write(folder/f"slot{b}.json",dict(context=contexts[b],labels=rows))
        if t==max(args.branch_slots): break
        o,r,info=step(env,a,o,t)
        prefix.append([r,float(env.battery.soc),float(info["scheduled_position_kw"])])
    if audit:
        b,soc,expected,pr=audit
        actual=slow(env,fs,day,seed,cache,probs,policy,value,b,soc,pr,args.teacher_spec)
        for k in expected:
            np.testing.assert_allclose(actual[k],expected[k],atol=1e-4,rtol=0.,
                                       err_msg=f"Snapshot parity {k}")
    secs=time.perf_counter()-start
    write(done,dict(seconds=secs,verified=bool(audit),stats=solve_statistics()))
    return secs


def worker(row,seed,cache,probs,policy,value,args):
    import run_seasonal_values as base
    return row,seed,collect(base._worker_env,base._worker_fs,row,seed,
                            cache,probs,policy,value,args)


def export(args,rows,seeds):
    labels=[];contexts=[]
    for row in rows:
        for seed in seeds:
            folder=args.out/"jobs"/row["date"]/f"seed{seed}"
            if not (folder/"complete.json").exists():continue
            for b in args.branch_slots:
                job=read(folder/f"slot{b}.json")
                labels.extend(job["labels"])
                contexts.append(dict(date=row["date"],split=row["split"],month=row["month"],
                    activation_seed=seed,**job["context"]))
    for name,data in (("continuation_labels.csv",labels),("decision_contexts.csv",contexts)):
        if data:
            path=args.out/name
            tmp=path.with_suffix(".tmp")
            pd.DataFrame(data).to_csv(tmp,index=False);tmp.replace(path)
    print(f"Exported {len(contexts)} contexts, {len(labels)} SOC-conditioned labels",flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--xlsx",type=Path,default=ROOT/"data/manakidis/System_Imbalance_Forecasting_Sensitivity_Analysis_Data_2025.xlsx")
    p.add_argument("--train-per-month",type=int,default=4,help="two-day windows per fit month; use both days")
    p.add_argument("--val-per-month",type=int,default=2)
    p.add_argument("--seeds",type=int,default=1)
    p.add_argument("--branch-slots",type=int,nargs="+",default=SLOTS)
    p.add_argument("--soc-grid",type=float,nargs="+",default=SOCS)
    p.add_argument("--workers",type=int,default=1)
    p.add_argument("--max-jobs",type=int,default=0)
    p.add_argument("--resume",action="store_true")
    p.add_argument("--plan-only",action="store_true")
    p.add_argument("--smoke",action="store_true")
    p.add_argument("--cache-identical-solves",action="store_true")
    p.add_argument("--profile-solves",action="store_true")
    p.add_argument("--teacher-model",type=Path,help="Approved selection.json from a completed development comparison")
    args=p.parse_args()
    args.teacher_spec=None
    teacher_name=TEACHER
    if args.teacher_model:
        selection=read(args.teacher_model)
        if not selection.get("approved") or not selection.get("model"):
            p.error("Teacher must be a development-approved learned policy")
        args.teacher_spec=selection["model"]
        teacher_name=selection["variant"]+"_"+file_hash(args.teacher_model)[:12]
    if args.smoke:
        args.train_per_month=args.val_per_month=1;args.seeds=1
        args.branch_slots=[48];args.soc_grid=[.05,.5,.95]
    args.branch_slots=sorted(set(args.branch_slots)); args.soc_grid=sorted(set(args.soc_grid))
    if (args.workers<1 or args.seeds<1 or min(args.train_per_month,args.val_per_month,args.max_jobs)<0
        or not args.branch_slots or any(t<=H or t>=96 or t%2 for t in args.branch_slots)
        or not np.isclose(args.soc_grid,.5).any() or any(not .05<=s<=.95 for s in args.soc_grid)):
        p.error("Invalid counts, SOC grid or branch slots (even slots 34–94 required)")
    proto_path=ROOT/"configs/journal.yaml";proto=load_protocol(proto_path)
    seeds=list(proto["episode"]["activation_seeds"][:args.seeds])
    if len(seeds)!=args.seeds:p.error("Too many seeds")
    env=make_task_env("T1-Nominal",protocol=proto,c_thr_eur_mwh=20.)
    fs=VintageFeatureSpace(env,96,args.xlsx)
    if env.episode_len!=96 or not np.isclose(env.market.dt_h,.25) or env.options.settlement!="v2":
        raise RuntimeError("T1 native 96-slot settlement required")
    win,excluded=windows(env,fs,args.train_per_month,args.val_per_month)
    rows=[dict(date=str(env.day_date(d)),day=int(d),month=r["month"],split=r["split"])
          for r in win for d in r["days"]]
    if args.smoke:
        # Mature forecast months; one fit and one held-out day.
        rows=[next(r for r in rows if r["month"]==m and r["split"]==s)
              for m,s in ((4,"train"),(8,"validation"))]
    print(pd.DataFrame(rows).groupby(["month","split"]).size().to_string(),flush=True)
    print(f"Maximum jobs={len(rows)*len(seeds)}, labels={len(rows)*len(seeds)*len(args.branch_slots)*len(args.soc_grid)} before cold-start exclusions",flush=True)
    if args.plan_only:return
    settings=dict(teacher=teacher_name, horizon_slots=H,slots=args.branch_slots,socs=args.soc_grid,
        seeds=seeds,rows=rows,excluded=excluded,train_months=list(TRAIN_MONTHS),
        holdout_months=list(HOLDOUT_MONTHS),actual_degradation_eur_mwh=20.,
        internal_throughput_eur_mwh=60.,midnight_value_eur_kwh=TAIL,
        synthetic_risk=dict(epsilon=5.,alpha=.10,beta=.025,confidence=.95),
        workbook_sha256=file_hash(args.xlsx),protocol_sha256=file_hash(proto_path),
        source_sha256={str(x.relative_to(ROOT)):file_hash(x)
                       for x in (Path(__file__).resolve(),ROOT/"experiment5_regime_aware/run_exp6_native.py",
                                 ROOT/"experiment5_regime_aware/synthetic_settlement.py")},
        label="realized suffix cash excluding fixed DAM/capacity revenue + midnight salvage",
        information_model="Exp19 SIDC proxy retained; origin features at b-32; labels at b")
    if args.teacher_spec is not None:
        settings["teacher_model"]=args.teacher_spec
        settings["source_sha256"]["experiment14_hierarchical_value/exp21_value.py"]=file_hash(Path(__file__).with_name("exp21_value.py"))
    manifest=args.out/"manifest.json"
    if args.resume:
        m=read(manifest)
        if m["settings"]!=settings:raise RuntimeError("Resume configuration differs; use new output")
    else:
        args.out.mkdir(parents=True,exist_ok=False)
        m=dict(settings=settings,fit={},complete=False);write(manifest,m)
    executor=None;n=0;started=time.perf_counter()
    if args.workers>1:
        for k in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","NUMEXPR_NUM_THREADS"):os.environ[k]="1"
        executor=ProcessPoolExecutor(max_workers=args.workers,initializer=init_worker,initargs=(args.xlsx,))
    def report(row,seed,secs):
        nonlocal n
        n+=1
        print(f"{row['date']} {row['split']} seed={seed}: {secs/60:.1f}min; {n} jobs this run; elapsed {(time.perf_counter()-started)/60:.1f}min",flush=True)
    try:
        for month in sorted({r["month"] for r in rows}):
            group=[r for r in rows if r["month"]==month]
            jobs=[(r,s) for r in group for s in seeds
                  if not (args.out/"jobs"/r["date"]/f"seed{s}"/"complete.json").exists()]
            if args.max_jobs:jobs=jobs[:max(0,args.max_jobs-n)]
            if not jobs:continue
            bank,meta=month_bank(env,fs,group,rows)
            if str(month) in m["fit"] and m["fit"][str(month)]!=meta:
                raise RuntimeError("Forecast fit metadata changed")
            m["fit"][str(month)]=meta; write(manifest,m)
            print(f"Month {month}: {meta['mode']} ({len(meta['train_dates'])} forecast train days) {meta.get('reason','')}",flush=True)
            if bank is None:continue
            clf,delta,policy,value=bank
            data={}
            for r,s in jobs:
                if r["day"] not in data:
                    prob={}; cache=cache_day(fs,clf,delta,env,r["day"],regime_trace=prob)
                    data[r["day"]]=(cache,prob)
            # At least one exact replay parity check per forecast month before parallel collection.
            verified=any(read(args.out/"jobs"/r["date"]/f"seed{s}"/"complete.json").get("verified",False)
                         for r in group for s in seeds
                         if (args.out/"jobs"/r["date"]/f"seed{s}"/"complete.json").exists())
            if not verified:
                r,s=jobs.pop(0)
                report(r,s,collect(env,fs,r,s,*data[r["day"]],policy,value,args,verify=True))
            if executor:
                futures=[executor.submit(worker,r,s,*data[r["day"]],policy,value,args) for r,s in jobs]
                for f in as_completed(futures):report(*f.result())
            else:
                for r,s in jobs:report(r,s,collect(env,fs,r,s,*data[r["day"]],policy,value,args))
            export(args,rows,seeds)
            if args.max_jobs and n>=args.max_jobs:break
    finally:
        if executor:executor.shutdown(wait=True,cancel_futures=True)
        export(args,rows,seeds)
        m["complete"]=all(m["fit"].get(str(r["month"]),{}).get("mode")=="skipped" or
            (args.out/"jobs"/r["date"]/f"seed{s}"/"complete.json").exists() for r in rows for s in seeds)
        write(manifest,m)


if __name__=="__main__":main()
