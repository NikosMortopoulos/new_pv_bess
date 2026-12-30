"""Resumable seasonal collection: 8 fitting months, 4 untouched seasonal months.

This is a new offline seasonal-generalization protocol, not the original
chronological journal test. Every teacher forecast is still point-in-time.
"""
from __future__ import annotations
import argparse
import datetime as dt
import json
from pathlib import Path
import shutil
import subprocess
import os
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
import numpy as np
import pandas as pd

from run_15a import (ROOT, context_row, native_rollout, d1_context, d1_example,
                     intraday_branch, intraday_context, fit_and_evaluate, fit_extra, file_hash)
from fast_intraday_replay import replay_branches, assert_parity, SnapshotUnavailable
from exact_solve_cache import configure as configure_solve, statistics as solve_statistics
from pv_bess_gym.benchmark.tasks import load_protocol, make_task_env
from features_stage2 import VintageFeatureSpace
from run_stage3_skill import eligible_days
from run_mpc_horizons import fit_lookahead_regime
from run_exp8_joint import cache_day, FORECAST_STEPS
from run_exp6_native import PilotAgent
from imbalance_downside import fit_training_spreads, downside_statistics, directional_penalties

TRAIN_MONTHS=(1,2,3,4,6,7,9,10)
HOLDOUT_MONTHS=(5,8,11,12)
VARIANTS=(("reserve10",.10,None),("reserve20",.20,None),("reserve30",.30,None),
          ("reserve40",.40,None),("terminal030",None,.03),("terminal070",None,.07),
          ("terminal150",None,.15),("terminal220",None,.22),("combined",.25,.15))

def read(p): return json.loads(p.read_text(encoding="utf-8"))

def checkpoint(p,kind):
    """Treat unreadable per-job markers as incomplete; never touch the manifest."""
    if not p.is_file():return None
    try:
        data=read(p)
        if kind=="inventory":
            valid=isinstance(data,list) and bool(data) and all(isinstance(row,dict) and
                {"initial_soc","relative_value_eur","native_cash_eur"}<=row.keys() for row in data)
        elif kind=="all":
            valid=isinstance(data,dict) and set(data)=={"d1","intraday","intraday_context"} and all(
                isinstance(v,list) for v in data.values())
        elif kind=="branch":
            valid=isinstance(data,dict) and isinstance(data.get("branch"),dict) and isinstance(data.get("context"),dict) and "suffix_value_eur" in data["branch"]
        elif kind=="rollout":
            valid=isinstance(data,dict) and {"native_cash_eur","native_final_soc"}<=data.keys()
        else:raise ValueError(f"Unknown checkpoint type: {kind}")
        if not valid:raise ValueError(f"Invalid {kind} checkpoint schema")
        return data
    except (ValueError,UnicodeDecodeError) as exc:
        # Keep a uniquely named invalid marker for diagnosis wherever possible.
        bad=p.with_name(p.name+f".corrupt-{time.time_ns()}")
        p.replace(bad)
        print(f"Corrupt checkpoint; replaying only unfinished work: {p} ({exc})",flush=True)
        return None

def write(p,x):
    p.parent.mkdir(parents=True,exist_ok=True)
    t=p.with_suffix(p.suffix+".tmp")
    with t.open("w",encoding="utf-8") as f:
        json.dump(x,f,indent=2,default=lambda y:y.item() if isinstance(y,np.generic) else str(y))
        f.flush();os.fsync(f.fileno())
    t.replace(p)

def windows(env,fs,train_count=0,val_count=0,smoke=False):
    """Disjoint two-day windows, never cross month boundaries or raw gaps."""
    pool={}
    excluded=[]
    for d in range(env.num_days):
        date=dt.date.fromisoformat(str(env.day_date(d)))
        if date.year!=2025: continue
        s=int(env.day_start_index(d))
        x,_=fs.block_features(s,0,fs.L)
        if not np.isfinite(x[:,fs.feat_names.index("dam_t")]).all():
            excluded.append(dict(date=date.isoformat(),reason="DAM not visible at gate zero"))
            continue
        pool[date]=d
    all_rows=[]
    for month in range(1,13):
        dates=sorted(date for date in pool if date.month==month)
        group=[]; used=set()
        for d in dates:
            nxt=d+dt.timedelta(days=1)
            if d in used or nxt in used or nxt.month!=month or nxt not in pool:continue
            i,j=pool[d],pool[nxt]
            if env.day_start_index(j)-env.day_start_index(i)!=env.episode_len:continue
            group.append(dict(origin=d.isoformat(),month=month,days=[i,j]))
            used.update((d,nxt))
        if not group:raise RuntimeError(f"No consecutive complete windows: month {month}")
        if month in TRAIN_MONTHS:
            if len(group)<2:raise RuntimeError(f"No independent development window in {month}")
            # Last disjoint window in each training month is for early stopping.
            dev=group[-1];dev["split"]="development";group=group[:-1]
            n=len(group) if train_count==0 else min(train_count,len(group))
            for i in np.linspace(0,len(group)-1,n,dtype=int):
                all_rows.append(dict(group[i],split="train"))
            all_rows.append(dev)
        else:
            n=len(group) if val_count==0 else min(val_count,len(group))
            for i in np.linspace(0,len(group)-1,n,dtype=int):
                all_rows.append(dict(group[i],split="validation"))
    if smoke:
        # Pipeline check, including the cold-start month and a mature teacher.
        choices=[(1,"train"),(3,"train"),(1,"development"),(5,"validation")]
        all_rows=[next(r for r in all_rows if (r["month"],r["split"])==x) for x in choices]
    return all_rows,excluded

def seasonal_bank(env,fs,manifest,month):
    """Forecaster sees only earlier eligible dates in training months; no heldout labels."""
    origins=[r for r in manifest["origins"] if r["month"]==month]
    if not origins: raise ValueError(f"No origins in {month}")
    days=sorted({d for r in origins for d in r["days"]})
    dev={d for r in manifest["origins"] if r["split"]=="development" for d in r["days"]}
    pool=[d for d in range(env.num_days)
          if dt.date.fromisoformat(str(env.day_date(d))).year==2025
          and dt.date.fromisoformat(str(env.day_date(d))).month in TRAIN_MONTHS
          and dt.date.fromisoformat(str(env.day_date(d))).month != month and d not in dev]
    # Exclude entire delivery-month block; earlier train dates from previous months are eligible.
    cutoff=fs.decision_time(env.day_start_index(days[0]),0)
    available=eligible_days(fs,pool,env.day_start_index,cutoff,120)
    cal=available[-14:]
    train=eligible_days(fs,available[:-14],env.day_start_index,
                        fs.decision_time(env.day_start_index(cal[0]),0),14*1440) if cal else []
    common=manifest["seed_terminal_eur_kwh"]; traces={};risk=None
    meta=dict(train_dates=[str(env.day_date(d)) for d in train],
              calibration_dates=[str(env.day_date(d)) for d in cal],first_gate_cutoff=str(cutoff),
              fit_mode="cold_start_fixed_risk",reason="insufficient embargoed history")
    clf=None
    if len(train)>=7 and len(cal)>=7:
        try:
            clf,delta=fit_lookahead_regime(fs,train,cal,env.day_start_index)
        except ValueError as exc:
            # E.g. missing category support. Record explicitly; no future data.
            meta["reason"]=str(exc)
    if clf is None:
        value=common;caches={}
        for d in days:
            s=env.day_start_index(d);caches[d]={}
            for t in range(0,fs.L,2):
                X,_=fs.block_features(s,t,fs.L)
                dam=X[:,fs.feat_names.index("dam_t")]
                if not np.isfinite(dam).all():raise RuntimeError("Cold-start DAM not published")
                caches[d][(s,t)]=(dam,np.zeros(min(len(dam),FORECAST_STEPS)))
    else:
        meta.update(fit_mode="causal_regime",reason="",regime_spreads_eur_mwh=delta.tolist())
        caches={d:cache_day(fs,clf,delta,env,d,regime_trace=traces) for d in days}
        samples=fit_training_spreads(fs,train,env.day_start_index)
        risk={}
        for cache in caches.values():
            for key,(dam,_) in cache.items():
                probs=traces[key];stats=downside_statistics(dam[:len(probs)],probs,samples)
                risk[key]=(stats,directional_penalties(stats,25.,25.,1.))
        ix=np.concatenate([np.arange(env.day_start_index(d),env.day_start_index(d)+fs.L) for d in train])
        bat,grid=env.plant.battery,env.plant.grid
        value=float(np.nanmedian(fs.dam[ix])*bat.eta_nom*(1-grid.loss_frac)/1000)
    meta["terminal_value_eur_kwh"]=value
    saved=manifest.get("fit",{}).get(str(month))
    if saved is not None:
        for k in ("fit_mode","train_dates","calibration_dates","first_gate_cutoff"):
            if saved[k]!=meta[k]:raise RuntimeError(f"Causal fit changed for month {month}: {k}")
        if not np.isclose(saved["terminal_value_eur_kwh"],value,atol=1e-10):raise RuntimeError("Terminal baseline mismatch")
        if "regime_spreads_eur_mwh" in saved:
            np.testing.assert_allclose(saved["regime_spreads_eur_mwh"],meta["regime_spreads_eur_mwh"],atol=1e-5)
    return origins,value,caches,risk,meta

def cached_rollout(env,days,seed,soc,agent_for,folder):
    marker=folder/"result.json"
    saved=checkpoint(marker,"rollout")
    if saved is not None:return saved
    # Preserve the interrupted generated trace outside the active job folder.
    # The fresh replay writes a new marker and never uses a partial CSV.
    if folder.exists():folder.rename(folder.with_name(folder.name+f".incomplete-{time.time_ns()}"))
    folder.mkdir(parents=True)
    result=native_rollout(env,days,seed,soc,agent_for,folder)
    write(marker,result);return result

def fast_day(env,fs,agent_for,day,seed,baseline,daydir,slots,socs,tail,verify):
    def path(t,soc):return daydir/"branches"/f"t{t}_soc{soc:g}.json"
    pending=[(t,soc) for t in slots for soc in socs if checkpoint(path(t,soc),"branch") is None]
    checked=0;deferred=[]
    try:
        for t,soc,branch,ctx in replay_branches(env,fs,agent_for,day,seed,pending,baseline,tail,intraday_context):
            job=dict(branch=branch,context=ctx)
            if verify:deferred.append((t,soc,job))
            else:write(path(t,soc),job)
    except SnapshotUnavailable as exc:
        print(f"Snapshot unavailable; falling back to original replay: {exc}",flush=True)
        return False,0
    # The reference replay resets env, so verify only AFTER the shared prefix
    # generator completes. Never publish unverified jobs during this audit.
    for t,soc,job in deferred:
        b,z=intraday_branch(env,fs,agent_for,day,seed,t,soc,baseline,tail)
        assert_parity(job,dict(branch=b,context=z))
        # Keep the original result for the audited labels.
        write(path(t,soc),dict(branch=b,context=z));checked+=1
    return True,checked


def collect(env,fs,r,seed,agent_for,args,m):
    dest=args.out/"jobs"/r["origin"]/f"seed{seed}"
    dest.mkdir(parents=True,exist_ok=True)
    marker=dest/"inventory.json"
    socs=m["soc_grid"];horizon=m["horizon_days"]
    common=m["seed_terminal_eur_kwh"];cap=env.plant.battery.e_max_kwh
    if checkpoint(marker,"inventory") is None:
        rows=[]
        for soc in socs:
            result=cached_rollout(env,r["days"],seed,soc,agent_for,dest/f"inventory_soc{soc:g}")
            total=result["native_cash_eur"]+common*cap*result["native_final_soc"]
            rows.append(dict(origin=r["origin"],split=r["split"],teacher=m["teacher"],horizon_days=horizon,
                activation_seed=seed,initial_soc=soc,initial_energy_kwh=soc*cap,total_value_eur=total,**result))
        ref=next(x["total_value_eur"] for x in rows if np.isclose(x["initial_soc"],.5))
        for row in rows:row["relative_value_eur"]=row["total_value_eur"]-ref
        write(marker,rows)
    if args.stage=="inventory":return True,0
    done=dest/"all_values.json"
    if checkpoint(done,"all") is not None:return True,0
    extra={"d1":[],"intraday":[],"intraday_context":[]}
    variants=VARIANTS if not args.smoke else VARIANTS[:1]
    day_slots=m["intraday_slots"];intraday_socs=m["intraday_soc_grid"]
    supported=True;checked=0
    for i,day in enumerate(r["days"]):
        date=str(env.day_date(day));daydir=dest/f"day{i+1}"
        daydir.mkdir(exist_ok=True)
        # Second delivery day's counterfactual branches start at a separately
        # replayed .5 SOC reference. V1 alone carries actual SOC across both days.
        if i==0: baseline_dir=dest/"inventory_soc0.5"
        else:
            baseline_dir=daydir/"reference"
            cached_rollout(env,[day],seed,.5,agent_for,baseline_dir)
        ctx=d1_context(env,agent_for,day,seed)
        refs=[(soc,dest/f"inventory_soc{soc:g}") for soc in socs] if i==0 else [(.5,baseline_dir)]
        for soc,folder in refs:
            row=d1_example(folder,date,r["split"],seed,soc,"reference",ctx)
            if row is not None:extra["d1"].append(row)
        for tag,frac,terminal in variants:
            def variant_agent(d,incoming,frac=frac,terminal=terminal):
                a=agent_for(d,incoming)
                if frac is not None:
                    a.config.reserve_max_fraction=frac
                    a.reserve_power_cap_kw=frac*a.battery_cfg.p_pcs_kw
                if terminal is not None:a.config.terminal_energy_value_eur_per_kwh=terminal
                return a
            folder=daydir/tag
            cached_rollout(env,[day],seed,.5,variant_agent,folder)
            row=d1_example(folder,date,r["split"],seed,.5,tag,ctx)
            if row is not None:extra["d1"].append(row)
        baseline=pd.read_csv(baseline_dir/"native_steps_1.csv")
        if args.reuse_prefix and supported:
            supported,n_checked=fast_day(env,fs,agent_for,day,seed,baseline,daydir,
                day_slots,intraday_socs,common,args.verify_prefix)
            checked+=n_checked
        for t in day_slots:
            group=[];features=None
            for soc in intraday_socs:
                path=daydir/"branches"/f"t{t}_soc{soc:g}.json"
                job=checkpoint(path,"branch")
                if job is None:
                    branch,z=intraday_branch(env,fs,agent_for,day,seed,t,soc,baseline,common)
                    job=dict(branch=branch,context=z);write(path,job)
                branch,z=job["branch"],job["context"]
                if features is None:features=z
                elif not np.allclose(list(features.values()),list(z.values()),equal_nan=True,atol=1e-5):
                    raise RuntimeError("Counterfactual branch contexts differ")
                group.append(dict(origin=date,split=r["split"],activation_seed=seed,branch_slot=t,**branch))
            ref=next(x["suffix_value_eur"] for x in group if np.isclose(x["initial_soc"],.5))
            for row in group:row["relative_value_eur"]=row["suffix_value_eur"]-ref
            extra["intraday"].extend(group)
            extra["intraday_context"].append(dict(origin=date,split=r["split"],activation_seed=seed,branch_slot=t,**features))
        print(f"  {date} seed={seed}: D1 candidates + {len(day_slots)} V3 gates complete",flush=True)
    write(done,extra)
    return supported,checked

def assemble(args,fs,env,m,finish):
    rows=[];ctxs=[];extra={"d1":[],"intraday":[],"intraday_context":[]}
    complete=True
    for r in m["origins"]:
        has_inventory=False
        for seed in m["seeds"]:
            job=args.out/"jobs"/r["origin"]/f"seed{seed}"
            inv=checkpoint(job/"inventory.json","inventory")
            if inv is None:complete=False;continue
            rows.extend(inv);has_inventory=True
            all_values=checkpoint(job/"all_values.json","all")
            if all_values is None:complete=False;continue
            for k,v in all_values.items():extra[k].extend(v)
        if has_inventory:
            for kind in ("midnight_t70","early48h"):ctxs.append(context_row(fs,env,r["days"][0],kind))
    for f,data in [("labels",rows),("contexts",ctxs),*((k+"_labels",v) for k,v in extra.items())]:
        if data:pd.DataFrame(data).to_csv(args.out/(f+".csv"),index=False)
    m["complete"]=False;m["points"]=len(rows);m["extra_counts"]={k:len(v) for k,v in extra.items()}
    write(args.out/"manifest.json",m)
    if not complete or not finish:return
    # Fit original ridge baselines on training windows only, report heldout months
    # separately from internal development. Preserve ALL labels for Exp17 MLP.
    filtered=lambda data:[r for r in data if r.get("split")!="development"]
    args.ridge_alpha=20.;args.teacher=m["teacher"];args.intraday_soc_grid=m["intraday_soc_grid"]
    args.seed_terminal_eur_kwh=m["seed_terminal_eur_kwh"]
    capacity=env.plant.battery.e_max_kwh
    fit_and_evaluate(pd.DataFrame(filtered(rows)),pd.DataFrame(ctxs),m["soc_grid"],capacity,
                     args.ridge_alpha,args.seed_terminal_eur_kwh,args.out)
    fit_extra({k:filtered(v) for k,v in extra.items()},args,capacity)
    settings={k:m[k] for k in ("teacher","degradation_eur_mwh","cycling_penalty_eur_mwh",
              "in_day_total_throughput_penalty_eur_mwh","feasibility_recovery","seed_terminal_eur_kwh")}
    for name in ("models.json","intraday_model.json","intraday_time_mean.json","d1_model.json"):
        path=args.out/name
        model=read(path)
        if name=="models.json":
            for entry in model.values():entry["teacher_settings"]=settings
        else:model["teacher_settings"]=settings
        if name=="intraday_model.json":model["branch_slots"]=m["intraday_slots"]
        write(path,model)
    m["complete"]=True;write(args.out/"manifest.json",m)

def make_agent_factory(env,fs,caches,risk,value,m):
    def agent_for(day,incoming):
        a=PilotAgent(env,fs,caches[day],[],"original",True,True,value,.5,25.,
            backed_trade=True,rt_tracking="all",imbalance_reward=False,downside_cache=risk,
            midnight_value=m["seed_terminal_eur_kwh"],feasibility_recovery=True,cycling_penalty_eur_mwh=40.)
        a.config.reserve_buffer_mode="proportional";a.config.feasibility_recovery=True
        a.config.terminal_energy_value_eur_per_kwh=m["seed_terminal_eur_kwh"]
        a.config.throughput_penalty_eur_mwh+=20.
        return a
    return agent_for


_worker_env=None
_worker_fs=None

def init_worker(xlsx):
    global _worker_env,_worker_fs
    proto=load_protocol(ROOT/"configs/journal.yaml")
    _worker_env=make_task_env("T1-Nominal",protocol=proto,c_thr_eur_mwh=20.)
    _worker_fs=VintageFeatureSpace(_worker_env,96,xlsx)

def run_job(env,fs,r,seed,args,m,caches,risk,value):
    start=time.perf_counter()
    # Do not let memoization hide discrepancies in the monthly native
    # prefix-vs-full replay audit.
    configure_solve(args.cache_identical_solves and not args.verify_prefix,args.profile_solves)
    agent_for=make_agent_factory(env,fs,caches,risk,value,m)
    supported,checked=collect(env,fs,r,seed,agent_for,args,m)
    seconds=time.perf_counter()-start
    stats=solve_statistics() if args.cache_identical_solves or args.profile_solves else {}
    if stats:
        path=args.out/"jobs"/r["origin"]/f"seed{seed}"/f"runtime_{args.stage}.json"
        write(path,dict(seconds=seconds,cache_enabled=args.cache_identical_solves and not args.verify_prefix,
                        profile_enabled=args.profile_solves,**stats))
    return r,seed,seconds,supported,checked,stats

def worker_job(r,seed,args,m,caches,risk,value):
    return run_job(_worker_env,_worker_fs,r,seed,args,m,caches,risk,value)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--xlsx",type=Path,default=ROOT/"data/manakidis/System_Imbalance_Forecasting_Sensitivity_Analysis_Data_2025.xlsx")
    p.add_argument("--seeds",type=int,default=3)
    p.add_argument("--train-per-month",type=int,default=0,help="0=all disjoint windows")
    p.add_argument("--val-per-month",type=int,default=0)
    p.add_argument("--branch-slots",nargs="+",type=int,default=list(range(4,96,8)))
    p.add_argument("--stage",choices=["inventory","all"],default="all")
    p.add_argument("--max-jobs",type=int,default=0,help="Stop after N newly completed origin-seed jobs, then --resume")
    p.add_argument("--smoke",action="store_true")
    p.add_argument("--resume",action="store_true")
    p.add_argument("--reuse-prefix",action="store_true",help="Copy native state at gates; audit against full replay before enabling each month")
    p.add_argument("--workers",type=int,default=1,help="Independent origin-seed worker processes; start with 2 on Windows")
    p.add_argument("--cache-identical-solves",action="store_true",help="Strictly audited memoization of EXACT repeated native MPC calls (first repeat is solved)")
    p.add_argument("--profile-solves",action="store_true",help="Record native solve timing, CVXPY compilation and reported backend time")
    p.add_argument("--plan-only",action="store_true",help="Print eligible date and job counts without simulating")
    args=p.parse_args()
    if args.smoke:
        args.seeds=1;args.branch_slots=[48];args.train_per_month=args.val_per_month=1
    if args.workers<1:p.error("Positive worker count required")
    if args.seeds<1 or min(args.train_per_month,args.val_per_month,args.max_jobs)<0 or not args.branch_slots or len(set(args.branch_slots))!=len(args.branch_slots) or not all(0<t<96 and t%2==0 for t in args.branch_slots):
        p.error("Invalid seeds, counts or branch slots")
    proto_path=ROOT/"configs/journal.yaml";proto=load_protocol(proto_path)
    seeds=proto["episode"]["activation_seeds"][:args.seeds]
    if len(seeds)!=args.seeds:p.error("Too many seeds")
    env=make_task_env("T1-Nominal",protocol=proto,c_thr_eur_mwh=20.)
    fs=VintageFeatureSpace(env,96,args.xlsx)
    origins,excluded=windows(env,fs,args.train_per_month,args.val_per_month,args.smoke)
    print(pd.DataFrame(origins).groupby(["month","split"]).size().to_string(),flush=True)
    if args.plan_only:
        n=len(origins)*len(seeds); variants=1 if args.smoke else len(VARIANTS)
        print(f"Origin-seed jobs={n}; V1 rollouts={n*(3 if args.smoke else 7)}; extra D1 episodes={n*(2*variants+1)}; V3 replay episodes={n*2*len(args.branch_slots)*(3 if args.smoke else 5)}")
        return
    try:commit=subprocess.check_output(["git","rev-parse","HEAD"],cwd=ROOT,text=True).strip()
    except (OSError,subprocess.CalledProcessError):commit=None
    m=dict(complete=False,commit=commit,seasonal_protocol=True,teacher="causal-joint-downside-risk",
        train_months=list(TRAIN_MONTHS),holdout_months=list(HOLDOUT_MONTHS),origins=origins,excluded=excluded,
        seeds=seeds,soc_grid=[.05,.5,.95] if args.smoke else [.05,.2,.35,.5,.65,.8,.95],
        intraday_soc_grid=[.05,.5,.95] if args.smoke else [.05,.275,.5,.725,.95],
        intraday_slots=sorted(args.branch_slots),horizon_days=2,all_values=True,dense_origins=True,
        seed_terminal_eur_kwh=.10626,degradation_eur_mwh=20.,cycling_penalty_eur_mwh=40.,
        in_day_total_throughput_penalty_eur_mwh=60.,feasibility_recovery=True,smoke=args.smoke,
        protocol_sha256=file_hash(proto_path),workbook_sha256=file_hash(args.xlsx),
        fit={},teacher_policy="fixed seed teacher, cold start fixed downside risk; no learned continuation deployed",
        label="native realized cash over consecutive days plus common terminal salvage, relative to initial .5 SOC")
    manifest_path=args.out/"manifest.json"
    if args.resume:
        old=read(manifest_path)
        for k,v in m.items():
            if k not in ("fit","complete","commit") and old.get(k)!=v:
                raise RuntimeError(f"Resume configuration mismatch: {k}")
        m=old
        if m["complete"]:print("Already complete");return
    else:
        args.out.mkdir(parents=True,exist_ok=False);write(manifest_path,m)
    n=0;start=time.perf_counter();executor=None
    # New child processes inherit these BLAS/OpenMP limits. The controller's
    # solver options and formulation are unchanged. HiGHS may still use threads.
    if args.workers>1:
        for key in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","NUMEXPR_NUM_THREADS"):
            os.environ[key]="1"
        executor=ProcessPoolExecutor(max_workers=args.workers,initializer=init_worker,initargs=(args.xlsx,))
    def job_complete(r,seed):
        folder=args.out/"jobs"/r["origin"]/f"seed{seed}"
        if checkpoint(folder/"inventory.json","inventory") is None:return False
        return args.stage=="inventory" or checkpoint(folder/"all_values.json","all") is not None
    # Validate aggregate markers before starting workers, including on resume.
    completed={(r["origin"],seed) for r in origins for seed in seeds if job_complete(r,seed)}
    total=len(origins)*len(seeds)-len(completed)
    def report(result):
        nonlocal n
        r,seed,seconds,supported,checked,stats=result;n+=1
        elapsed=time.perf_counter()-start
        eta=elapsed/n*max(0,total-n)/3600
        print(f"{r['split']} {r['origin']} seed={seed} {args.stage} complete "
              f"({seconds/60:.1f} min/job; {n}/{total} this run; rough ETA {eta:.1f} h)",flush=True)
        if checked:print(f"Verified {checked} fast branches against original replay",flush=True)
        if stats:
            print(f"  MPC calls={stats['mpc_calls']} native={stats['original_mpc_calls']} "
                  f"verified repeats={stats['verified_repeat_calls']} cache hits={stats['cache_hits']}; "
                  f"CVXPY wall={stats['cvxpy_wall_s']:.1f}s compilation={stats['compilation_s']:.1f}s "
                  f"({stats['compilation_measured']} measured) solver={stats['solver_reported_s']:.1f}s "
                  f"({stats['solver_time_measured']} measured)",flush=True)
        return supported,checked
    def job_inputs(r):
        cc={d:caches[d] for d in r["days"]}
        keys={k for c in cc.values() for k in c}
        rr=None if risk is None else {k:risk[k] for k in keys}
        return cc,rr
    try:
        for month in sorted({r["month"] for r in origins}):
            selected=[r for r in origins if r["month"]==month]
            pending=[(r,seed) for r in selected for seed in seeds if not
                     (r["origin"],seed) in completed]
            if args.max_jobs:pending=pending[:max(0,args.max_jobs-n)]
            if not pending:continue
            _,value,caches,risk,meta=seasonal_bank(env,fs,m,month)
            m["fit"][str(month)]=meta;write(manifest_path,m)
            print(f"Month {month}: {meta['fit_mode']} ({len(meta['train_dates'])} forecast train days)",flush=True)
            fast=args.reuse_prefix and args.stage=="all"
            # Verify the original and copied state on the first newly collected
            # job in this monthly forecast bank BEFORE launching other jobs.
            if fast:
                while pending:
                    r,seed=pending.pop(0);local=argparse.Namespace(**vars(args))
                    local.verify_prefix=True
                    cc,rr=job_inputs(r)
                    supported,checked=report(run_job(env,fs,r,seed,local,m,cc,rr,value))
                    if not supported:fast=False;break
                    if checked:break
            local=argparse.Namespace(**vars(args));local.reuse_prefix=fast;local.verify_prefix=False
            if executor is None:
                for r,seed in pending:
                    cc,rr=job_inputs(r)
                    report(run_job(env,fs,r,seed,local,m,cc,rr,value))
            else:
                futures=[]
                for r,seed in pending:
                    cc,rr=job_inputs(r)
                    futures.append(executor.submit(worker_job,r,seed,local,m,cc,rr,value))
                for future in as_completed(futures):report(future.result())
            if args.max_jobs and n>=args.max_jobs:return
    finally:
        if executor is not None:executor.shutdown(wait=True,cancel_futures=True)
        assemble(args,fs,env,m,args.stage=="all" and not args.max_jobs)
if __name__=="__main__":main()
