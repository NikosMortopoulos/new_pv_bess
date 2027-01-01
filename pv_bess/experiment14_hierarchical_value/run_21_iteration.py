"""Paired closed-loop evaluation and promotion for iterative Combined-60 MPC.

Use development for policy selection; confirmation is optional, one-time and
not a tuning signal. All variants use the exact same vintage forecast bank,
initial SOC, activation seed, native degradation, and settlement evaluator.
"""
from pathlib import Path
import argparse
import datetime as dt
import json
import shutil
import numpy as np
import pandas as pd
from exp21_value import read_data, sha, BASE, TAIL
from run_20_continuation import ROOT, month_bank, make_teacher
from run_15a import native_rollout, file_hash
from run_seasonal_values import read, write
from run_exp8_joint import cache_day
from features_stage2 import VintageFeatureSpace
from pv_bess_gym.benchmark.tasks import load_protocol, make_task_env


def blocks(manifest,split):
    """Use the original disjoint consecutive two-day windows, SOC carried."""
    rows=[r for r in manifest["settings"]["rows"] if r["split"]==split
          and manifest["fit"].get(str(r["month"]),{}).get("mode")=="combined"]
    out=[]
    for month in sorted({r["month"] for r in rows}):
        rr=sorted([r for r in rows if r["month"]==month],key=lambda r:r["date"])
        if len(rr)%2:raise ValueError("Expected complete two-day windows")
        for i in range(0,len(rr),2):
            a,b=rr[i:i+2]
            if dt.date.fromisoformat(b["date"])-dt.date.fromisoformat(a["date"])!=dt.timedelta(days=1):
                raise ValueError("Nonconsecutive evaluation window")
            out.append(dict(month=month,origin=a["date"],days=[a["day"],b["day"]]))
    return out


def evaluate(env,fs,block,seed,bank,spec,folder):
    clf,delta,policy,value=bank
    caches={};probs={}
    for day in block["days"]:
        caches[day]=cache_day(fs,clf,delta,env,day,regime_trace=probs)
    agents=[]
    def factory(day,incoming):
        a=make_teacher(env,fs,caches[day],probs,policy,value,spec,day)
        a.audit_sidc=True
        agents.append(a)
        return a
    if folder.exists():shutil.rmtree(folder) # only incomplete generated run
    folder.mkdir(parents=True)
    r=native_rollout(env,block["days"],seed,.5,factory,folder)
    traces=pd.concat([pd.read_csv(folder/f"native_steps_{i+1}.csv") for i in range(len(agents))])
    audits=[]
    for i,a in enumerate(agents,1):
        audit=a.sidc_speculation_records
        audits.extend(audit);pd.DataFrame(audit).to_csv(folder/f"speculation_{i}.csv",index=False)
        if hasattr(a,"value_records"):write(folder/f"value_{i}.json",a.value_records)
    net=ref=ref_fail=0
    for a in audits:
        prof=a["forecast_settlement_trade_delta_eur"]>1e-6 and a["fixed_delivery_added_imbalance_kwh"]>.001
        net+=int(prof and a["planned_target_imbalance_kwh"]-a["fixed_delivery_no_trade_imbalance_kwh"]>.001)
        ref+=int(prof and a.get("target_delta_kwh",0.)>.001)
        ref_fail+=int(a["reference_status"]!="ok")
    adjusted=r["native_cash_eur"]+TAIL*env.plant.battery.e_max_kwh*(r["native_final_soc"]-.5)
    positive=float(traces["imbalance_eur"].clip(lower=0).sum())
    return dict(**r,days=len(agents),adjusted_eur=float(adjusted),
        adjusted_without_positive_imbalance_eur=float(adjusted-positive),
        positive_imbalance_cash_eur=positive,
        negative_imbalance_cash_eur=float(-traces["imbalance_eur"].clip(upper=0).sum()),
        audit_gates=len(audits),audit_profitable_net_added_gates=net,
        audit_profitable_ref_added_gates=ref,audit_reference_failures=ref_fail,
        value_calls=sum(getattr(a,"value_calls",0) for a in agents),
        value_fallbacks=sum(getattr(a,"value_fallbacks",0) for a in agents))


def summarize(out,rows):
    df=pd.DataFrame(rows)
    df.to_csv(out/"blocks.csv",index=False)
    fields=["days","adjusted_eur","adjusted_without_positive_imbalance_eur",
        "native_cash_eur","native_abs_imbalance_kwh","native_ac_throughput_kwh",
        "native_shortfall_mwh","native_violation_kw_sum","native_solve_failures",
        "native_dispatch_failures","native_d1_fallback","native_rt_priority_conflicts",
        "audit_gates","audit_profitable_net_added_gates","audit_profitable_ref_added_gates",
        "audit_reference_failures","positive_imbalance_cash_eur","negative_imbalance_cash_eur","value_calls","value_fallbacks"]
    s=df.groupby("variant")[fields].sum()
    for col in ["adjusted_eur","adjusted_without_positive_imbalance_eur","native_cash_eur",
                "native_abs_imbalance_kwh","native_ac_throughput_kwh"]:
        s[col+"_per_day"]=s[col]/s.days
    s.to_csv(out/"summary.csv")
    print(s[["days","adjusted_eur_per_day","native_abs_imbalance_kwh_per_day","native_ac_throughput_kwh_per_day",
             "native_solve_failures","audit_profitable_net_added_gates","audit_profitable_ref_added_gates"]].round(3).to_string())
    return s


def admissibility(s,variant):
    """Predeclared conservative aggregate safeguards; not proof of intent."""
    a,b=s.loc[variant],s.loc[BASE]
    reasons=[]
    for col in ["native_shortfall_mwh","native_violation_kw_sum","native_solve_failures",
                "native_dispatch_failures","native_d1_fallback","native_rt_priority_conflicts",
                "native_abs_imbalance_kwh"]:
        if a[col]>b[col]+1e-5:reasons.append(col+" increased")
    if a.native_ac_throughput_kwh>1.05*b.native_ac_throughput_kwh+1e-5:reasons.append("AC throughput >105% of reference")
    if a.audit_gates!=23*a.days or a.audit_reference_failures>0:reasons.append("incomplete SIDC counterfactual audit")
    if a.audit_profitable_net_added_gates or a.audit_profitable_ref_added_gates:reasons.append("profitable additional imbalance audit flag")
    if a.adjusted_eur<=b.adjusted_eur+.01:reasons.append("no adjusted profit improvement")
    if a.adjusted_without_positive_imbalance_eur<=b.adjusted_without_positive_imbalance_eur+.01:
        reasons.append("no improvement excluding positive imbalance settlement")
    if not a.value_calls:reasons.append("learned value never applied")
    return reasons


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data",type=Path,required=True)
    p.add_argument("--models",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--xlsx",type=Path,default=ROOT/"data/manakidis/System_Imbalance_Forecasting_Sensitivity_Analysis_Data_2025.xlsx")
    p.add_argument("--phase",choices=["development","confirmation"],default="development")
    p.add_argument("--selection",type=Path,help="Frozen development selection for one-time confirmation")
    p.add_argument("--smoke",action="store_true")
    p.add_argument("--resume",action="store_true")
    p.add_argument("--max-jobs",type=int,default=0,help="Stop after N new paired block-variant jobs")
    args=p.parse_args()
    _,_,m,digest=read_data(args.data); pack=read(args.models)
    if pack["dataset_sha256"]!=digest:raise ValueError("Models/data mismatch")
    if pack.get("parent_model")!=m["settings"].get("teacher_model"):raise ValueError("Parent model mismatch")
    if args.phase=="confirmation":
        if not args.selection:p.error("--selection required for confirmation")
        selection=read(args.selection)
        if not selection["approved"] or selection["dataset_sha256"]!=digest or selection["models_sha256"]!=sha(args.models):
            raise ValueError("No matching approved development selection")
        if selection["model"]!=pack["models"][selection["variant"]]:raise ValueError("Selection model differs")
        specs={BASE:pack.get("parent_model"),selection["variant"]:selection["model"]}
    else:specs={BASE:pack.get("parent_model"),**pack["models"]}
    split="development" if args.phase=="development" else "validation"
    bb=blocks(m,split)
    if args.smoke:bb=bb[:1]
    if not bb:raise RuntimeError("No eligible evaluation blocks")
    seeds=m["settings"]["seeds"]
    proto_path=ROOT/"configs/journal.yaml"
    if file_hash(proto_path)!=m["settings"]["protocol_sha256"] or file_hash(args.xlsx)!=m["settings"]["workbook_sha256"]:
        raise RuntimeError("Workbook/protocol differs from collection")
    proto=load_protocol(proto_path);env=make_task_env("T1-Nominal",protocol=proto,c_thr_eur_mwh=20.)
    fs=VintageFeatureSpace(env,96,args.xlsx)
    if env.episode_len!=96 or not np.isclose(env.market.dt_h,.25) or env.options.settlement!="v2":raise RuntimeError("Native parity required")
    settings=dict(phase=args.phase,smoke=args.smoke,blocks=bb,seeds=seeds,variants=list(specs),
        dataset_sha256=digest,models_sha256=sha(args.models),
        selection_sha256=sha(args.selection) if args.selection else None,
        source_sha256={f:file_hash(Path(__file__).with_name(f)) for f in
                       ("run_21_iteration.py","exp21_value.py","run_20_continuation.py")})
    path=args.out/"manifest.json"
    if args.resume:
        if read(path)["settings"]!=settings:raise RuntimeError("Resume configuration differs")
    else:
        args.out.mkdir(parents=True,exist_ok=False);write(path,dict(settings=settings,complete=False))
    rows=[];n=0;total=len(bb)*len(seeds)*len(specs)
    # Use all original month rows, not just evaluation subset, for identical cutoff.
    all_rows=m["settings"]["rows"]
    for block in bb:
        for day in block["days"]:
            original=next(r for r in all_rows if r["day"]==day)
            if str(env.day_date(day))!=original["date"]:raise RuntimeError("Calendar mismatch")
    banks={}
    for block in bb:
        month=block["month"]
        if month not in banks:
            bank,meta=month_bank(env,fs,[r for r in all_rows if r["month"]==month],all_rows)
            original=m["fit"][str(month)]
            if bank is None or any(meta[k]!=original[k] for k in ("train_dates","calibration_dates","cutoff","mode")):
                raise RuntimeError("Forecast vintage mismatch")
            np.testing.assert_allclose(meta["regime_spreads_eur_mwh"],original["regime_spreads_eur_mwh"],atol=1e-6,rtol=1e-7)
            np.testing.assert_allclose(meta["value_eur_kwh"],original["value_eur_kwh"],atol=1e-10)
            banks[month]=bank
        for seed in seeds:
            for variant,spec in specs.items():
                folder=args.out/"runs"/block["origin"]/f"seed{seed}"/variant
                result=folder/"complete.json"
                if result.exists():r=read(result)
                else:
                    if args.max_jobs and n>=args.max_jobs:
                        # Keep partial summaries; no promotion until complete.
                        summarize(args.out,rows);return
                    r=evaluate(env,fs,block,seed,banks[month],spec,folder)
                    r.update(origin=block["origin"],month=month,seed=seed,variant=variant)
                    write(result,r);n+=1
                rows.append(r);print(f"{len(rows)}/{total} {block['origin']} {variant}: adjusted={r['adjusted_eur']:.2f} imbalance={r['native_abs_imbalance_kwh']:.1f}",flush=True)
    s=summarize(args.out,rows)
    if len(rows)!=total or not (s.days==s.loc[BASE,"days"]).all():raise RuntimeError("Incomplete pairing")
    if not args.smoke:
        checks={v:admissibility(s,v) for v in specs if v!=BASE}
        eligible=[v for v in checks if not checks[v]]
        winner=max(eligible,key=lambda v:s.loc[v,"adjusted_eur"]) if eligible else BASE
        report=dict(approved=winner!=BASE,variant=winner,model=specs[winner] if winner!=BASE else None,
                    dataset_sha256=digest,models_sha256=sha(args.models),phase=args.phase,
                    reason="Paired development promotion safeguards" if args.phase=="development" else "Frozen policy confirmation",
                    rejected=checks,delta_adjusted_eur=float(s.loc[winner,"adjusted_eur"]-s.loc[BASE,"adjusted_eur"]))
        write(args.out/("selection.json" if args.phase=="development" else "confirmation.json"),report)
        print(json.dumps(report,indent=2))
    write(path,dict(settings=settings,complete=True))


if __name__=="__main__":main()
