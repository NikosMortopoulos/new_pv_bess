"""Experiment 19: strictly adverse directional synthetic settlement.

Run from pv_bess. This is a paired retrospective development comparison.
No value-model retraining, no change to realized native settlement.
"""
from __future__ import annotations
import argparse
import datetime as dt
import json
from pathlib import Path
import numpy as np
import pandas as pd

from run_15a import ROOT, native_rollout, file_hash
from run_16 import CalibratedAgent, next_early_context
from decision_calibration import load_models
from pv_bess_gym import build_registered_algorithm
from pv_bess_gym.benchmark.tasks import load_protocol, make_task_env, split_days
from features_stage2 import VintageFeatureSpace
from run_baseline_seasonal_audit import STARTS, select_blocks, fit_for_block
from run_exp8_joint import cache_day
from run_exp6_native import PilotAgent
from imbalance_downside import fit_training_spreads, downside_statistics, directional_penalties
from synthetic_settlement import SyntheticPolicy

NAMES=("19A_expected","19B_strict","19C_mean","19D_cvar","19E_combined",
       "downside_no_reward","da-opt-mpc","da-opt-id-mpc")
BASELINES=NAMES[-2:]
LIGHT_PROFILES={
    "mean10": (0.10,0.),
    "mean25": (0.25,0.),
    "mean50": (0.50,0.),
    "tail025": (0.,0.025),
    "combined": (0.10,0.025),
}


def atomic_json(path, data):
    tmp=path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2, allow_nan=False, default=str), encoding="utf-8")
    tmp.replace(path)


def sweep_variants(totals, degradation=20.):
    """Return distinct stable labels mapped to extra internal regularization."""
    totals=sorted(set(float(x) for x in totals))
    if not totals or not np.isfinite(totals).all() or min(totals)<degradation:
        raise ValueError('Internal throughput totals must be finite and at least realized degradation')
    names=[f'19B_strict_thr{v:.12g}' for v in totals]
    if len(set(names))!=len(names): raise ValueError('Throughput labels collide')
    return dict(zip(names,(v-degradation for v in totals)))


def add_light_profiles(strict_sweep, risk_totals, profiles, degradation=20.):
    """Expand selected strict totals, not the entire Cartesian product."""
    chosen=sweep_variants(risk_totals,degradation)
    if not set(chosen).issubset(strict_sweep):
        raise ValueError("Risk throughput totals must also have matched strict variants")
    selected=list(dict.fromkeys(profiles)) or list(LIGHT_PROFILES)
    if any(n not in LIGHT_PROFILES for n in selected):
        raise ValueError("Unknown lightweight risk profile")
    expanded=dict(strict_sweep)
    settings={n:{"profile":"strict","alpha":0.,"beta":0.} for n in strict_sweep}
    for strict,extra in chosen.items():
        for profile in selected:
            name=strict.replace("strict",profile,1)
            alpha,beta=LIGHT_PROFILES[profile]
            expanded[name]=extra
            settings[name]={"profile":profile,"alpha":alpha,"beta":beta}
    return expanded,settings


def summarize(out):
    rows=[json.loads(p.read_text(encoding="utf-8")) for p in sorted((out/"completed").glob("*.json"))]
    if not rows:
        return
    frame=pd.DataFrame(rows)
    frame.to_csv(out/"rollouts.csv",index=False)
    cols=["adjusted_eur","native_cash_eur","native_abs_imbalance_kwh",
          "native_ac_throughput_kwh","native_curtailed_kwh","native_shortfall_mwh",
          "native_violation_kw_sum","native_solve_failures","native_dispatch_failures",
          "native_planned_sidc_abs_imbalance_kwh","actual_negative_imbalance_cash_eur",
          "actual_id_spread_eur","audit_added_imbalance_kwh",
          "audit_profitable_added_imbalance_kwh","audit_reference_failures",
          "native_degradation_eur","audit_profitable_net_added_gates","audit_profitable_ref_added_gates"]
    norm=frame[["variant","season"]].copy()
    for c in cols:
        if c in frame: norm[c+"_day"]=pd.to_numeric(frame[c],errors="coerce")/frame.days
    if "internal_rt_throughput_eur_mwh" in frame:
        for c in ("internal_rt_throughput_eur_mwh","internal_extra_throughput_eur_mwh","internal_d1_throughput_eur_mwh","risk_alpha","risk_beta"):
            if c in frame: norm[c]=pd.to_numeric(frame[c],errors="coerce")
        norm["ac_equivalent_full_cycles_day"]=frame.native_ac_throughput_kwh/(2*frame.capacity_kwh*frame.days)
        paired=[]
        measures=["adjusted_eur","native_cash_eur","native_ac_throughput_kwh","native_abs_imbalance_kwh"]
        for (season,seed),block in frame.groupby(["season","seed"]):
            joints=block[block.internal_rt_throughput_eur_mwh.notna()]
            for _,candidate in joints.iterrows():
                for _,reference in block.iterrows():
                    if reference.variant==candidate.variant: continue
                    strict_reference=reference.variant.startswith("19B_strict_thr")
                    same_penalty=(reference.internal_rt_throughput_eur_mwh==candidate.internal_rt_throughput_eur_mwh)
                    if reference.variant not in BASELINES and not (strict_reference and (same_penalty or reference.internal_extra_throughput_eur_mwh==0)): continue
                    if candidate.days!=reference.days: continue
                    paired.append(dict(season=season,seed=seed,variant=candidate.variant,reference=reference.variant,
                        **{m+"_delta_day":(candidate[m]-reference[m])/candidate.days for m in measures}))
        if paired:
            comparisons=pd.DataFrame(paired)
            comparisons.to_csv(out/"paired_comparison.csv",index=False)
            comparisons.groupby(["variant","reference"],sort=False)[[m+"_delta_day" for m in measures]].agg(["mean","count"]).to_csv(out/"paired_summary.csv")
    norm.groupby("variant",sort=False).mean(numeric_only=True).to_csv(out/"summary.csv")
    norm.groupby(["season","variant"],sort=False).mean(numeric_only=True).to_csv(out/"seasonal_summary.csv")
    print(norm.groupby("variant",sort=False).mean(numeric_only=True).round(3).to_string(),flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    modes=p.add_mutually_exclusive_group()
    modes.add_argument("--smoke",action="store_true",help="One summer day (default)")
    modes.add_argument("--three-days",action="store_true",help="Three consecutive summer days")
    modes.add_argument("--seasonal",action="store_true",help="Three consecutive days per season")
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--xlsx",type=Path,default=ROOT/"data/manakidis/System_Imbalance_Forecasting_Sensitivity_Analysis_Data_2025.xlsx")
    p.add_argument("--models",type=Path,help="Existing compatible all-values Exp15E-style model directory (frozen)")
    p.add_argument("--gains",nargs=3,type=float,default=[1.,1.,1.],metavar=("INTRADAY","MIDNIGHT","FLEX"))
    p.add_argument("--variants",nargs="+",choices=NAMES,default=list(NAMES))
    p.add_argument("--epsilon",type=float,default=5.)
    p.add_argument("--alpha",type=float,default=1.)
    p.add_argument("--beta",type=float,default=.5)
    p.add_argument("--confidence",type=float,default=.95)
    p.add_argument("--seeds",type=int,default=1)
    p.add_argument("--resume",action="store_true")
    p.add_argument("--no-reference-audit",action="store_true",help="Skip costly no-trade reference solves and SIDC diagnostics")
    p.add_argument("--cycling-penalty",type=float,default=None,help="Extra regularization, in addition to realized degradation")
    p.add_argument("--throughput-sweep",nargs="+",type=float,metavar="EUR_MWH",
                   help="Compare only strict 19B at these TOTAL internal RT throughput costs, plus the two original benchmarks. Actual degradation remains 20 EUR/MWh.")
    p.add_argument("--light-risk",nargs="*",choices=list(LIGHT_PROFILES),default=None,
                   help="Enable lightweight risk profiles; no names selects all five")
    p.add_argument("--risk-throughput",nargs="+",type=float,metavar="EUR_MWH",
                   help="Subset of --throughput-sweep totals at which to add risk variants")
    p.add_argument("--salvage",type=float,default=.10626)
    a=p.parse_args()
    if (a.seeds<1 or a.epsilon<=0 or min(a.alpha,a.beta,*a.gains,a.salvage)<0
            or not 0<a.confidence<1 or not np.isfinite([a.epsilon,a.alpha,a.beta,a.confidence,*a.gains,a.salvage]).all()):
        p.error("Invalid experiment parameters")
    variants=list(dict.fromkeys(a.variants))
    proto_path=ROOT/"configs/journal.yaml"
    proto=load_protocol(proto_path)
    models=None
    degradation=20.
    cycling=0. if a.cycling_penalty is None else a.cycling_penalty
    salvage=a.salvage
    model_hashes={}
    if a.models:
        models,m=load_models(a.models)
        if file_hash(proto_path)!=m["protocol_sha256"] or file_hash(a.xlsx)!=m["workbook_sha256"]:
            raise RuntimeError("Frozen model dataset/protocol mismatch")
        if not np.isclose(m["degradation_eur_mwh"],degradation):
            raise RuntimeError("Frozen model was not trained with 20 EUR/MWh degradation")
        if a.cycling_penalty is None: cycling=m["cycling_penalty_eur_mwh"]
        salvage=m["seed_terminal_eur_kwh"]
        model_hashes={n:file_hash(a.models/n) for n in
                      ("manifest.json","models.json","intraday_model.json","d1_model.json")}
    if not np.isfinite(cycling) or cycling<0:
        p.error("Invalid cycling regularization")
    sweep=None
    sweep_settings=None
    if (a.light_risk is not None) != (a.risk_throughput is not None):
        p.error("--light-risk and --risk-throughput must be specified together")
    if a.light_risk is not None and a.throughput_sweep is None:
        p.error("Lightweight risk comparisons require --throughput-sweep")
    if a.throughput_sweep is not None:
        if a.cycling_penalty is not None or a.variants!=list(NAMES) or a.models is not None:
            p.error("Throughput sweep fixes variants to strict 19B and original benchmarks, no --cycling-penalty or --models")
        try: sweep=sweep_variants(a.throughput_sweep,degradation)
        except ValueError as exc: p.error(str(exc))
        if a.light_risk is not None:
            try: sweep,sweep_settings=add_light_profiles(sweep,a.risk_throughput,a.light_risk,degradation)
            except ValueError as exc: p.error(str(exc))
        variants=[*sweep,*BASELINES]
    env=make_task_env("T1-Nominal",protocol=proto,c_thr_eur_mwh=degradation)
    if env.episode_len!=96 or not np.isclose(env.market.dt_h,.25) or env.options.settlement!="v2":
        raise RuntimeError("T1 native 96-slot settlement required")
    seeds=proto["episode"]["activation_seeds"][:a.seeds]
    if len(seeds)!=a.seeds: p.error("Not enough activation seeds")
    blocks=select_blocks(env,STARTS)
    excluded={d for ds in blocks.values() for d in ds}
    if not a.seasonal:
        blocks={"summer":blocks["summer"] if a.three_days else blocks["summer"][:1]}
    config=dict(variants=variants, blocks={k:[env.day_date(d) for d in v] for k,v in blocks.items()},
                seeds=seeds,epsilon=a.epsilon,alpha=a.alpha,beta=a.beta,confidence=a.confidence,
                degradation=degradation,cycling=cycling,salvage=salvage,
                gains=a.gains if models is not None else None,models=model_hashes,
                gate_audit=not a.no_reference_audit,protocol_sha256=file_hash(proto_path),
                workbook_sha256=file_hash(a.xlsx),runner_sha256=file_hash(Path(__file__)),
                optimizer_sha256=file_hash(ROOT/"experiment5_regime_aware/run_exp6_native.py"),
                synthetic_sha256=file_hash(ROOT/"experiment5_regime_aware/synthetic_settlement.py"),
                interpretation="development retrospective; frozen model training may overlap block dates")
    if sweep is not None:
        config["throughput_sweep_extra_by_variant"]=sweep
        config["interpretation"]="19B strict-only paired throughput sweep; same native degradation for all variants"
        if sweep_settings is not None:
            config["sweep_risk_profiles"]=sweep_settings
            config["interpretation"]="Paired strict and lightweight risk sweep; same native degradation for all variants"
    if a.resume:
        if not (a.out/"manifest.json").is_file(): p.error("No manifest to resume")
        if json.loads((a.out/"manifest.json").read_text(encoding="utf-8"))["config"]!=config:
            raise RuntimeError("Resume configuration differs; choose new output directory")
    else:
        a.out.mkdir(parents=True,exist_ok=False)
    (a.out/"completed").mkdir(exist_ok=True)
    atomic_json(a.out/"manifest.json",dict(config=config,complete=False))
    fs=VintageFeatureSpace(env,96,a.xlsx)
    E=env.plant.battery.e_max_kwh
    for season,days in blocks.items():
        pending=[(s,n) for s in seeds for n in variants
                 if not (a.out/"completed"/f"{season}_seed{s}_{n}.json").exists()]
        if not pending: continue
        print(f"Fitting causal forecasts: {season}",flush=True)
        clf,delta,value,meta=fit_for_block(env,fs,proto,days,excluded)
        atomic_json(a.out/f"forecast_fit_{season}.json",meta)
        traces={}
        caches={d:cache_day(fs,clf,delta,env,d,regime_trace=traces) for d in days}
        train=[d for d in sorted(split_days(env,"train",proto)) if env.day_date(d) in set(meta["train_dates"])]
        samples=tuple(fit_training_spreads(fs,train,env.day_start_index))
        policies={n:SyntheticPolicy(samples,a.epsilon,al,be,a.confidence)
                  for n,al,be in ((NAMES[1],0.,0.),(NAMES[2],a.alpha,0.),
                                  (NAMES[3],0.,a.beta),(NAMES[4],a.alpha,a.beta))}
        if sweep is not None:
            policies={n:policies["19B_strict"] for n in sweep}
            if sweep_settings is not None:
                # Share each immutable policy across its selected throughput costs.
                by_profile={"strict":policies[next(iter(sweep))]}
                for n,setting in sweep_settings.items():
                    profile=setting["profile"]
                    if profile not in by_profile:
                        by_profile[profile]=SyntheticPolicy(samples,a.epsilon,setting["alpha"],setting["beta"],a.confidence)
                    policies[n]=by_profile[profile]
        risk={}
        for cache in caches.values():
            for key,(dam,_) in cache.items():
                probs=traces[key]
                stats=downside_statistics(dam[:len(probs)],probs,samples)
                risk[key]=(stats,directional_penalties(stats,25.,25.,1.))
        for seed,name in pending:
            agents=[]
            run_cycling=cycling if sweep is None else sweep.get(name,0.)
            def agent_for(day,incoming):
                if name in BASELINES:
                    return build_registered_algorithm(name,env)
                synthetic=policies.get(name)
                opts=dict(backed_trade=False,rt_tracking="all",imbalance_reward=name==NAMES[0],
                    downside_cache=risk if name=="downside_no_reward" else None,
                    synthetic_policy=synthetic,synthetic_probabilities=traces if synthetic else None,
                    audit_sidc=not a.no_reference_audit,midnight_value=salvage,
                    feasibility_recovery=True,cycling_penalty_eur_mwh=run_cycling)
                cls=PilotAgent if models is None else CalibratedAgent
                if models is not None:
                    opts.update(day=day,gains=a.gains,models=models,
                                early_context=next_early_context(env,fs,day) if a.gains[1] else None)
                agent=cls(env,fs,caches[day],[],"original",True,True,value,.5,25.,**opts)
                agent.config.reserve_buffer_mode="proportional"
                agent.config.feasibility_recovery=True
                agent.config.terminal_energy_value_eur_per_kwh=salvage
                agent.config.throughput_penalty_eur_mwh+=degradation
                agents.append(agent)
                return agent
            folder=a.out/"runs"/season/name/f"seed{seed}"
            if folder.exists():
                folder=folder.with_name(folder.name+"_retry_"+dt.datetime.now().strftime("%Y%m%d_%H%M%S_%f"))
            folder.mkdir(parents=True)
            result=native_rollout(env,days,seed,.5,agent_for,folder)
            audit=[]
            for i,agent in enumerate(agents,1):
                records=agent.sidc_speculation_records
                if records:
                    pd.DataFrame(records).to_csv(folder/f"speculation_{i}.csv",index=False)
                    audit.extend(records)
                if models is not None:
                    pd.DataFrame(agent.calibration_records).to_csv(folder/f"calibration_{i}.csv",index=False)
            steps=pd.concat([pd.read_csv(folder/f"native_steps_{i}.csv") for i in range(1,len(days)+1)])
            audited=bool(agents) and not a.no_reference_audit
            row=dict(season=season,variant=name,seed=seed,days=len(days),folder=str(folder),
                adjusted_eur=result["native_cash_eur"]+salvage*E*(result["native_final_soc"]-.5),
                actual_negative_imbalance_cash_eur=float(-steps["imbalance_eur"].clip(upper=0).sum()),
                actual_id_spread_eur=float(steps["id_spread_eur"].sum()),
                audit_gates=len(audit) if audited else None,
                audit_added_imbalance_kwh=sum(r["fixed_delivery_added_imbalance_kwh"] for r in audit) if audited else None,
                audit_profitable_added_imbalance_kwh=sum(r["fixed_delivery_added_imbalance_kwh"] for r in audit
                    if r["forecast_settlement_trade_delta_eur"]>1e-6) if audited else None,
                audit_reference_failures=sum(r["reference_status"]=="failed" for r in audit) if audited else None,
                audit_profitable_net_added_gates=sum(r["forecast_settlement_trade_delta_eur"]>1e-6 and
                    r["fixed_delivery_added_imbalance_kwh"]>.001 and
                    r["planned_target_imbalance_kwh"]-r["fixed_delivery_no_trade_imbalance_kwh"]>.001 for r in audit) if audited else None,
                audit_profitable_ref_added_gates=sum(r["forecast_settlement_trade_delta_eur"]>1e-6 and
                    r["fixed_delivery_added_imbalance_kwh"]>.001 and r.get("target_delta_kwh",0.)>.001 for r in audit) if audited else None,
                **result)
            if sweep is not None:
                row.update(capacity_kwh=E,
                    internal_extra_throughput_eur_mwh=run_cycling if name in sweep else None,
                    internal_rt_throughput_eur_mwh=degradation+run_cycling if name in sweep else None,
                    internal_d1_throughput_eur_mwh=float(agents[0].config.throughput_penalty_eur_mwh) if agents else None)
                if sweep_settings is not None:
                    setting=sweep_settings.get(name,{})
                    row.update(risk_profile=setting.get("profile"),risk_alpha=setting.get("alpha"),risk_beta=setting.get("beta"))
            atomic_json(a.out/"completed"/f"{season}_seed{seed}_{name}.json",row)
            print(f"{season} {name} seed={seed} adjusted={row['adjusted_eur']:.2f} "
                  f"imbalance={row['native_abs_imbalance_kwh']:.1f} kWh",flush=True)
            summarize(a.out)
    atomic_json(a.out/"manifest.json",dict(config=config,complete=True))
    summarize(a.out)


if __name__=="__main__":
    main()
