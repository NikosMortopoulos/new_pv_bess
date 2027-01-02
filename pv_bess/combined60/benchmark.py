"""Standalone Combined-60 evaluation; no RL or old experiment imports."""
from __future__ import annotations
import argparse
import datetime as dt
import hashlib
import json
from pathlib import Path
import shutil
import numpy as np
import pandas as pd
from pv_bess_gym.benchmark.tasks import load_protocol, make_task_env
from .forecast_features import VintageFeatureSpace
from .forecasting import Bank
from .controller import make_controller, TAIL, CONTROLLER_NAME, NATIVE_DEGRADATION_EUR_MWH

ROOT = Path(__file__).resolve().parents[1]

CF_COUNTERS = ("cf_reference_failures","cf_redistribution_failures","cf_solves")


RT_COUNTERS = ("rt_tracking_steps","rt_tracking_corrections","rt_priority_conflicts",
               "rt_min_abs_imbalance_kwh","rt_pre_projection_abs_imbalance_kwh",
               "rt_post_projection_abs_imbalance_kwh","rt_projection_kwh")


def file_hash(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda:f.read(2**20), b""):
            h.update(chunk)
    return h.hexdigest()

def read(p): return json.loads(p.read_text(encoding="utf-8"))


def write(p,x):
    p.parent.mkdir(parents=True,exist_ok=True)
    t=p.with_suffix(p.suffix+".tmp")
    t.write_text(json.dumps(x,indent=2,default=lambda y:y.item() if isinstance(y,np.generic) else str(y)),encoding="utf-8")
    t.replace(p)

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

def native_rollout(env, days, seed, soc, agent_for, folder):
    from pv_bess_gym.benchmark.episodes import run_episode, COMPONENTS
    daily = []
    for i, day in enumerate(days):
        monitored = MeteredEpisode(env, True)
        agent = agent_for(day, soc)
        r = run_episode(monitored, agent, day, seed, soc)
        if len(monitored.records) != env.episode_len:
            raise RuntimeError("Incomplete native replay")
        r.update(monitored.totals)
        r["initial_soc"] = soc
        target = getattr(agent, "soc_target", None)
        r["mpc_terminal_soc_target"] = None if target is None else float(target)
        if target is not None:
            r["mpc_terminal_soc_error"] = float(r["final_soc"])-float(target)
        cfg = getattr(agent, "config", None)
        r["d1_terminal_soc_target"] = getattr(cfg, "terminal_soc_target", None)
        r["d1_terminal_energy_value_eur_per_kwh"] = getattr(cfg,"terminal_energy_value_eur_per_kwh",None)
        r["mpc_midnight_value_eur_per_kwh"] = getattr(agent,"midnight_value",None)
        for k in ("solve_failures","id_failures","guard_interventions","fallback_steps",
                  "d1_fallback","sidc_rejected","sidc_no_trade_fallback_failures",
                  "dispatch_failures","sidc_dispatch_recovered","d1_solver_retry",
                  "planned_sidc_abs_imbalance_kwh","sidc_plans_checked",*RT_COUNTERS,*CF_COUNTERS):
            if hasattr(agent,k): r[k] = getattr(agent,k)
        if hasattr(agent,"d1_solver_status"): r["d1_solver_status"]=agent.d1_solver_status
        feasibility=getattr(agent,"feasibility_records",[])
        if feasibility:
            pd.DataFrame(feasibility).to_csv(folder/f"feasibility_{i+1}.csv",index=False)
        cash = sum(r[k] for k in COMPONENTS[:5])-r["degradation_eur"]-r["penalties_eur"]
        if not np.isclose(cash, r["profit_eur"], atol=1e-5, rtol=1e-7):
            raise RuntimeError("Native cash reconciliation failed")
        soc = float(r["final_soc"])
        trace=pd.DataFrame(monitored.records)
        r["ac_throughput_kwh"]=float(trace["p_batt_real_kw"].abs().sum()*env.market.dt_h)
        # The battery is initialized by env.reset inside run_episode.
        if env.plant.battery.deg_eur_per_kwh_throughput>0 and not env.battery.degradation_on_ac_power:
            raise RuntimeError("Expected AC power degradation basis for joint objective parity")
        if env.battery.degradation_on_ac_power:
            expected_deg=r["ac_throughput_kwh"]*env.plant.battery.deg_eur_per_kwh_throughput
            if not np.isclose(r["degradation_eur"],expected_deg,atol=1e-5,rtol=1e-6):
                raise RuntimeError("Native AC degradation reconciliation failed")
        tracking=getattr(agent,"rt_tracking_records",[])
        if tracking:
            rt=pd.DataFrame(tracking).rename(columns=lambda c:c if c=="t" else "rt_"+c)
            trace=trace.merge(rt,on="t",how="left",validate="one_to_one")
            mask=trace["rt_min_abs_imbalance_kwh"].notna()
            r["rt_actual_abs_imbalance_kwh"]=float(trace.loc[mask,"absolute_imbalance_kwh"].sum())
            r["rt_actual_minus_min_abs_imbalance_kwh"]=float((trace.loc[mask,"absolute_imbalance_kwh"]-trace.loc[mask,"rt_min_abs_imbalance_kwh"]).sum())
        risk_records=getattr(agent,"imbalance_risk_records",[])
        if risk_records:
            pd.DataFrame(risk_records).to_csv(folder/f"imbalance_risk_{i+1}.csv",index=False)
        cf_records=getattr(agent,"counterfactual_records",[])
        if cf_records:
            pd.DataFrame(cf_records).to_csv(folder/f"counterfactual_{i+1}.csv",index=False)
        daily.append(r)
        trace.to_csv(folder/f"native_steps_{i+1}.csv",index=False)
    pd.DataFrame(daily).to_csv(folder/"native_daily.csv",index=False)
    return dict(native_cash_eur=sum(r["profit_eur"] for r in daily),
                native_final_soc=soc,
                native_abs_imbalance_kwh=sum(r["absolute_imbalance_kwh"] for r in daily),
                native_shortfall_mwh=sum(r["shortfall_mwh"] for r in daily),
                native_throughput_kwh=sum(r["throughput_kwh"] for r in daily),
                native_ac_throughput_kwh=sum(r["ac_throughput_kwh"] for r in daily),
                native_curtailed_kwh=sum(r["curtailed_kwh"] for r in daily),
                native_violation_kw_sum=sum(r["violation_kw_sum"] for r in daily),
                native_activation_requested_kwh=sum(r["activation_requested_kwh"] for r in daily),
                native_activation_delivered_kwh=sum(r["activation_delivered_kwh"] for r in daily),
                native_solve_failures=sum(r.get("solve_failures",0) for r in daily),
                **{"native_"+k:sum(r.get(k,0) for r in daily) for k in
                   ("d1_fallback","sidc_rejected","sidc_no_trade_fallback_failures",
                  "dispatch_failures","sidc_dispatch_recovered","d1_solver_retry",
                    "planned_sidc_abs_imbalance_kwh","sidc_plans_checked",*RT_COUNTERS,*CF_COUNTERS,
                    "rt_actual_abs_imbalance_kwh","rt_actual_minus_min_abs_imbalance_kwh")},
                **{"native_"+k:sum(r[k] for r in daily) for k in COMPONENTS})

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


def run_day(env, fs, bank, day, seed, soc, folder):
    cache, probs, policy, value = bank.day(day)
    agents=[]
    def factory(d, incoming):
        a=make_controller(env,fs,cache,probs,policy,value,audit=True)
        agents.append(a)
        return a
    if folder.exists(): shutil.rmtree(folder)
    folder.mkdir(parents=True)
    r=native_rollout(env,[day],seed,float(soc),factory,folder)
    trace=pd.read_csv(folder/"native_steps_1.csv")
    audits=agents[0].sidc_speculation_records
    if audits: pd.DataFrame(audits).to_csv(folder/"speculation.csv",index=False)
    flags=net=0
    for a in audits:
        prof=a["forecast_settlement_trade_delta_eur"]>1e-6 and a["fixed_delivery_added_imbalance_kwh"]>.001
        flags+=int(prof and a.get("target_delta_kwh",0.)>.001)
        net+=int(prof and a["planned_target_imbalance_kwh"]-a["fixed_delivery_no_trade_imbalance_kwh"]>.001)
    positive=float(trace.imbalance_eur.clip(lower=0).sum())
    adjusted=r["native_cash_eur"]+TAIL*env.plant.battery.e_max_kwh*(r["native_final_soc"]-soc)
    return dict(**r,date=str(env.day_date(day)),initial_soc=float(soc),
        variant="teacher",action=0,adjusted_eur=float(adjusted),
        adjusted_excl_positive_eur=float(adjusted-positive),
        positive_imbalance_cash_eur=positive,
        negative_imbalance_cash_eur=float(-trace.imbalance_eur.clip(upper=0).sum()),
        committed_up_kw=float(trace.d1_cap_up_kw.iloc[0]),
        committed_down_kw=float(trace.d1_cap_down_kw.iloc[0]),
        audit_gates=len(audits),audit_ref_flags=flags,audit_net_flags=net,
        audit_reference_failures=sum(a["reference_status"]!="ok" for a in audits))


def compare_reference(d, path, out, complete):
    """Compare native per-day accounting against the original Exp23 teacher."""
    ref=pd.read_csv(path)
    if "variant" in ref:ref=ref[ref.variant=="teacher"]
    keys=["origin","seed","step","date"]
    if ref.duplicated(keys).any() or d.duplicated(keys).any():
        raise ValueError("Duplicate reference or new daily states")
    # Require matching coverage for all newly executed dates; smoke may be a subset.
    merged=d.merge(ref,on=keys,suffixes=("_new","_old"),validate="one_to_one",how="left",indicator=True)
    if not (merged._merge=="both").all():raise ValueError("Reference is missing matched days")
    fields=["initial_soc","native_final_soc","native_cash_eur","native_abs_imbalance_kwh",
            "native_ac_throughput_kwh","native_curtailed_kwh","native_shortfall_mwh",
            "native_violation_kw_sum","native_solve_failures","native_d1_fallback",
            "committed_up_kw","committed_down_kw","positive_imbalance_cash_eur",
            "audit_gates","audit_ref_flags","audit_net_flags","audit_reference_failures"]
    checks={}
    for k in fields:
        x=merged[k+"_new"].to_numpy(float);y=merged[k+"_old"].to_numpy(float)
        tolerance=1e-4 if k not in ("initial_soc","native_final_soc") else 1e-6
        checks[k]=dict(max_abs_error=float(np.max(abs(x-y))),
                       passed=bool(np.allclose(x,y,atol=tolerance,rtol=1e-7)))
    write(out/"parity.json",dict(days=len(d),complete=complete,
        all_metrics_match=all(x["passed"] for x in checks.values()),checks=checks,
        note="Daily accounting parity, not a proof of identical 15-minute actions."))
    print("Reference parity:",all(x["passed"] for x in checks.values()),f"({len(d)} days)")


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data",type=Path,required=True,help="Original completed Exp20 output containing manifest.json")
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--xlsx",type=Path,default=ROOT/"data/manakidis/System_Imbalance_Forecasting_Sensitivity_Analysis_Data_2025.xlsx")
    p.add_argument("--phase",choices=["development","confirmation"],default="development")
    p.add_argument("--smoke",action="store_true")
    p.add_argument("--resume",action="store_true")
    p.add_argument("--max-blocks",type=int,default=0)
    p.add_argument("--activation-seeds",type=int,nargs="+")
    p.add_argument("--reference",type=Path,help="Optional Exp23 development daily.csv for parity checks")
    args=p.parse_args()
    if args.max_blocks<0:p.error("Invalid max blocks")
    m=read(args.data/"manifest.json")
    if not m.get("complete") or m["settings"]["teacher"]!=CONTROLLER_NAME or m["settings"].get("teacher_model") is not None:
        p.error("Use original completed Exp20 dataset, without a learned teacher")
    proto_path=ROOT/"configs/journal.yaml"
    if file_hash(proto_path)!=m["settings"]["protocol_sha256"] or file_hash(args.xlsx)!=m["settings"]["workbook_sha256"]:
        raise RuntimeError("Workbook/protocol differs from original Combined-60 bank")
    env=make_task_env("T1-Nominal",protocol=load_protocol(proto_path),c_thr_eur_mwh=NATIVE_DEGRADATION_EUR_MWH)
    if env.episode_len!=96 or not np.isclose(env.market.dt_h,.25) or env.options.settlement!="v2":
        raise RuntimeError("Native parity required")
    fs=VintageFeatureSpace(env,96,args.xlsx);bank=Bank(env,fs,m)
    bb=blocks(m,"development" if args.phase=="development" else "validation")
    if args.smoke:bb=bb[:1]
    seeds=args.activation_seeds or [int(m["settings"]["seeds"][0])]
    if not bb or len(seeds)!=len(set(seeds)):raise ValueError("No blocks or duplicate seeds")
    plan=[dict(block=b,seed=seed) for b in bb for seed in seeds]
    dates={r["day"]:r["date"] for r in m["settings"]["rows"]}
    for job in plan:
        for day in job["block"]["days"]:
            if str(env.day_date(day))!=dates[day]:raise RuntimeError("Calendar mismatch")
        if np.any(np.diff([env.day_start_index(day) for day in job["block"]["days"]])!=env.episode_len):
            raise RuntimeError("Nonconsecutive raw data in block")
    settings=dict(phase=args.phase,smoke=args.smoke,plan=plan,
        manifest_sha256=file_hash(args.data/"manifest.json"),
        source_hashes={x.name:file_hash(x) for x in sorted(Path(__file__).parent.glob("*.py"))},
        reference_sha256=file_hash(args.reference) if args.reference else None)
    ck=args.out/"checkpoint.json"
    if args.resume:
        saved=read(ck)
        if saved["settings"]!=settings:raise RuntimeError("Resume configuration differs")
        rows=saved["rows"]; start=saved["completed"]
    else:
        args.out.mkdir(parents=True,exist_ok=False)
        start=0;rows=[]
        write(ck,dict(settings=settings,completed=0,rows=[]))
    completed=start
    for i in range(start,len(plan)):
        if args.max_blocks and i-start>=args.max_blocks:break
        j=plan[i];b=j["block"];seed=j["seed"];soc=.5;rr=[]
        for step,day in enumerate(b["days"]):
            folder=args.out/"runs"/f"{i:04d}"/f"day{step+1}"
            r=run_day(env,fs,bank,day,seed,soc,folder)
            soc=r["native_final_soc"]
            rr.append(dict(**r,origin=b["origin"],step=step,seed=seed))
        rows.extend(rr);completed=i+1
        write(ck,dict(settings=settings,completed=completed,rows=rows))
        print(f"{completed}/{len(plan)} {b['origin']} seed={seed} adjusted={sum(r['adjusted_eur'] for r in rr):.2f}",flush=True)
    if rows:
        d=pd.DataFrame(rows);d.to_csv(args.out/"daily.csv",index=False)
        summary=dict(controller=CONTROLLER_NAME,complete=completed==len(plan),days=len(d),
            adjusted_eur_day=float(d.adjusted_eur.mean()),
            adjusted_excl_positive_imbalance_eur_day=float(d.adjusted_excl_positive_eur.mean()),
            cash_eur_day=float(d.native_cash_eur.mean()),
            abs_imbalance_kwh_day=float(d.native_abs_imbalance_kwh.mean()),
            throughput_kwh_day=float(d.native_ac_throughput_kwh.mean()),
            shortfall_mwh=float(d.native_shortfall_mwh.sum()),violations_kw=float(d.native_violation_kw_sum.sum()),
            failures=int(d.native_solve_failures.sum()),d1_fallbacks=int(d.native_d1_fallback.sum()),
            audit_gates=int(d.audit_gates.sum()),audit_ref_flags=int(d.audit_ref_flags.sum()),
            audit_net_flags=int(d.audit_net_flags.sum()),audit_reference_failures=int(d.audit_reference_failures.sum()))
        pd.DataFrame([summary]).to_csv(args.out/"summary.csv",index=False)
        write(args.out/"summary.json",summary)
        print(json.dumps(summary,indent=2))
        if args.reference:compare_reference(d,args.reference,args.out,completed==len(plan))

if __name__=="__main__":main()
