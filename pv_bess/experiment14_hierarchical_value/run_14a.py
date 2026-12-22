"""Cross-day opportunity value audit; no learned controller or online use of oracle data."""
from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import time

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from oracle_teacher import solve_inventory_oracle
STARTS = dict(winter="2025-02-20", spring="2025-05-15",
              summer="2025-08-01", autumn="2025-09-15")
TEST_CUTOFF = "2025-10-01"
DOWNSIDE_TEACHER = "causal-joint-downside-risk"
CF_TEACHER = "causal-joint-cf-redistribute"
RISK_TEACHERS = (DOWNSIDE_TEACHER, CF_TEACHER)
NO_REWARD_TEACHERS = ("causal-joint-no-imb-reward", *RISK_TEACHERS)
CF_COUNTERS = ("cf_reference_failures","cf_redistribution_failures","cf_solves")
RT_TEACHERS = {"causal-joint-rt-gate":"gate", "causal-joint-rt-all":"all", **{t:"all" for t in NO_REWARD_TEACHERS}}
STRUCTURAL_TEACHERS = ("causal-joint-backed", "causal-joint-buffer", "causal-joint-both", *RT_TEACHERS)
RT_COUNTERS = ("rt_tracking_steps","rt_tracking_corrections","rt_priority_conflicts",
               "rt_min_abs_imbalance_kwh","rt_pre_projection_abs_imbalance_kwh",
               "rt_post_projection_abs_imbalance_kwh","rt_projection_kwh")
ORIGINAL_BENCHMARKS = ("da-opt-mpc", "da-opt-id-mpc")
RESEARCH_TEACHERS = ("causal-joint", "causal-joint-aligned", *STRUCTURAL_TEACHERS)
CAUSAL_TEACHERS = (*RESEARCH_TEACHERS, *ORIGINAL_BENCHMARKS)
TEACHERS = ("oracle-deliver", "backed-proxy", "oracle-unrestricted", *CAUSAL_TEACHERS)
KEYS = ["season", "origin", "horizon_days", "activation_seed", "teacher",
        "salvage_eur_kwh"]


def select_window(env, origin, horizon):
    """Reject missing dates, DST, nonadjacent raw rows, test data."""
    lookup = {str(env.day_date(i)): i for i in range(env.num_days)}
    first = dt.date.fromisoformat(origin)
    dates = [(first + dt.timedelta(days=k)).isoformat() for k in range(horizon)]
    if not dates or dates[-1] >= TEST_CUTOFF:
        raise ValueError(f"Window {dates} enters locked final test or is empty")
    if any(d not in lookup for d in dates):
        raise ValueError(f"Missing/incomplete day in {dates}")
    days = [lookup[d] for d in dates]
    if np.any(np.diff([env.day_start_index(d) for d in days]) != env.episode_len):
        raise ValueError(f"Noncontinuous data for {dates}")
    return days


def curve_tables(rows):
    """Relative TOTAL value at 50% and adjacent slope with solver-gap intervals.
    For policy/replay estimates there is no optimization bound. Never net out
    the initial energy value: that would change the economic marginal label.
    """
    df = pd.DataFrame(rows)
    df["solver_upper_eur"] = pd.to_numeric(df["solver_upper_eur"], errors="coerce")
    curves, slopes = [], []
    for _, group in df.groupby(KEYS, sort=False, dropna=False):
        group = group.sort_values("initial_energy_kwh")
        if group.initial_energy_kwh.duplicated().any():
            raise ValueError("Duplicate energy in curve")
        refs = group[np.isclose(group.initial_soc, .5)]
        ref = refs.iloc[0] if len(refs) == 1 else None
        for _, row in group.iterrows():
            rec = row.to_dict()
            rec["relative_value_eur"] = (row.value_eur-ref.value_eur
                                         if ref is not None else np.nan)
            rec["native_relative_value_eur"] = (row.native_value_eur-ref.native_value_eur
                                                if ref is not None else np.nan)
            curves.append(rec)
        for (_, a), (_, b) in zip(group.iloc[:-1].iterrows(), group.iloc[1:].iterrows()):
            de = b.initial_energy_kwh-a.initial_energy_kwh
            if de <= 0:
                raise ValueError("Nonincreasing energy grid")
            slope = (b.value_eur-a.value_eur)/de
            # For maximizing MILP: incumbent <= true optimum <= dual.
            lo = (b.value_eur-a.solver_upper_eur)/de
            hi = (b.solver_upper_eur-a.value_eur)/de
            slopes.append({**{k:a[k] for k in KEYS}, "soc_left":a.initial_soc,
                "soc_right":b.initial_soc, "energy_mid_kwh":(a.initial_energy_kwh+b.initial_energy_kwh)/2,
                "marginal_eur_kwh":slope, "solver_lower_eur_kwh":lo,
                "solver_upper_eur_kwh":hi, "sign_certified":bool(np.isfinite(lo) and
                np.isfinite(hi) and (lo>0 or hi<0)),
                "native_marginal_eur_kwh":(b.native_value_eur-a.native_value_eur)/de})
    return pd.DataFrame(curves), pd.DataFrame(slopes)


def file_hash(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda:f.read(2**20), b""):
            h.update(chunk)
    return h.hexdigest()


def write_json(path, obj):
    path.write_text(json.dumps(obj, indent=2, default=str, allow_nan=False), encoding="utf-8")


def causal_terminal_target(teacher, incoming_soc, fixed_target):
    """Align the soft joint-MPC target to the actual incoming daily SOC."""
    if teacher == "causal-joint-aligned":
        return float(incoming_soc)
    if teacher == "causal-joint" or teacher in STRUCTURAL_TEACHERS:
        return float(fixed_target)
    raise ValueError(f"Unknown causal teacher {teacher}")


def native_rollout(env, days, seed, soc, agent_for, folder):
    from pv_bess_gym.benchmark.episodes import run_episode, COMPONENTS
    from run_exp9_neutral import MeteredEpisode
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


def one_point(env, days, seed, soc, teacher, salvage, folder, args, agent_for=None):
    from pv_bess_gym.oracle import OraclePlanAgent
    E = float(env.plant.battery.e_max_kwh)
    folder.mkdir(parents=True, exist_ok=False)
    started = time.perf_counter()
    if teacher in CAUSAL_TEACHERS:
        if agent_for is None: raise ValueError("Missing causal factory")
        result = native_rollout(env, days, seed, soc, agent_for, folder)
        cash = result["native_cash_eur"]
        value = cash + salvage * E * result["native_final_soc"]
        result.update(cash_eur=cash,value_eur=value,final_soc=result["native_final_soc"],
                      solver_upper_eur=None,mip_gap=None,solver_status="policy_rollout")
    else:
        o = solve_inventory_oracle(env,days,soc_init=soc,activation_seed=seed,
             allow_imbalance=teacher=="oracle-unrestricted",
             deliver_epsilon_kwh=args.delivery_epsilon,time_limit_s=args.time_limit,
             mip_rel_gap=args.mip_gap,terminal_value=salvage,backed_proxy=teacher=="backed-proxy")
        b = o.breakdown
        cash = sum(b[k] for k in ("dam_eur","id_eur","imbalance_eur","afrr_capacity_eur","afrr_activation_eur"))-b["degradation_eur"]-b["penalties_eur"]
        if not np.isclose(cash+b["terminal_salvage_eur"],o.objective_eur,atol=1e-4,rtol=1e-7):
            raise RuntimeError("Oracle objective reconciliation failed")
        np.savez_compressed(folder/"oracle_plan.npz",**o.plan)
        replay = OraclePlanAgent(env,o)
        result = native_rollout(env,days,seed,soc,lambda day, incoming_soc:replay,folder)
        result.update(cash_eur=cash,value_eur=o.objective_eur,
            final_soc=float(o.plan["soc"][-1]),solver_upper_eur=o.upper_bound_eur,
            mip_gap=o.mip_gap,solver_status=o.status,solver_seconds=o.solve_seconds,
            solver_retries=o.retries,disposal_kwh=float(o.plan["disposal_kwh"].sum()),
            simultaneous_dc_kwh=float(o.plan["simultaneous_dc_kw"].sum()*env.market.dt_h),
            simultaneous_grid_kwh=float(o.plan["simultaneous_grid_kw"].sum()*env.market.dt_h),
            modeled_abs_imbalance_kwh=float(np.abs(o.plan["imbalance_kw"]).sum()*env.market.dt_h),
            modeled_shortfall_kwh=float(o.plan["shortfall_kw"].sum()*env.market.dt_h),
            modeled_violation_kw_sum=float(o.plan["violation_kw"].sum()),**b)
    result["native_value_eur"]=result["native_cash_eur"]+salvage*E*result["native_final_soc"]
    # This separate comparator neutralizes the starting inventory. It is not
    # the continuation-value label used by curve_tables.
    result["native_inventory_adjusted_eur"]=result["native_value_eur"]-salvage*E*soc
    result.update(initial_soc=soc,initial_energy_kwh=soc*E,
                  elapsed_seconds=time.perf_counter()-started)
    return result


def fixed_soc_tables(rows, out):
    """Fixed initial inventory comparisons; no marginal-value fitting."""
    df=pd.DataFrame(rows)
    metrics=["native_cash_eur","native_inventory_adjusted_eur",
             "inventory_adjustment_eur","native_abs_imbalance_kwh",
             "native_imbalance_eur","native_shortfall_mwh","native_throughput_kwh","native_ac_throughput_kwh","native_degradation_eur",
             "native_curtailed_kwh","native_solve_failures","native_violation_kw_sum",*["native_"+k for k in CF_COUNTERS]]
    metrics=[m for m in metrics if m in df]
    df["inventory_adjustment_eur"]=df["native_inventory_adjusted_eur"]-df["native_cash_eur"]
    if "inventory_adjustment_eur" not in metrics:
        metrics.append("inventory_adjustment_eur")
    groups=["horizon_days","activation_seed","teacher","salvage_eur_kwh","initial_soc"]
    def summarize(keys):
        g=df.groupby(keys,sort=False,dropna=False)
        out=g.agg(n_episodes=("origin","size"), mean_final_soc=("native_final_soc","mean")).reset_index()
        for m in metrics:
            out=out.merge(g[m].sum().rename("total_"+m).reset_index(),on=keys,validate="one_to_one")
        out["simulated_days"]=out["n_episodes"]*out["horizon_days"]
        for m in metrics:
            out[m+"_per_day"]=out["total_"+m]/out["simulated_days"]
        return out
    summarize(groups).to_csv(out/"controller_summary.csv",index=False)
    summarize(["season",*groups]).to_csv(out/"seasonal_summary.csv",index=False)
    pair_keys=["season","origin","horizon_days","activation_seed","salvage_eur_kwh","initial_soc"]
    paired=[]
    for baseline in ORIGINAL_BENCHMARKS:
        ref=df.loc[df.teacher==baseline,pair_keys+metrics]
        if ref.empty:
            continue
        p=df.merge(ref,on=pair_keys,suffixes=("","_benchmark"),validate="many_to_one")
        p["benchmark"]=baseline
        for m in metrics:
            p["delta_"+m]=p[m]-p[m+"_benchmark"]
        paired.append(p[p.teacher!=baseline][pair_keys+["teacher","benchmark"]+["delta_"+m for m in metrics]])
    if paired:
        pd.concat(paired,ignore_index=True).to_csv(out/"paired_vs_original.csv",index=False)


def plots(curves, slopes, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    for season in curves.season.unique():
        fig, axes=plt.subplots(2,1,figsize=(10,8),sharex=True)
        for keys,g in curves[curves.season==season].groupby(KEYS[1:]):
            origin,h,seed,teacher,salvage=keys
            label=f"{origin}, {h}d, {teacher}, seed {seed}, salvage {salvage:g}"
            line,=axes[0].plot(g.initial_soc*100,g.relative_value_eur,marker=".",label=label)
            if teacher not in CAUSAL_TEACHERS:
                axes[0].plot(g.initial_soc*100,g.native_relative_value_eur,
                             linestyle=":",color=line.get_color(),alpha=.7)
            m=slopes[(slopes.season==season)&(slopes.origin==origin)&
                     (slopes.horizon_days==h)&(slopes.activation_seed==seed)&
                     (slopes.teacher==teacher)&(slopes.salvage_eur_kwh==salvage)]
            x=(m.soc_left+m.soc_right)*50
            axes[1].plot(x,m.marginal_eur_kwh,marker=".",color=line.get_color())
            if teacher not in CAUSAL_TEACHERS:
                axes[1].fill_between(np.asarray(x,float),np.asarray(m.solver_lower_eur_kwh,float),
                    np.asarray(m.solver_upper_eur_kwh,float),alpha=.12,color=line.get_color())
        axes[0].set_ylabel("Relative value vs 50% [EUR]")
        axes[1].set_ylabel("Marginal value [EUR/kWh]")
        axes[1].set_xlabel("Initial SOC [%]")
        for ax in axes: ax.axhline(0,color="gray",lw=.7); ax.grid(alpha=.2)
        axes[0].legend(fontsize=6,loc="best")
        fig.tight_layout(); fig.savefig(out/f"{season}.png",dpi=140); plt.close(fig)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--seasonal",action="store_true",help="All 12 origins; otherwise one summer origin")
    p.add_argument("--seasons",nargs="+",choices=tuple(STARTS),help="Seasonal subset; requires --seasonal")
    p.add_argument("--origins-per-season",type=int,choices=[1,2,3],default=3,
                   help="1 origin with --horizons 3 gives one continuous 3-day block per season")
    p.add_argument("--horizons",type=int,nargs="+",default=[1])
    grid=p.add_mutually_exclusive_group()
    grid.add_argument("--soc-grid",type=float,nargs="+",default=None)
    grid.add_argument("--fixed-soc",type=float,help="Single initial SOC for controller benchmarking; skips marginal curves")
    grid.add_argument("--soc-step",type=int,choices=[1,5,15,45],help="Grid step in percentage points, from SOC 0.05 to 0.95 including 0.50")
    p.add_argument("--teachers",nargs="+",choices=TEACHERS,default=["oracle-deliver","backed-proxy","causal-joint"])
    p.add_argument("--salvage",type=float,nargs="+",default=[.10626],help="EUR/kWh terminal salvage; policy evaluated ex post, not reoptimized")
    p.add_argument("--seeds",type=int,default=1)
    p.add_argument("--time-limit",type=float,default=30.)
    p.add_argument("--mip-gap",type=float,default=1e-4)
    p.add_argument("--delivery-epsilon",type=float,default=0.,help="oracle delivery tolerance kWh/slot")
    p.add_argument("--xlsx",type=Path,default=ROOT/"data/manakidis/System_Imbalance_Forecasting_Sensitivity_Analysis_Data_2025.xlsx")
    p.add_argument("--no-plots",action="store_true")
    p.add_argument("--no-original-benchmarks",action="store_true",
                   help="Skip automatic original repository baselines for a research-controller run")
    p.add_argument("--degradation-eur-mwh",type=float,default=0.,help="Native settlement throughput cost and additional controller throughput cost")
    p.add_argument("--imbalance-tolerance-kwh",type=float,default=.01,help="Counterfactual total/locked/target absolute imbalance budget tolerance")
    p.add_argument("--mpc-risk",type=float,default=25.,help="For structural variants only; EUR/MWh")
    p.add_argument("--downside-prob-weight",type=float,default=25.,help="EUR/MWh times probability of settlement loss")
    p.add_argument("--downside-severity-weight",type=float,default=1.,help="Multiplier on expected loss EUR/MWh")
    p.add_argument("--mpc-horizon",type=int,default=32,help="For structural variants only; steps, extended to current SIDC delivery block")
    p.add_argument("--d1-terminal-value",type=float,default=None,help="Optional linear EUR/kWh D1 terminal reward for structural variants")
    p.add_argument("--midnight-value",type=float,default=None,help="Optional linear EUR/kWh MPC midnight reward for structural variants")
    p.add_argument("--mpc-terminal-penalty",type=float,default=.5,help="Legacy target penalty EUR/kWh for structural variants")
    args=p.parse_args()
    if not args.no_original_benchmarks and any(t in RESEARCH_TEACHERS for t in args.teachers):
        args.teachers += [t for t in ORIGINAL_BENCHMARKS if t not in args.teachers]
    if (min(args.horizons)<1 or len(set(args.horizons))!=len(args.horizons)
        or len(set(args.teachers))!=len(args.teachers) or len(set(args.salvage))!=len(args.salvage)
        or not np.isfinite(args.salvage).all() or args.seeds<1 or args.time_limit<=0
        or args.mip_gap<0 or args.delivery_epsilon<0):
        p.error("Invalid horizons, teachers, salvage or solver settings")
    if (not 1<=args.mpc_horizon<=32 or not np.isfinite(args.mpc_risk) or args.mpc_risk<0
        or not np.isfinite(args.mpc_terminal_penalty) or args.mpc_terminal_penalty<0
        or any(v is not None and not np.isfinite(v) for v in (args.d1_terminal_value,args.midnight_value))):
        p.error("Invalid structural MPC parameters")
    if (not np.isfinite([args.downside_prob_weight,args.downside_severity_weight]).all()
        or min(args.downside_prob_weight,args.downside_severity_weight)<0
        or (any(t in NO_REWARD_TEACHERS for t in args.teachers) and args.mpc_risk<=0)):
        p.error("No-reward MPC needs positive base risk and nonnegative finite downside weights")
    if not np.isfinite([args.degradation_eur_mwh,args.imbalance_tolerance_kwh]).all() or min(args.degradation_eur_mwh,args.imbalance_tolerance_kwh)<0:
        p.error("Invalid degradation cost or counterfactual tolerance")
    if args.seasons is not None and not args.seasonal:
        p.error("--seasons requires --seasonal")
    if args.seasons is not None and len(set(args.seasons))!=len(args.seasons):
        p.error("Duplicate seasons")
    if args.fixed_soc is not None:
        socs=[args.fixed_soc]
        if not np.isfinite(socs).all():
            p.error("Fixed SOC must be finite")
    else:
        socs=([i/100 for i in range(5,96,args.soc_step)] if args.soc_step else
              sorted(set(args.soc_grid or [.05,.5,.95])))
        if len(socs)<2 or not np.isfinite(socs).all() or not any(np.isclose(socs,.5)):
            p.error("SOC grid requires at least two finite distinct points including 0.5")
    from pv_bess_gym.benchmark.tasks import load_protocol,make_task_env
    proto=load_protocol(ROOT/"configs/journal.yaml")
    signals=ROOT/proto["data"]["signals"]
    if not signals.is_dir() or not list(signals.glob("auction_prices_*.csv")) or not list(signals.glob("publication_times_*.csv")):
        raise RuntimeError("Original processed T1 data with publication sidecars required; no example_data fallback")
    env=make_task_env("T1-Nominal",protocol=proto,c_thr_eur_mwh=args.degradation_eur_mwh)
    bat=env.plant.battery
    if not np.isclose(bat.deg_eur_per_kwh_throughput,args.degradation_eur_mwh/1000):
        raise RuntimeError("Native degradation configuration mismatch")
    if (env.episode_len!=96 or not np.isclose(env.market.dt_h,.25) or env.options.settlement!="v2"
        or env.intraday_gate_steps!=4 or env.intraday_block_steps!=4):
        raise RuntimeError("Expected 96-slot native T1 v2 with hourly SIDC")
    if not bat.soc_min<=socs[0]<=socs[-1]<=bat.soc_max: p.error("SOC outside native limits")
    seeds=proto["episode"]["activation_seeds"][:args.seeds]
    if len(seeds)!=args.seeds: p.error("Not enough activation seeds")
    origins={s:[(dt.date.fromisoformat(d)+dt.timedelta(days=i)).isoformat() for i in range(args.origins_per_season)]
             for s,d in STARTS.items() if args.seasons is None or s in args.seasons} if args.seasonal else {"summer":[STARTS["summer"]]}
    windows={(s,o,h):select_window(env,o,h) for s,os in origins.items() for o in os for h in args.horizons}
    excluded={d for ds in windows.values() for d in ds}
    use_causal=any(t in CAUSAL_TEACHERS for t in args.teachers)
    # Native replay wrapper is shared across the teachers.
    sys.path.insert(0,str(ROOT/"experiment5_regime_aware"))
    from run_exp9_neutral import make_agent
    args.out.mkdir(parents=True,exist_ok=False)
    try: commit=subprocess.check_output(["git","rev-parse","HEAD"],cwd=ROOT,text=True).strip()
    except (OSError,subprocess.CalledProcessError): commit=None
    meta=dict(complete=False,commit=commit,task="T1-Nominal",origins=origins,
        horizons=args.horizons,soc_grid=socs,teachers=args.teachers,seeds=seeds,salvage=args.salvage,
        evaluation_mode="fixed_soc" if args.fixed_soc is not None else "opportunity_curve",
        inventory_scoring="native cash plus common salvage EUR/kWh times (terminal minus initial battery energy); not realized settlement",
        day_reset="each origin starts at requested SOC; carry only within multi-day horizon",
        delivery_epsilon_kwh=args.delivery_epsilon,solver_time_limit_s=args.time_limit,mip_gap=args.mip_gap,
        upper_bound_scope="solver bound for each teacher optimization only; strict delivery conditional; backed proxy not native upper bound",
        causal_salvage="ex-post scoring only; optional structural policy terminal rewards are separately configured",
        rt_tracking_modes=RT_TEACHERS, no_imbalance_reward_teachers=list(NO_REWARD_TEACHERS),
        degradation_eur_mwh=args.degradation_eur_mwh,
        degradation_policy="native settlement; added to existing original/D1 throughput regularizer; joint dispatch uses native coefficient",
        counterfactual_teacher=CF_TEACHER,counterfactual_tolerance_kwh=args.imbalance_tolerance_kwh,
        counterfactual_scope="nominal absolute imbalance minimization with no new trade; risk-economic second solve constrained by total and locked-prefix/target budgets; horizon import-feasibility guard; no calibrated scenario guarantee",
        downside_probability_weight_eur_mwh=args.downside_prob_weight,
        downside_severity_weight=args.downside_severity_weight,
        downside_information="training-only empirical DAM spread distribution by regime, weighted by causal forecast probabilities; not calibrated price CDF",
        original_benchmarks=list(ORIGINAL_BENCHMARKS),
        baseline_scoring="same initial SOC, activation seed, continuous SOC carry, native settlement and common ex-post salvage",
        causal_targets={"causal-joint":float(proto["episode"]["soc_init"]),
                        "causal-joint-aligned":"actual incoming SOC at each delivery-day start; held fixed within day"},
        d1_target="legacy target unless structural variant with optional terminal value",
        structural_parameters=dict(risk=args.mpc_risk,horizon_steps=args.mpc_horizon,
            d1_terminal_value=args.d1_terminal_value,midnight_value=args.midnight_value,
            terminal_penalty=args.mpc_terminal_penalty,
            backing="strict nominal net delivery on new SIDC block; reject trade on solve failure",
            buffer="directional proportional extra reserve buffer; sustain requirement unchanged"),
        carry="native final SOC only; daily commercial/activation/controller reset",
        information="offline oracle sees future outcomes; no oracle inputs used by causal policy",
        files={str(f.relative_to(ROOT)):file_hash(f) for f in sorted(signals.glob("*")) if f.is_file()},
        protocol_sha256=file_hash(ROOT/"configs/journal.yaml"),fit={})
    if use_causal: meta["workbook_sha256"]=file_hash(args.xlsx)
    write_json(args.out/"manifest.json",meta)
    rows=[]
    for season,os in origins.items():
        window_days=sorted({d for (s,o,h),ds in windows.items() if s==season for d in ds})
        factory=None
        if use_causal:
            from run_baseline_seasonal_audit import fit_for_block
            from features_stage2 import VintageFeatureSpace
            from run_exp8_joint import cache_day
            fs=VintageFeatureSpace(env,96,args.xlsx)
            clf,delta,value,fit_meta=fit_for_block(env,fs,proto,window_days,excluded)
            regime_trace={} if any(t in RISK_TEACHERS for t in args.teachers) else None
            caches={d:cache_day(fs,clf,delta,env,d,regime_trace=regime_trace) for d in window_days}
            downside_cache={}
            if regime_trace is not None:
                from imbalance_downside import fit_training_spreads, downside_statistics, directional_penalties
                from pv_bess_gym.benchmark.tasks import split_days
                train_set=set(fit_meta["train_dates"])
                train=[d for d in sorted(split_days(env,"train",proto)) if env.day_date(d) in train_set]
                if len(train)!=len(train_set):
                    raise RuntimeError("Downside training split mismatch")
                samples=fit_training_spreads(fs,train,env.day_start_index)
                fit_meta["downside_training_support"]=[len(s) for s in samples]
                for cache in caches.values():
                    for key,(dam,_) in cache.items():
                        probs=regime_trace[key]
                        stats=downside_statistics(dam[:len(probs)],probs,samples)
                        downside_cache[key]=(stats,directional_penalties(stats,args.mpc_risk,
                            args.downside_prob_weight,args.downside_severity_weight))
            meta["fit"][season]=fit_meta
            write_json(args.out/"manifest.json",meta)
            def factory(teacher, day, incoming_soc):
                if teacher in ORIGINAL_BENCHMARKS:
                    from pv_bess_gym import build_registered_algorithm
                    agent=build_registered_algorithm(teacher,env)
                    agent.config.throughput_penalty_eur_mwh+=args.degradation_eur_mwh
                    return agent
                target=causal_terminal_target(teacher,incoming_soc,proto["episode"]["soc_init"])
                if teacher in STRUCTURAL_TEACHERS:
                    from run_exp6_native import PilotAgent
                    agent=PilotAgent(env,fs,caches[day],[],"original",True,True,value,target,args.mpc_risk,
                        backed_trade=teacher in ("causal-joint-backed","causal-joint-both",*RT_TEACHERS),
                        horizon_steps=args.mpc_horizon,terminal_penalty=args.mpc_terminal_penalty,
                        midnight_value=args.midnight_value,rt_tracking=RT_TEACHERS.get(teacher,"off"),
                        imbalance_reward=teacher not in NO_REWARD_TEACHERS,
                        downside_cache=downside_cache if teacher in RISK_TEACHERS else None,
                        counterfactual=teacher==CF_TEACHER,imbalance_tolerance_kwh=args.imbalance_tolerance_kwh)
                    # Original D1 QP uses this regularizer; joint RT solve
                    # already includes the native degradation coefficient.
                    agent.config.throughput_penalty_eur_mwh+=args.degradation_eur_mwh
                    if teacher in ("causal-joint-buffer","causal-joint-both",*RT_TEACHERS):
                        agent.config.reserve_buffer_mode="proportional"
                    agent.config.terminal_energy_value_eur_per_kwh=args.d1_terminal_value
                    return agent
                agent=make_agent("original_joint",env,fs,caches[day],[],[],value,target)
                agent.config.throughput_penalty_eur_mwh+=args.degradation_eur_mwh
                return agent
        for o in os:
            for h in args.horizons:
                days=windows[season,o,h]
                for seed in seeds:
                    for teacher in args.teachers:
                        for salvage in args.salvage:
                            for soc in socs:
                                key=dict(season=season,origin=o,horizon_days=h,activation_seed=seed,teacher=teacher,salvage_eur_kwh=salvage)
                                folder=args.out/season/o/f"h{h}_seed{seed}_{teacher}_v{salvage:g}_soc{soc:g}"
                                agent_for=(lambda day, incoming_soc:factory(teacher,day,incoming_soc)) if teacher in CAUSAL_TEACHERS else None
                                r=one_point(env,days,seed,soc,teacher,salvage,folder,args,agent_for)
                                rows.append({**key,**r})
                                pd.DataFrame(rows).to_csv(args.out/"points.csv",index=False)
                                if args.fixed_soc is not None:
                                    print(f"{season} {o} {h}d {teacher} seed={seed} cash={r['native_cash_eur']:.2f} adjusted={r['native_inventory_adjusted_eur']:.2f} end_SOC={r['native_final_soc']:.3f} abs_imb_kWh={r['native_abs_imbalance_kwh']:.2f}",flush=True)
                                else:
                                    print(f"{season} {o} {h}d {teacher} seed={seed} SOC={soc:.2f} value={r['value_eur']:.2f} native={r['native_value_eur']:.2f}",flush=True)
    if args.fixed_soc is not None:
        fixed_soc_tables(rows,args.out)
        meta.update(complete=True,points=len(rows));write_json(args.out/"manifest.json",meta)
        return
    curves,slopes=curve_tables(rows)
    curves.to_csv(args.out/"curves.csv",index=False)
    slopes.to_csv(args.out/"marginal_values.csv",index=False)
    # Pool equally across evaluated origins for each seed and horizon.
    # This is descriptive only (the overlapping windows are not IID).
    grouped=curves.groupby(["horizon_days","activation_seed","teacher","salvage_eur_kwh","initial_soc"])
    grouped.agg(n_origins=("origin","size"), mean_value_eur=("value_eur","mean"),
                mean_relative_value_eur=("relative_value_eur","mean"),
                mean_native_cash_eur=("native_cash_eur","mean"),
                mean_native_inventory_adjusted_eur=("native_inventory_adjusted_eur","mean"),
                mean_native_final_soc=("native_final_soc","mean")).reset_index().to_csv(
                    args.out/"mean_curves.csv",index=False)
    slopes.groupby(["horizon_days","activation_seed","teacher","salvage_eur_kwh","soc_left","soc_right"]).agg(
        n_origins=("origin","size"),mean_marginal_eur_kwh=("marginal_eur_kwh","mean"),
        mean_native_marginal_eur_kwh=("native_marginal_eur_kwh","mean")).reset_index().to_csv(
            args.out/"mean_marginal_values.csv",index=False)
    if not args.no_plots: plots(curves,slopes,args.out)
    meta.update(complete=True,points=len(rows));write_json(args.out/"manifest.json",meta)


if __name__=="__main__":
    main()

