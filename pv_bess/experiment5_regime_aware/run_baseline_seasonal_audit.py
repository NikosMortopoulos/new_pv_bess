"""Six original controllers; four independent 3-day blocks, SOC carried within each.

Run from pv_bess: python experiment5_regime_aware/run_baseline_seasonal_audit.py
"""
from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd

from pv_bess_gym.benchmark.tasks import make_task_env, load_protocol, split_days
from pv_bess_gym.benchmark.episodes import run_episode
from features_stage2 import VintageFeatureSpace
from run_stage3_skill import eligible_days
from run_mpc_horizons import fit_lookahead_regime
from run_exp8_joint import BASELINES, cache_day
from run_exp9_neutral import MeteredEpisode, make_agent
from baseline_trace import Trace, TracedAgent, plain

ROOT = Path(__file__).resolve().parents[1]
CONTROLLERS = (*BASELINES, "original_joint")
# Fixed dates selected on calendar grounds, not performance. Meteorological seasons.
# Autumn is September rather than the journal's locked October–December test.
STARTS = dict(winter="2025-02-20", spring="2025-05-15",
              summer="2025-08-01", autumn="2025-09-15")
MONTHS = dict(winter={12, 1, 2}, spring={3, 4, 5}, summer={6, 7, 8}, autumn={9, 10, 11})


def select_blocks(env, starts):
    lookup = {env.day_date(i): i for i in range(env.num_days)}
    result = {}
    seen = set()
    for season, start in starts.items():
        first = dt.date.fromisoformat(start)
        dates = [first + dt.timedelta(days=k) for k in range(3)]
        if any(d.month not in MONTHS[season] for d in dates):
            raise ValueError(f"{season}: all 3 days must be in the requested season")
        if any(d.isoformat() >= "2025-10-01" for d in dates):
            raise ValueError("Final-test period locked; choose a pre-October diagnostic block")
        if any(d.isoformat() not in lookup for d in dates):
            raise ValueError(f"{season}: missing/incomplete/DST day in {dates}; choose another block")
        indices = [lookup[d.isoformat()] for d in dates]
        if seen.intersection(indices):
            raise ValueError("Overlapping seasonal blocks")
        seen.update(indices)
        positions = [env.day_start_index(i) for i in indices]
        if np.any(np.diff(positions) != 96):
            raise ValueError(f"{season}: noncontiguous quarter-hour rows")
        result[season] = indices
    return result


def fit_for_block(env, fs, proto, days, excluded):
    """Same model estimator as Exp11, trained before the block starts.

    Use the last 14 eligible training dates as calibration on early blocks;
    for August/September use the same earlier-month/July split as Exp11.
    Exclude all audit dates; hold model fixed across each 3-day sequence.
    """
    start = env.day_start_index
    cutoff = fs.decision_time(start(days[0]), 0)
    pool = [d for d in sorted(split_days(env, "train", proto)) if d not in excluded]
    available = eligible_days(fs, pool, start, cutoff, 120)
    if env.day_date(days[0]) >= "2025-08-01":
        cal = [d for d in available if env._ts[start(d)].month == 7]
        earlier = [d for d in available if env._ts[start(d)].month < 7]
    else:
        cal = available[-14:]
        earlier = available[:-14]
    if not cal:
        raise RuntimeError("No causal calibration days")
    train = eligible_days(fs, earlier, start, fs.decision_time(start(cal[0]), 0), 14*1440)
    if len(train) < 7 or len(cal) < 7:
        raise RuntimeError(f"Too little causal model support: train={len(train)}, cal={len(cal)}")
    clf, delta = fit_lookahead_regime(fs, train, cal, start)
    ix = np.concatenate([np.arange(start(d), start(d)+fs.L) for d in train])
    bat, grid = env.plant.battery, env.plant.grid
    value = float(np.nanmedian(fs.dam[ix])*bat.eta_nom*(1-grid.loss_frac)/1000)
    if not np.isfinite(value):
        raise RuntimeError("Nonfinite terminal energy value")
    meta = dict(train_dates=[env.day_date(d) for d in train],
                calibration_dates=[env.day_date(d) for d in cal],
                first_gate_cutoff=str(cutoff), regime_spreads_eur_mwh=delta.tolist(),
                terminal_value_eur_kwh=value)
    return clf, delta, value, meta


def same_trajectory(a, b):
    """Ignore timing metrics only. Compare all recorded scalar outcomes."""
    p, q = pd.DataFrame(a), pd.DataFrame(b)
    if not p.columns.equals(q.columns) or len(p) != len(q):
        raise AssertionError("Trace parity: differing schema or interval count")
    for col in p:
        if pd.api.types.is_numeric_dtype(p[col]) and not pd.api.types.is_bool_dtype(p[col]):
            np.testing.assert_allclose(p[col], q[col], rtol=1e-7, atol=1e-5, equal_nan=True,
                                       err_msg=f"Trace parity: {col}")
        elif not p[col].equals(q[col]):
            raise AssertionError(f"Trace parity: {col}")


class ActionRecorder:
    def __init__(self, agent):
        self.agent, self.actions = agent, []
    def reset(self):
        return self.agent.reset()
    def act(self, obs):
        action = self.agent.act(obs)
        self.actions.append(plain(action))
        return action


def same_actions(a,b):
    if len(a)!=len(b):
        raise AssertionError("Unequal action counts")
    for t,(x,y) in enumerate(zip(a,b)):
        if x.keys()!=y.keys():
            raise AssertionError(f"Different action keys at {t}")
        for key in x:
            np.testing.assert_allclose(x[key],y[key],atol=1e-5,rtol=1e-7,
                                       err_msg=f"Action mismatch: {t}, {key}")


def run_day(env, name, fs, cache, value, target_soc, initial_soc, day, seed, folder,
            verify=False):
    # The original_joint factory does not use either historical library when
    # planner='original'; its online imbalance cache is required.
    def agent_factory():
        return make_agent(name, env, fs, cache, [], [], value, target_soc)

    agent = agent_factory()
    monitored = MeteredEpisode(env, True)
    with Trace(folder, agent, env) as trace:
        result = run_episode(monitored, TracedAgent(agent, trace), day, seed, initial_soc)
        result["recorded_solves"] = trace.solves
    records = monitored.records
    if len(records) != 96:
        raise AssertionError("Not exactly 96 executed steps")
    if result["recorded_solves"] < 1:
        raise AssertionError("No successful optimization calls traced")
    result.update(monitored.totals)
    if verify:
        check = MeteredEpisode(env, True)
        untraced = ActionRecorder(agent_factory())
        replay = run_episode(check, untraced, day, seed, initial_soc)
        same_actions(trace.actions, untraced.actions)
        same_trajectory(records, check.records)
        np.testing.assert_allclose(result["profit_eur"], replay["profit_eur"], atol=1e-5, rtol=1e-7)
        np.testing.assert_allclose(result["final_soc"], replay["final_soc"], atol=1e-7, rtol=0)
        result["trace_parity"] = True
    else:
        result["trace_parity"] = None
    result.update(initial_soc=initial_soc, controller=name,
                  inventory_adjusted_eur=result["profit_eur"]+value*env.plant.battery.e_max_kwh*
                  (result["final_soc"]-initial_soc))
    for k in ("solve_failures","id_failures","guard_interventions","guard_infeasible","fallback_steps"):
        if hasattr(agent,k):
            result[k] = getattr(agent,k)
    pd.DataFrame(records).to_csv(folder/"executed_steps.csv", index=False)
    (folder/"daily_metrics.json").write_text(json.dumps(plain(result), indent=2, allow_nan=False),
                                             encoding="utf-8")
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for season, date in STARTS.items():
        p.add_argument("--"+season, default=date, help="first of three consecutive delivery dates")
    p.add_argument("--seeds",type=int,default=1,help="first N original activation seeds")
    p.add_argument("--smoke",action="store_true",help="one summer day, all six controllers")
    p.add_argument("--verify-all",action="store_true",help="replay all episodes untraced (default first day of each block)")
    p.add_argument("--xlsx",type=Path,default=ROOT/"data/manakidis/System_Imbalance_Forecasting_Sensitivity_Analysis_Data_2025.xlsx")
    p.add_argument("--out",type=Path,default=None)
    args=p.parse_args()
    proto=load_protocol(ROOT/"configs/journal.yaml")
    env=make_task_env("T1-Nominal",protocol=proto)
    if (env.episode_len!=96 or not np.isclose(env.market.dt_h,.25) or env.intraday_gate_steps!=4
        or env.intraday_block_steps!=4 or env.options.settlement!="v2"):
        raise RuntimeError("Requires original T1 96-slot hourly SIDC v2 protocol")
    seeds=proto["episode"]["activation_seeds"][:args.seeds]
    if args.seeds<1 or len(seeds)!=args.seeds:
        p.error("Invalid number of seeds")
    starts={s:getattr(args,s) for s in STARTS}
    all_blocks=select_blocks(env,starts)
    excluded={d for days in all_blocks.values() for d in days}
    blocks={"summer":all_blocks["summer"][:1]} if args.smoke else all_blocks
    fs=VintageFeatureSpace(env,env.episode_len,args.xlsx)
    target_soc=float(proto["episode"]["soc_init"])
    out=args.out or ROOT/"outputs"/("baseline_seasonal_"+dt.datetime.now().strftime("%Y%m%d_%H%M%S"))
    out.mkdir(parents=True,exist_ok=False)
    try:
        commit=subprocess.check_output(["git","rev-parse","HEAD"],cwd=ROOT,text=True).strip()
    except (OSError,subprocess.CalledProcessError):
        commit=None
    meta=dict(commit=commit, task="T1-Nominal", controllers=CONTROLLERS, seeds=seeds,
              block_initial_soc=target_soc, terminal_target_soc_joint=target_soc,
              blocks={s:[env.day_date(d) for d in ds] for s,ds in blocks.items()},
              workbook=str(args.xlsx), workbook_sha256=hashlib.sha256(args.xlsx.read_bytes()).hexdigest(),
              protocol_sha256=hashlib.sha256((ROOT/"configs/journal.yaml").read_bytes()).hexdigest(),
              carried_state="SOC only; daily controller, activation and market reset",
              fit={}, complete=False)
    manifest=out/"manifest.json"
    def save_meta():
        manifest.write_text(json.dumps(plain(meta),indent=2,allow_nan=False),encoding="utf-8")
    save_meta()
    rows=[]
    for season,days in blocks.items():
        print(f"Fitting causal forecast for {season}: {[env.day_date(d) for d in days]}",flush=True)
        clf,delta,value,fit_meta=fit_for_block(env,fs,proto,days,excluded)
        meta["fit"][season]=fit_meta
        save_meta()
        caches={}
        for d in days:
            regime={}
            caches[d]=cache_day(fs,clf,delta,env,d,regime)
            forecast_dir=out/season/env.day_date(d)
            forecast_dir.mkdir(parents=True,exist_ok=True)
            np.savez_compressed(forecast_dir/"joint_forecasts.npz",
                **{f"gate_{t}_{kind}": val for (start,t),(dam,spread) in caches[d].items()
                   for kind,val in (("dam",dam),("spread",spread),("probabilities",regime[(start,t)]))})
        for seed in seeds:
            for name in CONTROLLERS:
                soc=target_soc
                for index,day in enumerate(days):
                    folder=out/season/env.day_date(day)/f"{name}_seed{seed}"
                    folder.mkdir(parents=True,exist_ok=True)
                    r=run_day(env,name,fs,caches[day],value,target_soc,soc,day,seed,folder,
                              verify=args.verify_all or index==0)
                    r.update(season=season,day_in_block=index+1)
                    if index:
                        previous=rows[-1]
                        if previous["controller"]!=name or previous["activation_seed"]!=seed:
                            raise AssertionError("Unexpected carryover key")
                        np.testing.assert_allclose(r["initial_soc"],previous["final_soc"],atol=1e-12,rtol=0)
                    rows.append(r); soc=float(r["final_soc"])
                    pd.DataFrame(rows).to_csv(out/"daily_metrics.csv",index=False)
                    print(f"{season} {r['date']} seed={seed} {name:20s} EUR={r['profit_eur']:.2f} SOC={r['initial_soc']:.4f}->{soc:.4f}",flush=True)
    daily=pd.DataFrame(rows)
    metrics=["profit_eur","inventory_adjusted_eur","dam_eur","id_eur","imbalance_eur",
             "afrr_capacity_eur","afrr_activation_eur","penalties_eur","degradation_eur",
             "absolute_imbalance_kwh","curtailed_kwh","shortfall_mwh","throughput_kwh"]
    agg={k:(k,"sum") for k in metrics}
    agg.update(initial_soc=("initial_soc","first"),final_soc=("final_soc","last"),
               completed_days=("day","count"))
    summary=daily.groupby(["season","activation_seed","controller"],sort=False).agg(**agg).reset_index()
    expected=1 if args.smoke else 3
    if not (summary.completed_days==expected).all():
        raise AssertionError("Incomplete block")
    summary.to_csv(out/"block_metrics.csv",index=False)
    totals=summary.groupby(["activation_seed","controller"],sort=False)[metrics].sum().reset_index()
    totals.to_csv(out/"total_metrics.csv",index=False)
    meta["complete"]=True
    save_meta()
    print(f"Saved {out}",flush=True)


if __name__=="__main__":
    main()
