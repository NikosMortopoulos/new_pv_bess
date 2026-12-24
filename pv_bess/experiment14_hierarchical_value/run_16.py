"""Exp16A: closed-loop decision-focused calibration of Exp15E value models.

Tune three scalar gains using August rollouts; freeze, then confirm on September.
No Oct-Dec test data is read for tuning. Existing teacher guards are unchanged.
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
from pathlib import Path

import numpy as np
import pandas as pd

from run_15a import (ROOT, context_row, intraday_context, summarize_visible,
                     native_rollout, file_hash, write_json)
from pv_bess_gym.benchmark.tasks import load_protocol, make_task_env, split_days
from features_stage2 import VintageFeatureSpace
from run_baseline_seasonal_audit import fit_for_block
from run_exp8_joint import cache_day, d1_known_cash
from run_exp6_native import PilotAgent
from imbalance_downside import fit_training_spreads, downside_statistics, directional_penalties

from decision_calibration import load_models, predict, marginal, blend, inventory_adjusted_cash

NAMES = ("intraday", "midnight", "flex")


class CalibratedAgent(PilotAgent):
    def __init__(self, *args, day, gains, models, early_context, **kwargs):
        self.day = day
        self.gains = dict(zip(NAMES, gains))
        self.models = models
        self.early_context = early_context
        super().__init__(*args, **kwargs)
        self.linear_day_value = self.value
        self.linear_midnight_value = self.midnight_value

    def reset(self):
        super().reset()
        self.calibration_records = []

    def _d1_features(self, obs, plan):
        out = dict(initial_soc=float(obs["physical"][0]),
                   cap_up_kw=float(plan["cap_up"]), cap_down_kw=float(plan["cap_down"]))
        for name, val in (("pv", self._episode_forecast_pv_kw(obs)),
                          ("dam", self._episode_dam_prices(obs))):
            out.update(summarize_visible(val, "d1_"+name))
        for name, val in zip(("cup", "cdn"), self._episode_afrr_cap_prices(obs)):
            out.update(summarize_visible(val, "d1_"+name))
        schedule = np.asarray(plan["schedule"], float)
        out.update(summarize_visible(schedule, "schedule"))
        out.update({f"schedule_h{i:02d}": float(x.mean()) for i,x in enumerate(np.array_split(schedule,24))})
        return out

    def _build_d1_plan(self, obs):
        # The trained early48h model is available before D1 of the previous day.
        # Use its local slope at the fixed reference SOC as a terminal proxy.
        base = self.config.terminal_energy_value_eur_per_kwh
        a = self.gains["midnight"]
        if a and self.early_context is not None:
            v = marginal(self.models["midnight"], self.early_context, .5, self.battery_cfg.e_max_kwh)
            base = blend(base, v, a)
            self.config.terminal_energy_value_eur_per_kwh = base
            self.midnight_value = base
        self.calibration_records.append(dict(t=0, kind="midnight", value=base))
        if not self.gains["flex"]:
            return super()._build_d1_plan(obs)

        # Rerank only certified D1 plans, using the same feature schema as Exp15E.
        # The baseline candidate remains available. V2 excludes DAM and capacity.
        # Fixed terminal rate for all candidates avoids arbitrary salvage differences.
        original_fraction = self.config.reserve_max_fraction
        original_cap = self.reserve_power_cap_kw
        candidates = [
            ("reference", original_fraction, base),
            ("reserve25", .25, base),
            ("reserve40", .40, base),
        ]
        rows = []
        fallback = None
        try:
            for tag, frac, terminal in candidates:
                self.config.reserve_max_fraction = frac
                self.reserve_power_cap_kw = frac*self.battery_cfg.p_pcs_kw
                self.config.terminal_energy_value_eur_per_kwh = terminal
                self._d1_cache = None
                plan = super()._build_d1_plan(obs)
                state = (int(self.d1_fallback), self.d1_solver_status, self.d1_solver_retry)
                if tag == "reference":
                    fallback = (plan, state)
                if state[0]:
                    continue
                known = d1_known_cash(self, obs, plan)
                downstream = float(predict(self.models["flex"], self._d1_features(obs, plan))[0])
                # V2 predicts downstream cash only; inventory is valued through
                # candidate generation and the rollout-level common salvage.
                score = known + self.gains["flex"]*downstream
                rows.append((score, tag, plan, state, frac, known, downstream))
            if not rows:
                plan, state = fallback
                chosen = "fallback"
                frac = original_fraction
            else:
                _, chosen, plan, state, frac, _, _ = max(rows, key=lambda x:x[0])
            self.calibration_records.extend(dict(t=0, kind="d1_candidate", name=tag,
                score=score, known_cash=known, predicted_downstream=downstream, selected=tag==chosen)
                for score,tag,_,_,_,known,downstream in rows)
            self.d1_fallback, self.d1_solver_status, self.d1_solver_retry = state
            self.config.reserve_max_fraction = frac
            self.reserve_power_cap_kw = frac*self.battery_cfg.p_pcs_kw
            return plan
        finally:
            # Reset configured terminal coefficient; keep selected reserve limit
            # for the actual plan, and invalidate cached candidate problems.
            self.config.terminal_energy_value_eur_per_kwh = base
            self._d1_cache = None

    def act(self, obs):
        t = int(self.env.t)
        L = self.env.episode_len
        # The pretrained V3 is a gate-state model, not an already aligned
        # terminal-horizon model. Use a contemporaneous local marginal proxy
        # only within its trained time support. Never query a future gate.
        self.value = self.linear_day_value
        a = self.gains["intraday"]
        if a and t % 2 == 0 and 24 <= t <= 72 and t+self.horizon_steps < L:
            z = intraday_context(self.env, self.fs, self, obs, self.day, t)
            slope = marginal(self.models["intraday"], z, float(obs["physical"][0]),
                             self.battery_cfg.e_max_kwh)
            self.value = blend(self.linear_day_value, slope, a)
            self.calibration_records.append(dict(t=t, kind="intraday_proxy",
                                                  slope=slope, value=self.value))
        return super().act(obs)


def next_early_context(env, fs, day):
    # Exp15 early48h = next delivery start minus 48 hours, necessarily
    # earlier than the current delivery day. Require consecutive calendar day.
    try:
        now = dt.date.fromisoformat(str(env.day_date(day)))
        nxt = dt.date.fromisoformat(str(env.day_date(day+1)))
    except (IndexError, ValueError, KeyError):
        return None
    if nxt != now + dt.timedelta(days=1):
        return None
    return context_row(fs, env, day+1, "early48h")


def build_month(env, fs, proto, manifest, month):
    origins = [r for r in manifest["origins"] if r["month"] == month]
    days = sorted({d for r in origins for d in r["days"]})
    clf, delta, value, meta = fit_for_block(env, fs, proto, days, set(days))
    # Recreate Exp15E's causal forecasts exactly; never fit on validation.
    original = manifest["fit"][str(month)]
    for k in ("train_dates", "calibration_dates", "first_gate_cutoff"):
        if meta[k] != original[k]:
            raise RuntimeError(f"Forecast vintage mismatch for month {month}: {k}")
    np.testing.assert_allclose(meta["regime_spreads_eur_mwh"], original["regime_spreads_eur_mwh"], atol=1e-5)
    traces = {}
    caches = {d: cache_day(fs, clf, delta, env, d, regime_trace=traces) for d in days}
    train = [d for d in sorted(split_days(env,"train",proto)) if env.day_date(d) in set(meta["train_dates"])]
    samples = fit_training_spreads(fs,train,env.day_start_index)
    risk = {}
    for cache in caches.values():
        for key,(dam,_) in cache.items():
            probs = traces[key]
            stats = downside_statistics(dam[:len(probs)],probs,samples)
            risk[key] = (stats,directional_penalties(stats,25.,25.,1.))
    return origins, value, caches, risk


def feasibility_ok(r):
    # Recoverable solver failures are tracked, not grounds to discard a
    # valid realized rollout. Physical violations and unbacked plans are not.
    return (r["native_violation_kw_sum"] <= .001
            and r["native_shortfall_mwh"] <= .00001
            and r["native_planned_sidc_abs_imbalance_kwh"] <= .001
            and r["native_rt_priority_conflicts"] == 0
            and r["native_rt_actual_minus_min_abs_imbalance_kwh"] <= .001)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--models", type=Path, required=True, help="Extracted Exp15E output directory")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--xlsx", type=Path, default=ROOT/"data/manakidis/System_Imbalance_Forecasting_Sensitivity_Analysis_Data_2025.xlsx")
    p.add_argument("--grid", nargs="+", type=float, default=[0., .5, 1., 1.5])
    p.add_argument("--regularization", type=float, default=2., help="EUR/day penalty on deviation from pretrained gains=1")
    p.add_argument("--seeds", type=int, default=1)
    p.add_argument("--smoke", action="store_true", help="One August and one September origin; no statistical claim")
    args = p.parse_args()
    if not np.isfinite(args.grid).all() or min(args.grid)<0 or not {0.,1.}.issubset(args.grid) or args.seeds<1 or args.regularization<0:
        p.error("Grid must include 0 and 1; valid nonnegative gains and regularization required")
    if args.smoke: args.grid=[0.,1.]
    models, m = load_models(args.models)
    if m["teacher"] != "causal-joint-downside-risk" or not m["feasibility_recovery"] or not m["dense_origins"]:
        raise ValueError("This runner expects the Exp15E strong-cycling downside-risk teacher")
    proto_path = ROOT/"configs/journal.yaml"
    if file_hash(proto_path)!=m["protocol_sha256"] or file_hash(args.xlsx)!=m["workbook_sha256"]:
        raise RuntimeError("Dataset/protocol differs from Exp15E")
    proto = load_protocol(proto_path)
    seeds = proto["episode"]["activation_seeds"][:args.seeds]
    if len(seeds)!=args.seeds: p.error("Too many seeds")
    env = make_task_env("T1-Nominal",protocol=proto,c_thr_eur_mwh=m["degradation_eur_mwh"])
    fs = VintageFeatureSpace(env,96,args.xlsx)
    capacity = env.plant.battery.e_max_kwh
    common = m["seed_terminal_eur_kwh"]
    args.out.mkdir(parents=True,exist_ok=False)
    write_json(args.out/"manifest.json",dict(complete=False, source=m["commit"], gains=NAMES,
        tune_month=8, confirm_month=9, test_months_unused=[10,11,12],
        seeds=seeds, grid=args.grid, smoke=args.smoke, common_salvage=common,
        regularization=args.regularization, source_models={n:file_hash(args.models/n) for n in
        ("models.json","intraday_model.json","d1_model.json","manifest.json")}))
    bank = {month:build_month(env,fs,proto,m,month) for month in (8,9)}
    archive = pd.read_csv(args.models/"labels.csv")
    archive = archive[np.isclose(archive.initial_soc,.5)].set_index(["origin","activation_seed"])
    all_rows = []
    summaries = []
    memo = {}

    def evaluate(gains, month):
        gains = tuple(float(x) for x in gains)
        key = (month,gains)
        if key in memo: return memo[key]
        origins,value,caches,risk = bank[month]
        if args.smoke: origins=origins[:1]
        tag = "_".join(f"{n}{x:g}" for n,x in zip(NAMES,gains))
        results = []
        for r in origins:
            for seed in seeds:
                agents = []
                def agent_for(day, incoming):
                    a = CalibratedAgent(env,fs,caches[day],[],"original",True,True,value,.5,25.,
                         backed_trade=True,rt_tracking="all",imbalance_reward=False,downside_cache=risk,
                         midnight_value=common,feasibility_recovery=True,
                         cycling_penalty_eur_mwh=m["cycling_penalty_eur_mwh"],
                         day=day,gains=gains,models=models,early_context=next_early_context(env,fs,day) if gains[1] else None)
                    a.config.reserve_buffer_mode="proportional"
                    a.config.feasibility_recovery=True
                    a.config.terminal_energy_value_eur_per_kwh=common
                    a.config.throughput_penalty_eur_mwh+=m["degradation_eur_mwh"]
                    agents.append(a)
                    return a
                folder=args.out/"runs"/str(month)/tag/r["origin"]/f"seed{seed}"
                folder.mkdir(parents=True,exist_ok=False)
                result=native_rollout(env,r["days"],seed,.5,agent_for,folder)
                for i,a in enumerate(agents,1):
                    pd.DataFrame(a.calibration_records).to_csv(folder/f"calibration_{i}.csv",index=False)
                adjusted=inventory_adjusted_cash(result,.5,capacity,common)
                row=dict(month=month,origin=r["origin"],seed=seed,tag=tag,
                         **dict(zip(NAMES,gains)),days=len(r["days"]),adjusted_eur=adjusted,
                         feasible=feasibility_ok(result),**result)
                # Verify zero gains reproduces the saved teacher before tuning.
                if gains == (0.,0.,0.) and (r["origin"],seed) in archive.index:
                    ref = archive.loc[(r["origin"],seed)]
                    tolerances = {"native_cash_eur": .1, "native_final_soc": .001,
                                  "native_abs_imbalance_kwh": 1., "native_ac_throughput_kwh": 1.}
                    for col,tol in tolerances.items():
                        diff = float(result[col]-ref[col])
                        row["teacher_parity_delta_"+col] = diff
                        if abs(diff)>tol:
                            raise RuntimeError(f"Zero-gain teacher parity failed: {r['origin']} {col}: {diff}")
                results.append(row); all_rows.append(row)
                print(f"{month} {r['origin']} {tag} seed={seed} adjusted={adjusted:.2f} feasible={row['feasible']}",flush=True)
                pd.DataFrame(all_rows).to_csv(args.out/"rollouts.csv",index=False)
        df=pd.DataFrame(results); score=float((df.adjusted_eur/df.days).mean())
        regularized=score-args.regularization*sum((x-1.)**2 for x in gains)
        safe=bool(df.feasible.all())
        summary=dict(month=month,tag=tag,**dict(zip(NAMES,gains)),n=len(df),
                     adjusted_eur_day=score,regularized_eur_day=regularized,feasible=safe)
        for col in ("native_cash_eur","native_ac_throughput_kwh","native_abs_imbalance_kwh",
                    "native_curtailed_kwh","native_solve_failures","native_dispatch_failures",
                    "native_planned_sidc_abs_imbalance_kwh","native_rt_actual_minus_min_abs_imbalance_kwh"):
            summary[col+"_day"]=float((df[col]/df.days).mean())
        summaries.append(summary)
        pd.DataFrame(summaries).to_csv(args.out/"summary.csv",index=False)
        memo[key]=summary
        return summary

    teacher=(0.,0.,0.)
    pretrained=(1.,1.,1.)
    evaluate(teacher,8)
    evaluate(pretrained,8)
    # Independent first-stage ablations; then a single coordinate sweep from
    # pretrained. All selection is restricted to August.
    for i in range(3):
        q=list(teacher); q[i]=1.
        evaluate(q,8)
    current=pretrained
    def objective(q):
        r=evaluate(q,8)
        return r["regularized_eur_day"] if r["feasible"] else -np.inf
    for i in range(3):
        candidates=[]
        for x in sorted(set(args.grid)):
            q=list(current); q[i]=x; candidates.append(tuple(q))
        current=max([current,*candidates],key=objective)
    eligible=[q for (month,q),r in memo.items() if month==8 and r["feasible"]]
    if not eligible:
        raise RuntimeError("No feasible development configuration")
    best=max(eligible,key=objective)
    write_json(args.out/"frozen_gains.json",dict(gains=dict(zip(NAMES,best)),
        selected_on="August",score=evaluate(best,8)))
    for q in dict.fromkeys((teacher,pretrained,best)):
        evaluate(q,9)
    manifest=json.loads((args.out/"manifest.json").read_text(encoding="utf-8"))
    manifest.update(complete=True,selected_gains=dict(zip(NAMES,best)))
    write_json(args.out/"manifest.json",manifest)
    print(pd.DataFrame(summaries).to_string(index=False),flush=True)


if __name__=="__main__":
    main()
