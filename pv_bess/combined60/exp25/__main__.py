"""Experiment 25: nominal D-1 flexibility audit + backed SIDC A/B replay.

Run from pv_bess: python -m combined60.exp25 --data outputs/exp20_values
    --out outputs/exp25_smoke --smoke --reference outputs/exp23_dev/daily.csv

All operational solves use the frozen Combined-60 controller. The additional
D-1 LP solves are offline diagnostics, performed after each native day.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import shutil
import time

import numpy as np
import pandas as pd

VARIANTS = ("teacher", "backed")
TERMINAL_TOL_KWH = .01
ROOT = Path(__file__).resolve().parents[2]


def block_matrix(n, blocks):
    """Map one independent constant kW adjustment per nonoverlapping block."""
    mask = np.zeros((n, len(blocks)), float)
    for i, (start, stop) in enumerate(blocks):
        if not 0 <= start < stop <= n or np.any(mask[start:stop]):
            raise ValueError(f"Bad or overlapping delivery block: {(start, stop)}")
        mask[start:stop, i] = 1.
    return mask


def eligible_blocks(trace, n):
    """Native gate targets, not a guessed trading calendar."""
    rows = trace.loc[trace.intraday_due.astype(bool),
                     ["intraday_target_start", "intraday_target_stop"]]
    result = sorted({(int(a), int(b)) for a, b in rows.itertuples(index=False, name=None)
                     if pd.notna(a) and pd.notna(b) and 0 <= a < b <= n})
    block_matrix(n, result)
    return result


def observe_d1(agent):
    """Observe the original D-1 call without modifying its return value."""
    original = agent._build_d1_plan
    snapshots = []

    def capture(obs):
        plan = original(obs)
        row = dict(schedule=np.asarray(plan["schedule"], float).copy(),
                   pv=np.asarray(agent._d1_pv_kw, float).copy(),
                   cap_up=float(plan["cap_up"]), cap_down=float(plan["cap_down"]),
                   fallback=bool(getattr(agent, "d1_fallback", 0)))
        if not row["fallback"]:
            _, problem, h = agent._d1_cache
            row.update(problem=problem, handles=h,
                       raw_schedule=np.asarray(h["schedule"].value, float).copy(),
                       energy=np.asarray(h["energy"].value, float).copy(),
                       p_dis=np.asarray(h["p_dis"].value, float).copy(),
                       p_ch=np.asarray(h["p_ch"].value, float).copy(),
                       dam=np.asarray(h["dam"].value, float).copy())
        snapshots.append(row)
        return plan

    agent._build_d1_plan = capture
    return snapshots


def nominal_flex(snapshot, blocks, dt, action_lower, action_upper):
    """Reoptimize original nominal D-1 model with fixed reserves and terminal floor.

    Isolated extrema retain all other DAM positions. The joint export maximum
    permits nonnegative increases in all eligible blocks at once. These are
    nominal LP diagnostics, not native feasibility certificates or expected profit.
    The D-1 model cannot import commercially, even though actual SIDC can.
    """
    import cvxpy as cp

    h = snapshot["handles"]
    baseline = snapshot["raw_schedule"]
    n = len(baseline)
    mask = block_matrix(n, blocks)
    durations = dt * mask.sum(axis=0)
    k = len(blocks)
    if not k:
        raise ValueError("No valid SIDC delivery targets")
    y = cp.Variable(k)
    lower = cp.Parameter(k)
    upper = cp.Parameter(k)
    weights = cp.Parameter(k)
    cons = list(snapshot["problem"].constraints) + [
        h["schedule"] == baseline + mask @ y,
        h["cap_up"] == snapshot["cap_up"],
        h["cap_down"] == snapshot["cap_down"],
        h["energy"][-1] >= snapshot["energy"][-1] - TERMINAL_TOL_KWH,
        y >= lower, y <= upper,
    ]
    problem = cp.Problem(cp.Maximize(weights @ y), cons)

    def solve(lo, hi, w):
        lower.value = lo
        upper.value = hi
        weights.value = w
        try:
            problem.solve(solver="HIGHS", warm_start=True)
            status = str(problem.status)
            if problem.status != cp.OPTIMAL or y.value is None:
                return None, status
            if any(not np.all(np.isfinite(c.violation())) or
                   np.max(np.asarray(c.violation())) > 2e-4 for c in cons):
                return None, "constraint_violation"
            return np.asarray(y.value, float).copy(), status
        except (cp.error.SolverError, ValueError, RuntimeError) as err:
            return None, f"{type(err).__name__}: {err}"

    result = []
    zeros = np.zeros(k)
    # First check whether the original profile can be reproduced with y=0.
    base, base_status = solve(zeros, zeros, zeros)
    summary = dict(flex_baseline_status=base_status,
                   flex_joint_export_status="not_run",
                   flex_joint_export_kwh=np.nan,
                   flex_isolated_export_sum_kwh=np.nan,
                   flex_isolated_buyback_sum_kwh=np.nan)
    if base is None:
        return pd.DataFrame(), summary

    for i, ((start, stop), duration) in enumerate(zip(blocks, durations)):
        hi, lo, w = zeros.copy(), zeros.copy(), zeros.copy()
        hi[i], lo[i], w[i] = max(0., action_upper), min(0., action_lower), duration
        sell, sell_status = solve(zeros, hi, w)
        buy, buy_status = solve(lo, zeros, -w)
        result.append(dict(delivery_start=start, delivery_stop=stop,
                           duration_h=duration,
                           isolated_export_status=sell_status,
                           isolated_buyback_status=buy_status,
                           isolated_export_kw=max(0., sell[i]) if sell is not None else np.nan,
                           isolated_buyback_kw=max(0., -buy[i]) if buy is not None else np.nan))
    joint, status = solve(zeros, np.full(k, max(0., action_upper)), durations)
    data = pd.DataFrame(result)
    data["isolated_export_kwh"] = data.isolated_export_kw * data.duration_h
    data["isolated_buyback_kwh"] = data.isolated_buyback_kw * data.duration_h
    data["joint_export_kw"] = np.maximum(0., joint) if joint is not None else np.nan
    data["joint_export_kwh"] = data.joint_export_kw * data.duration_h
    summary.update(flex_joint_export_status=status,
                   flex_joint_export_kwh=float(data.joint_export_kwh.sum(min_count=k)),
                   flex_isolated_export_sum_kwh=float(data.isolated_export_kwh.sum(min_count=k)),
                   flex_isolated_buyback_sum_kwh=float(data.isolated_buyback_kwh.sum(min_count=k)))
    return data, summary


def summarize_trades(trace, audits, dt):
    """Actual executed hour adjustments and target-hour forecast evidence."""
    records = []
    for start, stop in eligible_blocks(trace, len(trace)):
        rows = trace.loc[(trace.t >= start) & (trace.t < stop)]
        a = audits.loc[(audits.delivery_start == start) &
                       (audits.delivery_stop == stop)] if len(audits) else audits
        row = dict(delivery_start=start, delivery_stop=stop,
                   actual_id_sell_kwh=float(rows.id_adjustment_kw.clip(lower=0).sum()*dt),
                   actual_id_buy_kwh=float(-rows.id_adjustment_kw.clip(upper=0).sum()*dt),
                   actual_target_imbalance_kwh=float(rows.absolute_imbalance_kwh.sum()),
                   actual_id_cash_eur=float(rows.id_eur.sum()),
                   audit_available=len(a) == 1)
        if len(a) == 1:
            for field in ("gate_t", "adjustment_kw", "planned_target_imbalance_kwh",
                          "reference_status", "reference_target_imbalance_kwh", "target_delta_kwh",
                          "objective_gain_eur", "terminal_energy_delta_kwh"):
                if field in a:
                    row[field] = a.iloc[0][field]
        records.append(row)
    return pd.DataFrame(records)


def run_day(env, fs, bank, day, seed, soc, folder, variant):
    from combined60.benchmark import native_rollout
    from combined60.controller import make_controller, TAIL

    cache, probs, policy, value = bank.day(day)
    agents, captures = [], []

    def factory(d, incoming):
        agent = make_controller(env, fs, cache, probs, policy, value, audit=True)
        agent.backed_trade = variant == "backed"
        agents.append(agent)
        captures.append(observe_d1(agent))
        return agent

    if folder.exists():
        shutil.rmtree(folder)
    folder.mkdir(parents=True)
    r = native_rollout(env, [day], seed, float(soc), factory, folder)
    trace = pd.read_csv(folder/"native_steps_1.csv")
    agent = agents[0]
    audits = pd.DataFrame(agent.sidc_speculation_records)
    if len(audits):
        audits.to_csv(folder/"speculation.csv", index=False)
    if len(captures) != 1 or len(captures[0]) != 1:
        raise RuntimeError("Expected exactly one observed D-1 plan")
    snap = captures[0][0]
    dt = float(env.market.dt_h)
    d1 = pd.DataFrame(dict(t=np.arange(len(snap["schedule"])),
                           dam_commitment_kw=snap["schedule"], pv_forecast_kw=snap["pv"]))
    if not snap["fallback"]:
        d1["dam_price_input_eur_mwh"] = snap["dam"]
        d1["planned_battery_discharge_kw"] = snap["p_dis"]
        d1["planned_battery_charge_kw"] = snap["p_ch"]
        d1["planned_energy_start_kwh"] = snap["energy"][:-1]
        d1["planned_energy_end_kwh"] = snap["energy"][1:]
    d1.to_csv(folder/"d1_plan.csv", index=False)

    blocks = eligible_blocks(trace, len(d1))
    trades = summarize_trades(trace, audits, dt)
    flex_summary = dict(flex_baseline_status="d1_fallback", flex_joint_export_status="not_run",
                        flex_joint_export_kwh=np.nan, flex_isolated_export_sum_kwh=np.nan,
                        flex_isolated_buyback_sum_kwh=np.nan)
    if not snap["fallback"]:
        space = agent.action_space["intraday"]
        flex, flex_summary = nominal_flex(snap, blocks, dt, float(space.low[0]), float(space.high[0]))
        if len(flex):
            trades = trades.merge(flex, on=["delivery_start", "delivery_stop"], how="left", validate="one_to_one")
    trades.to_csv(folder/"gate_flexibility.csv", index=False)

    flags = net = 0
    for a in audits.to_dict("records"):
        prof = a["forecast_settlement_trade_delta_eur"] > 1e-6 and a["fixed_delivery_added_imbalance_kwh"] > .001
        flags += int(prof and a.get("target_delta_kwh", 0.) > .001)
        net += int(prof and a["planned_target_imbalance_kwh"]-a["fixed_delivery_no_trade_imbalance_kwh"] > .001)
    positive = float(trace.imbalance_eur.clip(lower=0).sum())
    adjusted = r["native_cash_eur"] + TAIL*env.plant.battery.e_max_kwh*(r["native_final_soc"]-soc)
    return dict(**r, **flex_summary, date=str(env.day_date(day)), initial_soc=float(soc),
                variant=variant, action=0, adjusted_eur=float(adjusted),
                adjusted_excl_positive_eur=float(adjusted-positive),
                positive_imbalance_cash_eur=positive,
                negative_imbalance_cash_eur=float(-trace.imbalance_eur.clip(upper=0).sum()),
                committed_up_kw=float(trace.d1_cap_up_kw.iloc[0]),
                committed_down_kw=float(trace.d1_cap_down_kw.iloc[0]),
                audit_gates=len(audits), audit_ref_flags=flags, audit_net_flags=net,
                audit_reference_failures=sum(a["reference_status"]!="ok" for a in audits.to_dict("records")),
                id_sell_kwh=float(trace.id_sell_kwh.sum()), id_buy_kwh=float(trace.id_buy_kwh.sum()),
                d1_terminal_energy_kwh=float(snap["energy"][-1]) if not snap["fallback"] else np.nan,
                d1_export_kwh=float(snap["schedule"].sum()*dt))


def report(rows, out, complete):
    from combined60.benchmark import write
    d = pd.DataFrame(rows)
    d.to_csv(out/"daily.csv", index=False)
    summary_rows = []
    for variant, g in d.groupby("variant"):
        summary_rows.append(dict(variant=variant, days=len(g),
             adjusted_eur_day=g.adjusted_eur.mean(),
             adjusted_excl_positive_eur_day=g.adjusted_excl_positive_eur.mean(),
             cash_eur_day=g.native_cash_eur.mean(),
             abs_imbalance_kwh_day=g.native_abs_imbalance_kwh.mean(),
             ac_throughput_kwh_day=g.native_ac_throughput_kwh.mean(),
             curtailed_kwh_day=g.native_curtailed_kwh.mean(),
             id_sell_kwh_day=g.id_sell_kwh.mean(), id_buy_kwh_day=g.id_buy_kwh.mean(),
             joint_nominal_extra_export_kwh_day=g.flex_joint_export_kwh.mean(),
             flex_joint_success_days=int(g.flex_joint_export_kwh.notna().sum()),
             shortfall_mwh=g.native_shortfall_mwh.sum(), violations_kw=g.native_violation_kw_sum.sum(),
             failures=g.native_solve_failures.sum(), backed_rejections=g.native_sidc_rejected.sum(),
             audit_ref_flags=g.audit_ref_flags.sum(), audit_net_flags=g.audit_net_flags.sum(),
             audit_reference_failures=g.audit_reference_failures.sum()))
    summary = pd.DataFrame(summary_rows)
    summary.to_csv(out/"summary.csv", index=False)
    keys = ["origin", "seed"]
    metric = ["adjusted_eur", "adjusted_excl_positive_eur", "native_abs_imbalance_kwh",
              "native_ac_throughput_kwh", "native_curtailed_kwh", "native_shortfall_mwh",
              "native_violation_kw_sum", "id_sell_kwh", "id_buy_kwh"]
    pair = d.groupby(keys+["variant"])[metric].sum().unstack("variant")
    delta = pair.xs("backed", axis=1, level="variant")-pair.xs("teacher", axis=1, level="variant")
    delta.add_suffix("_delta_backed_minus_teacher").to_csv(out/"paired_block_delta.csv")
    print(summary.round(3).to_string(index=False), flush=True)
    write(out/"summary.json", dict(complete=complete, variants=summary.to_dict("records"),
                                  paired_blocks=len(delta),
                                  note="Flexibility extrema are nominal offline LP counterfactuals, not deployable profit."))


def main():
    from combined60.benchmark import blocks, compare_reference, file_hash, read, write
    from combined60.controller import CONTROLLER_NAME, NATIVE_DEGRADATION_EUR_MWH
    from combined60.forecasting import Bank
    from combined60.forecast_features import VintageFeatureSpace
    from pv_bess_gym.benchmark.tasks import load_protocol, make_task_env

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--xlsx", type=Path, default=ROOT/"data/manakidis/System_Imbalance_Forecasting_Sensitivity_Analysis_Data_2025.xlsx")
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--resume", action="store_true")
    p.add_argument("--max-blocks", type=int, default=0)
    p.add_argument("--reference", type=Path)
    p.add_argument("--activation-seeds", type=int, nargs="+")
    args = p.parse_args()
    if args.max_blocks < 0:
        p.error("Invalid max blocks")
    m = read(args.data/"manifest.json")
    if not m.get("complete") or m["settings"]["teacher"] != CONTROLLER_NAME or m["settings"].get("teacher_model") is not None:
        p.error("Use original completed Exp20 dataset without a learned teacher")
    proto = ROOT/"configs/journal.yaml"
    if file_hash(proto) != m["settings"]["protocol_sha256"] or file_hash(args.xlsx) != m["settings"]["workbook_sha256"]:
        raise RuntimeError("Workbook/protocol differs from original Combined-60 bank")
    env = make_task_env("T1-Nominal", protocol=load_protocol(proto), c_thr_eur_mwh=NATIVE_DEGRADATION_EUR_MWH)
    if env.episode_len != 96 or not np.isclose(env.market.dt_h, .25) or env.options.settlement != "v2":
        raise RuntimeError("Native parity required")
    fs = VintageFeatureSpace(env, 96, args.xlsx)
    bank = Bank(env, fs, m)
    bb = blocks(m, "development")
    if args.smoke:
        bb = bb[:1]
    seeds = args.activation_seeds or [int(m["settings"]["seeds"][0])]
    if not bb or len(seeds) != len(set(seeds)):
        raise ValueError("No blocks or duplicate seeds")
    jobs = [dict(block=b, seed=s) for b in bb for s in seeds]
    dates = {r["day"]:r["date"] for r in m["settings"]["rows"]}
    for j in jobs:
        for day in j["block"]["days"]:
            if str(env.day_date(day)) != dates[day]:
                raise RuntimeError("Calendar mismatch")
        if np.any(np.diff([env.day_start_index(day) for day in j["block"]["days"]]) != env.episode_len):
            raise RuntimeError("Nonconsecutive data in block")
    files = sorted(Path(__file__).resolve().parents[1].glob("*.py"))+[Path(__file__).resolve()]
    settings = dict(plan=jobs, smoke=args.smoke, variants=list(VARIANTS),
                    manifest_sha256=file_hash(args.data/"manifest.json"),
                    source_hashes={str(f.relative_to(ROOT)):file_hash(f) for f in files},
                    reference_sha256=file_hash(args.reference) if args.reference else None)
    ck = args.out/"checkpoint.json"
    if args.resume:
        saved = read(ck)
        if saved["settings"] != settings:
            raise RuntimeError("Resume configuration differs")
        start, rows = saved["completed"], saved["rows"]
    else:
        args.out.mkdir(parents=True, exist_ok=False)
        start, rows = 0, []
        write(ck, dict(settings=settings, completed=0, rows=[]))
    completed = start
    began = time.monotonic()
    print(f"Experiment 25: {len(jobs)} matched two-day blocks, {len(jobs)*4} native rollout days", flush=True)
    for i in range(start, len(jobs)):
        if args.max_blocks and i-start >= args.max_blocks:
            break
        j = jobs[i]
        rr = []
        for variant in VARIANTS:
            soc = .5
            for step, day in enumerate(j["block"]["days"]):
                folder = args.out/"runs"/f"{i:04d}_{variant}"/f"day{step+1}"
                r = run_day(env, fs, bank, day, j["seed"], soc, folder, variant)
                soc = r["native_final_soc"]
                rr.append(dict(**r, origin=j["block"]["origin"], step=step, seed=j["seed"]))
                print(f"{i+1}/{len(jobs)} {variant} {r['date']} adjusted={r['adjusted_eur']:.2f} "
                      f"joint_extra_export={r['flex_joint_export_kwh']:.1f} kWh "
                      f"elapsed={(time.monotonic()-began)/60:.1f}min", flush=True)
        rows.extend(rr)
        completed = i+1
        write(ck, dict(settings=settings, completed=completed, rows=rows))
        report(rows, args.out, completed == len(jobs))
    if rows:
        report(rows, args.out, completed == len(jobs))
        if args.reference:
            d = pd.DataFrame(rows)
            compare_reference(d[d.variant == "teacher"], args.reference, args.out, completed == len(jobs))


if __name__ == "__main__":
    main()
