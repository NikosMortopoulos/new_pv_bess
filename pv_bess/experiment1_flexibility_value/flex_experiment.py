"""Experiment 1 - flexibility-value ceiling test.

Tests whether reserving battery flexibility at D-1 (instead of committing it all)
raises realized profit when an in-day layer exploits the reserved headroom with
PERFECT FORESIGHT. Produces a profit-vs-flexibility curve. Ceiling test.

Method (see README.md for the full write-up and resolved ambiguities):
  - D-1 commitment: the shared D-1 QP (DayAheadOnlyAgent) solved with the
    battery's usable energy AND power scaled to (1-f). Gives committed DAM
    schedule S_f (balanced = planned metered injection) and committed battery
    plan p_plan (AC kW). aFRR capacity offer is held at the baseline policy
    (DA-ONLY, identical for all f) so the curve isolates energy-flexibility.
  - In-day layer: a reserved battery of usable energy f*usable and power f*P,
    dispatched with perfect foresight of realized PV and realized imbalance
    price, honoring the committed schedule S_f; deviations settled at the
    realized imbalance price. f=0 => no in-day freedom => execute the committed
    plan (current behaviour). Continuous battery => the in-day problem is an LP.
  - Profit metric (full benchmark settlement, comparable to the 371/557 anchors):
      profit = DAM(S_f) + imbalance(metered - S_f) + aFRR_baseline - degradation
    DAM and imbalance use the env's own settlement helpers; aFRR (capacity +
    activation) is taken from the DA-ONLY run through the env (seed 0), per day.

Does NOT modify any repo source; imports the repo API only.
"""
from __future__ import annotations

import argparse
import copy
import json
import time
from pathlib import Path

import numpy as np
import cvxpy as cp

from pv_bess_gym.benchmark.tasks import make_task_env, load_protocol, split_days
from pv_bess_gym.benchmark.episodes import run_episode
from pv_bess_gym.agents.day_ahead_baselines import DayAheadOnlyAgent

HERE = Path(__file__).resolve().parent
F_GRID = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5]
SEED = 0


def build_scaled_plan(env, obs, scale: float) -> dict:
    """Build the shared D-1 plan with the battery scaled to `scale` (=1-f)."""
    agent = DayAheadOnlyAgent(env)
    b = copy.copy(env.plant.battery)
    b.e_max_kwh = env.plant.battery.e_max_kwh * scale
    b.p_pcs_kw = env.plant.battery.p_pcs_kw * scale
    b.aux_kw = env.plant.battery.aux_kw * scale
    agent.battery_cfg = b
    agent.eta = float(np.clip(b.eta_nom, 0.85, 0.995))
    agent.self_discharge_factor = 1.0 - b.self_discharge_per_day * (agent.dt_hours / 24.0)
    agent.reserve_power_cap_kw = agent.config.reserve_max_fraction * b.p_pcs_kw
    agent.reserve_soc_buffer_kwh = agent.config.reserve_soc_buffer_fraction * b.e_max_kwh
    agent._d1_cache = None
    agent.reset()
    return agent._build_d1_plan(obs)


def inday_lp(env, gi, S_f, p_plan, f, soc0, discretionary_curt=True):
    """Perfect-foresight in-day LP for the reserved battery (f*energy, f*power).

    Returns dict with the realized metered series and the imbalance revenue.
    """
    L = env.episode_len
    dt = float(env.market.dt_h)
    bat, grid = env.plant.battery, env.plant.grid
    P = float(bat.p_pcs_kw)
    eta = float(np.clip(bat.eta_nom, 0.85, 0.995))
    sd = 1.0 - bat.self_discharge_per_day * (dt / 24.0)
    usable = (bat.soc_max - bat.soc_min) * bat.e_max_kwh
    loss = float(grid.loss_frac)
    cap_exp, cap_imp = float(grid.export_cap_kw), float(grid.import_cap_kw)
    k = dt / 1000.0

    pv = env._pv_act[gi]
    imb = env._imb[gi]
    S = np.asarray(S_f, float)[:L]
    pp = np.asarray(p_plan, float)[:L]

    res_cap = f * usable
    res_p = f * P
    er0 = f * (soc0 - bat.soc_min) * bat.e_max_kwh

    if f <= 1e-12:
        # No reserved freedom: execute the committed plan. Grid split still has
        # to respect caps; curtail only the minimum needed for feasibility.
        q = np.zeros(L)
    else:
        q_dis = cp.Variable(L, nonneg=True)
        q_ch = cp.Variable(L, nonneg=True)
        er = cp.Variable(L + 1)
        exp = cp.Variable(L, nonneg=True)
        imp = cp.Variable(L, nonneg=True)
        curt = cp.Variable(L, nonneg=True)
        q = q_dis - q_ch
        net = pv + pp + q - curt
        metered = (1.0 - loss) * exp - (1.0 + loss) * imp
        cons = [
            er[0] == er0, er >= 0.0, er <= res_cap,
            er[1:] == sd * (er[:-1] - (dt / eta) * q_dis + (dt * eta) * q_ch),
            q_dis + q_ch <= res_p,
            exp - imp == net,
            exp <= cap_exp, imp <= cap_imp,
            curt <= pv,
        ]
        if not discretionary_curt:
            cons.append(curt == 0.0)
        obj = cp.Maximize(k * imb @ metered)
        prob = cp.Problem(obj, cons)
        prob.solve(solver=cp.CLARABEL)
        if prob.status not in (cp.OPTIMAL, cp.OPTIMAL_INACCURATE):
            prob.solve(solver=cp.ECOS)
        q = np.asarray((q_dis.value - q_ch.value), float)

    # Realized grid dispatch given q (minimal curtailment unless discretionary).
    net_pre = pv + pp + q
    # Optimal grid split with perfect foresight on imb sign, respecting caps.
    # Export when net>0 (up to cap), import when net<0 (up to cap); curtail the
    # remainder of positive net that exceeds export cap, or (if discretionary)
    # whenever imb<0 it is better to curtail than export.
    if f <= 1e-12 and discretionary_curt:
        # f=0 reference executes the plan: no discretionary curtailment,
        # curtail only to respect the export cap.
        curt_v = np.maximum(net_pre - cap_exp, 0.0)
    else:
        curt_v = None  # already solved inside LP for f>0; recompute cleanly below

    if f > 1e-12:
        # recompute the realized metered directly from the LP's exp/imp is cleaner:
        metered_v = (1.0 - loss) * exp.value - (1.0 + loss) * imp.value
    else:
        net_c = net_pre - curt_v
        exp_v = np.clip(net_c, 0.0, cap_exp)
        imp_v = np.clip(-net_c, 0.0, cap_imp)
        metered_v = (1.0 - loss) * exp_v - (1.0 + loss) * imp_v

    dam_rev = float(np.sum(k * env._dam[gi] * S))
    imb_rev = float(np.sum(k * imb * (metered_v - S)))
    throughput = float(np.sum(np.abs(pp + q)) * dt)
    return {
        "dam_eur": dam_rev,
        "imbalance_eur": imb_rev,
        "metered_kwh": float(np.sum(metered_v) * dt),
        "sched_kwh": float(np.sum(S) * dt),
        "reserved_throughput_kwh": float(np.sum(np.abs(q)) * dt),
        "throughput_kwh": throughput,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-days", type=int, default=0, help="subsample first N test days (0=all)")
    ap.add_argument("--no-discretionary-curt", action="store_true")
    args = ap.parse_args()

    proto = load_protocol()
    env = make_task_env("T1-Nominal", protocol=proto)
    soc0 = float(proto["episode"]["soc_init"])
    test_days = split_days(env, "test", proto)
    if args.max_days:
        test_days = test_days[: args.max_days]
    disc = not args.no_discretionary_curt
    print(f"Test days: {len(test_days)} | discretionary_curt={disc}")

    # Baseline aFRR (capacity + activation) per day from the DA-ONLY run (seed 0).
    afrr_base = {}
    daonly_profit = {}
    daonly_imb = {}
    t0 = time.time()
    agent = DayAheadOnlyAgent(env)
    for d in test_days:
        row = run_episode(env, agent, d, SEED, soc0)
        afrr_base[d] = float(row["afrr_capacity_eur"] + row["afrr_activation_eur"])
        daonly_profit[d] = float(row["profit_eur"])
        daonly_imb[d] = float(row["imbalance_eur"])
    print(f"DA-ONLY baseline done in {time.time()-t0:.1f}s; mean profit={np.mean(list(daonly_profit.values())):.2f}")

    rows = []
    for f in F_GRID:
        scale = 1.0 - f
        comps = {"dam_eur": [], "imbalance_eur": [], "afrr_eur": [], "profit_eur": [],
                 "reserved_throughput_kwh": []}
        tf = time.time()
        for d in test_days:
            start = env.day_start_index(d)
            gi = np.arange(start, start + env.episode_len)
            obs, _ = env.reset(options={"day": int(d), "soc_init": soc0, "activation_seed": SEED})
            plan = build_scaled_plan(env, obs, scale)
            S_f = plan["schedule"]
            p_plan = plan.get("battery_kw", np.zeros(env.episode_len))
            r = inday_lp(env, gi, S_f, p_plan, f, soc0, discretionary_curt=disc)
            afrr = afrr_base[d]
            profit = r["dam_eur"] + r["imbalance_eur"] + afrr
            comps["dam_eur"].append(r["dam_eur"])
            comps["imbalance_eur"].append(r["imbalance_eur"])
            comps["afrr_eur"].append(afrr)
            comps["profit_eur"].append(profit)
            comps["reserved_throughput_kwh"].append(r["reserved_throughput_kwh"])
        row = {"f": f, "scale": scale, "n_days": len(test_days)}
        for kk, v in comps.items():
            row[f"mean_{kk}"] = float(np.mean(v))
        rows.append(row)
        print(f"f={f:.1f}: profit={row['mean_profit_eur']:.2f} "
              f"(dam={row['mean_dam_eur']:.1f} imb={row['mean_imbalance_eur']:.1f} "
              f"afrr={row['mean_afrr_eur']:.1f}) resThru={row['mean_reserved_throughput_kwh']:.0f}kWh "
              f"[{time.time()-tf:.1f}s]")

    anchors = {
        "da_only_mean_profit_eur": float(np.mean(list(daonly_profit.values()))),
        "da_only_mean_imbalance_eur": float(np.mean(list(daonly_imb.values()))),
        "f0_mean_profit_eur": rows[0]["mean_profit_eur"],
        "n_test_days": len(test_days),
        "discretionary_curtailment": disc,
    }
    out = {"rows": rows, "anchors": anchors}
    print("\nANCHORS:", json.dumps(anchors, indent=2))

    if not args.max_days:
        save_outputs(out)
    return out


def save_outputs(out: dict) -> None:
    import csv
    rows = out["rows"]
    cols = ["f", "scale", "n_days", "mean_profit_eur", "mean_dam_eur",
            "mean_imbalance_eur", "mean_afrr_eur", "mean_reserved_throughput_kwh"]
    with open(HERE / "results.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=cols)
        w.writeheader()
        for r in rows:
            w.writerow({c: r[c] for c in cols})
    (HERE / "results.json").write_text(json.dumps(out, indent=2))

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    f = [r["f"] for r in rows]
    profit = [r["mean_profit_eur"] for r in rows]
    dam = [r["mean_dam_eur"] for r in rows]
    imb = [r["mean_imbalance_eur"] for r in rows]
    afrr = [r["mean_afrr_eur"] for r in rows]
    a = out["anchors"]

    fig, ax = plt.subplots(1, 2, figsize=(12, 5))
    ax[0].plot(f, profit, "o-", lw=2.2, color="#1b5e20", label="Realized profit (perfect foresight)")
    ax[0].axhline(a["da_only_mean_profit_eur"], ls="--", color="#616161",
                  label=f"DA-ONLY baseline ({a['da_only_mean_profit_eur']:.0f})")
    ax[0].axhline(554.61, ls=":", color="#b71c1c",
                  label="ORACLE-DELIVER (554.6)")
    ax[0].set_xlabel("Flexibility reserved at D-1,  f")
    ax[0].set_ylabel("Mean daily profit  [EUR/day]")
    ax[0].set_title("Profit vs reserved flexibility\nT1-Nominal, test split, seed 0, 91 days")
    ax[0].grid(alpha=0.3)
    ax[0].legend(fontsize=8, loc="upper left")

    ax[1].stackplot(f, dam, afrr, imb,
                    labels=["DAM (committed)", "aFRR (baseline, fixed)", "Imbalance (in-day)"],
                    colors=["#90caf9", "#ffcc80", "#a5d6a7"])
    ax[1].plot(f, profit, "o-", color="#1b5e20", lw=2, label="Total profit")
    ax[1].set_xlabel("Flexibility reserved at D-1,  f")
    ax[1].set_ylabel("Mean daily revenue component  [EUR/day]")
    ax[1].set_title("Revenue decomposition")
    ax[1].grid(alpha=0.3)
    ax[1].legend(fontsize=8, loc="upper left")

    fig.tight_layout()
    fig.savefig(HERE / "profit_vs_flexibility.png", dpi=140)
    print("Saved results.csv, results.json, profit_vs_flexibility.png")
    return out


if __name__ == "__main__":
    main()
