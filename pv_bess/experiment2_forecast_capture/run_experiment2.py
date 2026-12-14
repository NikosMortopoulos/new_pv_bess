"""Experiment 2 - forecast capture. Orchestrator.

Measures how much of Experiment 1's perfect-foresight flexibility ceiling
survives when the in-day dispatcher uses a REALISTIC pi_IMB forecast instead of
perfect foresight. Headline = capture fraction of the ceiling gain at f in
{0.3, 0.5}:

    capture = (forecast_profit - floor_profit) / (perfect_profit - floor_profit)

perfect  : Exp-1 reserved-battery LP with perfect pi_IMB foresight (the ceiling)
forecast : reserved battery dispatched against the learned pi_IMB forecast,
           settled at realized pi_IMB (also reported for persistence/climatology)
floor    : committed (1-f) plan executed, reserved battery idle (no deviation)

Fixed: T1-Nominal, test split (91 days), activation seed 0, soc_init 0.5, aFRR
held at the DA-ONLY baseline per day (identical for all f), exactly as Exp 1.
No repo source modified.
"""
from __future__ import annotations

import csv
import json
import time
from pathlib import Path

import numpy as np

from pv_bess_gym.benchmark.tasks import make_task_env, load_protocol, split_days
from pv_bess_gym.benchmark.episodes import run_episode
from pv_bess_gym.agents.day_ahead_baselines import DayAheadOnlyAgent

from forecast import build_forecasters
from dispatch import floor_dispatch, forecast_lp, build_scaled_plan, inday_lp

HERE = Path(__file__).resolve().parent
F_LIST = [0.3, 0.5]
FORECASTERS = ["persistence", "climatology", "learned_gbt"]
SEED = 0


def verify_receding(env, gi, S_f, p_plan, f, soc0, imb_hat):
    """True stepwise receding-horizon imbalance revenue, to confirm it equals the
    open-loop forecast_lp solve (static within-day forecast + perfect PV)."""
    import cvxpy as cp
    L = env.episode_len
    dt = float(env.market.dt_h)
    bat, grid = env.plant.battery, env.plant.grid
    P = float(bat.p_pcs_kw)
    eta = float(np.clip(bat.eta_nom, 0.85, 0.995))
    sd = 1.0 - bat.self_discharge_per_day * (dt / 24.0)
    usable = (bat.soc_max - bat.soc_min) * bat.e_max_kwh
    loss = float(grid.loss_frac); k = dt / 1000.0
    cap_exp, cap_imp = float(grid.export_cap_kw), float(grid.import_cap_kw)
    pv = env._pv_act[gi]; S = np.asarray(S_f, float)[:L]; pp = np.asarray(p_plan, float)[:L]
    ih = np.asarray(imb_hat, float)[:L]
    ih = np.where(np.isfinite(ih), ih, np.nanmean(ih[np.isfinite(ih)]))
    er_now = f * (soc0 - bat.soc_min) * bat.e_max_kwh
    q_applied = np.zeros(L); metered_applied = np.zeros(L)
    for t in range(L):
        H = L - t
        q_dis = cp.Variable(H, nonneg=True); q_ch = cp.Variable(H, nonneg=True)
        er = cp.Variable(H + 1); exp = cp.Variable(H, nonneg=True); imp = cp.Variable(H, nonneg=True)
        curt = cp.Variable(H, nonneg=True)
        q = q_dis - q_ch
        net = pv[t:] + pp[t:] + q - curt
        metered = (1.0 - loss) * exp - (1.0 + loss) * imp
        cons = [er[0] == er_now, er >= 0.0, er <= f * usable,
                er[1:] == sd * (er[:-1] - (dt / eta) * q_dis + (dt * eta) * q_ch),
                q_dis + q_ch <= f * P, exp - imp == net,
                exp <= cap_exp, imp <= cap_imp, curt <= pv[t:]]
        prob = cp.Problem(cp.Maximize(k * ih[t:] @ metered), cons)
        prob.solve(solver=cp.CLARABEL)
        if q_dis.value is None or q_ch.value is None:
            # degenerate (typically the trivial H=1 final step): hold reserved idle
            qv = 0.0
            net0 = pv[t] + pp[t]
            c0 = max(net0 - cap_exp, 0.0); nc = net0 - c0
            metered_applied[t] = (1.0 - loss) * min(max(nc, 0.0), cap_exp) - (1.0 + loss) * min(max(-nc, 0.0), cap_imp)
        else:
            qv = float((q_dis.value - q_ch.value)[0])
            metered_applied[t] = (1.0 - loss) * exp.value[0] - (1.0 + loss) * imp.value[0]
        q_applied[t] = qv
        er_now = sd * (er_now - (dt / eta) * max(qv, 0.0) + (dt * eta) * max(-qv, 0.0))
    return float(np.sum(k * env._imb[gi] * (metered_applied - S)))


def main():
    t_start = time.time()
    proto = load_protocol()
    env = make_task_env("T1-Nominal", protocol=proto)
    soc0 = float(proto["episode"]["soc_init"])
    test_days = split_days(env, "test", proto)
    print(f"Test days: {len(test_days)}  soc0={soc0}")

    fc = build_forecasters(env, proto, verbose=True)
    day_profiles = fc["day_profiles"]

    # aFRR baseline (capacity+activation) per day from DA-ONLY, seed 0 (as Exp 1)
    afrr_base, daonly_profit = {}, {}
    agent = DayAheadOnlyAgent(env)
    for d in test_days:
        row = run_episode(env, agent, d, SEED, soc0)
        afrr_base[d] = float(row["afrr_capacity_eur"] + row["afrr_activation_eur"])
        daonly_profit[d] = float(row["profit_eur"])
    da_only_mean = float(np.mean(list(daonly_profit.values())))
    print(f"DA-ONLY mean profit (anchor) = {da_only_mean:.2f}")

    results = {"meta": {"task": "T1-Nominal", "split": "test", "n_days": len(test_days),
                        "seed": SEED, "soc_init": soc0, "da_only_mean_profit_eur": da_only_mean},
               "forecaster_skill": fc["skill"], "per_f": {}}
    plot_rows = []

    for f in F_LIST:
        scale = 1.0 - f
        acc = {"perfect": [], "floor": []}
        for name in FORECASTERS:
            acc[f"fc_{name}"] = []
        tf = time.time()
        for d in test_days:
            start = env.day_start_index(d)
            gi = np.arange(start, start + env.episode_len)
            obs, _ = env.reset(options={"day": int(d), "soc_init": soc0, "activation_seed": SEED})
            plan = build_scaled_plan(env, obs, scale)
            S_f = plan["schedule"]
            p_plan = plan.get("battery_kw", np.zeros(env.episode_len))
            afrr = afrr_base[d]
            prof = day_profiles(d)

            rp = inday_lp(env, gi, S_f, p_plan, f, soc0, discretionary_curt=True)
            acc["perfect"].append(rp["dam_eur"] + rp["imbalance_eur"] + afrr)
            rf = floor_dispatch(env, gi, S_f, p_plan)
            acc["floor"].append(rf["dam_eur"] + rf["imbalance_eur"] + afrr)
            for name in FORECASTERS:
                rr = forecast_lp(env, gi, S_f, p_plan, f, soc0, prof[name], discretionary_curt=True)
                acc[f"fc_{name}"].append(rr["dam_eur"] + rr["imbalance_eur"] + afrr)

        m = {kk: float(np.mean(v)) for kk, v in acc.items()}
        perfect, floor = m["perfect"], m["floor"]
        ceiling_gain = perfect - floor
        row = {"f": f, "scale": scale, "perfect_profit_eur": perfect,
               "floor_profit_eur": floor, "ceiling_gain_eur": ceiling_gain,
               "forecasters": {}}
        print(f"\nf={f}: perfect={perfect:.2f}  floor={floor:.2f}  ceiling gain={ceiling_gain:.2f} EUR/day")
        for name in FORECASTERS:
            fprofit = m[f"fc_{name}"]
            captured = fprofit - floor
            cap_frac = captured / ceiling_gain if abs(ceiling_gain) > 1e-9 else float("nan")
            row["forecasters"][name] = {
                "forecast_profit_eur": fprofit,
                "captured_eur": captured,
                "capture_fraction": cap_frac,
            }
            print(f"   {name:12s} forecast={fprofit:.2f}  captured={captured:+.2f} EUR/day"
                  f"  capture={100*cap_frac:5.1f}%")
        results["per_f"][str(f)] = row
        plot_rows.append(row)
        print(f"   [f={f} in {time.time()-tf:.1f}s]")

    # receding-horizon equivalence check (learned_gbt, f=0.5, first 3 days)
    print("\nReceding-horizon equivalence check (learned_gbt, f=0.5, 3 days):")
    diffs = []
    for d in test_days[:3]:
        start = env.day_start_index(d); gi = np.arange(start, start + env.episode_len)
        obs, _ = env.reset(options={"day": int(d), "soc_init": soc0, "activation_seed": SEED})
        plan = build_scaled_plan(env, obs, 0.5)
        S_f = plan["schedule"]; p_plan = plan.get("battery_kw", np.zeros(env.episode_len))
        prof = day_profiles(d)
        ol = forecast_lp(env, gi, S_f, p_plan, 0.5, soc0, prof["learned_gbt"])["imbalance_eur"]
        rh = verify_receding(env, gi, S_f, p_plan, 0.5, soc0, prof["learned_gbt"])
        diffs.append(abs(ol - rh))
        print(f"   day {d}: open-loop imb={ol:.3f}  receding imb={rh:.3f}  |diff|={abs(ol-rh):.4f}")
    results["meta"]["receding_vs_openloop_max_abs_diff_eur"] = float(max(diffs))

    save_outputs(results, plot_rows)
    print(f"\nTotal {time.time()-t_start:.1f}s")
    return results


def save_outputs(results, plot_rows):
    (HERE / "results.json").write_text(json.dumps(results, indent=2))
    cols = ["f", "forecaster", "perfect_profit_eur", "floor_profit_eur",
            "ceiling_gain_eur", "forecast_profit_eur", "captured_eur", "capture_fraction"]
    with open(HERE / "results.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=cols); w.writeheader()
        for row in plot_rows:
            for name, r in row["forecasters"].items():
                w.writerow({"f": row["f"], "forecaster": name,
                            "perfect_profit_eur": round(row["perfect_profit_eur"], 2),
                            "floor_profit_eur": round(row["floor_profit_eur"], 2),
                            "ceiling_gain_eur": round(row["ceiling_gain_eur"], 2),
                            "forecast_profit_eur": round(r["forecast_profit_eur"], 2),
                            "captured_eur": round(r["captured_eur"], 2),
                            "capture_fraction": round(r["capture_fraction"], 4)})
    make_plot(results, plot_rows)


def make_plot(results, plot_rows):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(1, 2, figsize=(13, 5.2))
    # Left: profit bars perfect / forecasters / floor per f
    fs = [r["f"] for r in plot_rows]
    x = np.arange(len(fs)); w = 0.16
    perfect = [r["perfect_profit_eur"] for r in plot_rows]
    floor = [r["floor_profit_eur"] for r in plot_rows]
    ax[0].bar(x - 2*w, perfect, w, label="Perfect foresight (ceiling)", color="#1b5e20")
    colors = {"persistence": "#ef9a9a", "climatology": "#90caf9", "learned_gbt": "#ffb300"}
    for j, name in enumerate(FORECASTERS):
        vals = [r["forecasters"][name]["forecast_profit_eur"] for r in plot_rows]
        ax[0].bar(x + (j-1)*w, vals, w, label=f"Forecast: {name}", color=colors[name])
    ax[0].bar(x + 2*w, floor, w, label="Floor (no deviation)", color="#9e9e9e")
    ax[0].set_xticks(x); ax[0].set_xticklabels([f"f={f}" for f in fs])
    ax[0].set_ylabel("Mean daily profit [EUR/day]")
    ax[0].set_title("Realized profit: ceiling vs realistic forecast vs floor\nT1-Nominal, test, seed 0, 91 days")
    ax[0].axhline(results["meta"]["da_only_mean_profit_eur"], ls="--", color="#616161", lw=1,
                  label=f"DA-ONLY ({results['meta']['da_only_mean_profit_eur']:.0f})")
    ax[0].legend(fontsize=7.5, loc="upper left"); ax[0].grid(alpha=0.3, axis="y")

    # Right: capture fraction (%) per forecaster per f
    for name in FORECASTERS:
        caps = [100*r["forecasters"][name]["capture_fraction"] for r in plot_rows]
        ax[1].plot(fs, caps, "o-", lw=2, color=colors[name], label=name)
    ax[1].axhline(100, ls=":", color="#1b5e20", label="ceiling (100%)")
    ax[1].axhline(0, ls=":", color="#9e9e9e", label="floor (0%)")
    ax[1].set_xlabel("Flexibility reserved at D-1, f"); ax[1].set_ylabel("Capture fraction [%]")
    ax[1].set_title("Fraction of the perfect-foresight ceiling gain\ncaptured by a realistic pi_IMB forecast")
    ax[1].set_xticks(fs); ax[1].grid(alpha=0.3); ax[1].legend(fontsize=8)
    fig.tight_layout(); fig.savefig(HERE / "capture.png", dpi=140)
    print("Saved results.csv, results.json, capture.png")


if __name__ == "__main__":
    main()
