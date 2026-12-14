"""Experiment 3 - intraday-market (price_id) channel. Orchestrator.

Question. The intraday market price price_id IS observable in-day (unlike the
imbalance price, Exp 2). Does arbitraging price_id with a reserved-flexibility
battery, through the genuine rev1 id settlement leg, offer a capturable in-day
value channel -- and does its OBSERVABILITY let a realistic causal policy capture
more of the ceiling than the (unobservable) imbalance channel did in Exp 2?

Ceiling / floor / capture framing identical to Exp 2 so the two channels compare
directly:
    capture(policy) = (policy_profit - floor) / (perfect - floor)
  perfect : open-loop LP with perfect price_id foresight (ceiling).
  floor   : reserved battery idle (no intraday trade).
  clim    : CAUSAL, DAM + TRAIN climatological spread (D-1 info only).
  persist : CAUSAL receding MPC, persists last OBSERVED spread (uses observability).
  learned : CAUSAL receding MPC, GBT spread nowcast (uses observability).

Fixed (identical to Exp 1/2): T1-Nominal, test split (91 days), seed 0,
soc_init 0.5, aFRR held at the DA-ONLY baseline per day, perfect PV in dispatch,
LP/continuous. No repo source modified.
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

import forecast_id as F
from dispatch_id import (build_scaled_plan, open_loop_lp, floor_dispatch, receding_mpc)

HERE = Path(__file__).resolve().parent
F_LIST = [0.3, 0.5]
SEED = 0


def restate_exp2():
    p = HERE.parent / "experiment2_forecast_capture" / "results.json"
    if not p.exists():
        return None
    r = json.loads(p.read_text())
    out = {}
    for fk, row in r.get("per_f", {}).items():
        best = row["forecasters"].get("learned_gbt", {})
        out[fk] = {
            "perfect_profit_eur": row["perfect_profit_eur"],
            "floor_profit_eur": row["floor_profit_eur"],
            "ceiling_gain_eur": row["ceiling_gain_eur"],
            "learned_capture_fraction": best.get("capture_fraction"),
            "learned_captured_eur": best.get("captured_eur"),
            "climatology_capture_fraction": row["forecasters"].get("climatology", {}).get("capture_fraction"),
        }
    return out


def main():
    t0 = time.time()
    proto = load_protocol()
    env = make_task_env("T1-Nominal", protocol=proto)
    soc0 = float(proto["episode"]["soc_init"])
    test_days = split_days(env, "test", proto)
    print(f"Test days: {len(test_days)}  soc0={soc0}")

    # ---- Part A: forecasters + skill ----
    built = F.build(env, proto, verbose=True)
    gbt = built["gbt"]
    skill = F.evaluate_skill(env, built, verbose=True)

    # ---- aFRR baseline per day (DA-ONLY, seed 0), as Exp 1/2 ----
    afrr_base, daonly_profit = {}, {}
    agent = DayAheadOnlyAgent(env)
    for d in test_days:
        row = run_episode(env, agent, d, SEED, soc0)
        afrr_base[d] = float(row["afrr_capacity_eur"] + row["afrr_activation_eur"])
        daonly_profit[d] = float(row["profit_eur"])
    da_only_mean = float(np.mean(list(daonly_profit.values())))
    print(f"DA-ONLY mean profit (anchor) = {da_only_mean:.2f}")

    results = {"meta": {"task": "T1-Nominal", "split": "test", "n_days": len(test_days),
                        "seed": SEED, "soc_init": soc0, "da_only_mean_profit_eur": da_only_mean,
                        "channel": "intraday_market_price_id", "settlement": "rev1_id_leg"},
               "forecast_skill": skill, "per_f": {}}
    plot_rows = []

    POLICIES = ["perfect", "perfect_dam", "floor", "clim", "persist", "learned"]
    for f in F_LIST:
        scale = 1.0 - f
        acc = {k: [] for k in POLICIES}
        tf = time.time()
        for d in test_days:
            start = env.day_start_index(d); gi = np.arange(start, start + env.episode_len)
            obs, _ = env.reset(options={"day": int(d), "soc_init": soc0, "activation_seed": SEED})
            plan = build_scaled_plan(env, obs, scale)
            S_f = plan["schedule"]; p_plan = plan.get("battery_kw", np.zeros(env.episode_len))
            afrr = afrr_base[d]
            day = F.make_day_arrays(env, d, built)
            idp = day["idp"]
            clim_prof = day["dam"] + day["clim_spread"]

            rp = open_loop_lp(env, gi, S_f, p_plan, f, soc0, idp, idp)                # perfect
            acc["perfect"].append(rp["dam_eur"] + rp["id_channel_eur"] + afrr)
            rpd = open_loop_lp(env, gi, S_f, p_plan, f, soc0, day["dam"], idp)         # perfect_dam
            acc["perfect_dam"].append(rpd["dam_eur"] + rpd["id_channel_eur"] + afrr)
            rfl = floor_dispatch(env, gi, S_f, p_plan, idp)                            # floor
            acc["floor"].append(rfl["dam_eur"] + rfl["id_channel_eur"] + afrr)
            rc = open_loop_lp(env, gi, S_f, p_plan, f, soc0, clim_prof, idp)           # clim (fixed)
            acc["clim"].append(rc["dam_eur"] + rc["id_channel_eur"] + afrr)
            pfn = F.persist_profile(day)[0]
            rpe = receding_mpc(env, gi, S_f, p_plan, f, soc0, pfn, idp)                # persist
            acc["persist"].append(rpe["dam_eur"] + rpe["id_channel_eur"] + afrr)
            lfn = F.learned_mpc_profile(day, gbt)[0]
            rle = receding_mpc(env, gi, S_f, p_plan, f, soc0, lfn, idp)                # learned
            acc["learned"].append(rle["dam_eur"] + rle["id_channel_eur"] + afrr)

        m = {k: float(np.mean(v)) for k, v in acc.items()}
        perfect, floor = m["perfect"], m["floor"]
        gain = perfect - floor
        pdam = m["perfect_dam"]
        row = {"f": f, "scale": scale, "perfect_profit_eur": perfect, "floor_profit_eur": floor,
               "ceiling_gain_eur": gain,
               "perfect_dam_profit_eur": pdam,
               "dam_shape_capture_fraction": (pdam - floor) / gain if abs(gain) > 1e-9 else float("nan"),
               "spread_only_inday_value_eur": perfect - pdam,
               "policies": {}}
        print(f"\nf={f}: perfect={perfect:.2f}  floor={floor:.2f}  ceiling gain={gain:.2f} EUR/day "
              f"[{time.time()-tf:.1f}s]")
        print(f"   perfect_dam (known-DAM-shape arb) ={pdam:.2f}  "
              f"=> DAM-shape reaches {100*(pdam-floor)/gain:.1f}% of the ceiling; "
              f"spread-only in-day value = {perfect-pdam:+.2f} EUR/day")
        for name in ["clim", "persist", "learned"]:
            prof = m[name]; captured = prof - floor
            cap = captured / gain if abs(gain) > 1e-9 else float("nan")
            row["policies"][name] = {"profit_eur": prof, "captured_eur": captured, "capture_fraction": cap}
            print(f"   {name:9s} profit={prof:.2f}  captured={captured:+.2f} EUR/day  capture={100*cap:5.1f}%")
        results["per_f"][str(f)] = row
        plot_rows.append(row)

    results["exp2_imbalance_channel"] = restate_exp2()
    save_outputs(results, plot_rows)
    print(f"\nTotal {time.time()-t0:.1f}s")
    return results


def save_outputs(results, plot_rows):
    (HERE / "results.json").write_text(json.dumps(results, indent=2))
    cols = ["f", "policy", "perfect_profit_eur", "floor_profit_eur", "ceiling_gain_eur",
            "profit_eur", "captured_eur", "capture_fraction"]
    with open(HERE / "results.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=cols); w.writeheader()
        for row in plot_rows:
            for name, r in row["policies"].items():
                w.writerow({"f": row["f"], "policy": name,
                            "perfect_profit_eur": round(row["perfect_profit_eur"], 2),
                            "floor_profit_eur": round(row["floor_profit_eur"], 2),
                            "ceiling_gain_eur": round(row["ceiling_gain_eur"], 2),
                            "profit_eur": round(r["profit_eur"], 2),
                            "captured_eur": round(r["captured_eur"], 2),
                            "capture_fraction": round(r["capture_fraction"], 4)})
    make_plot(results, plot_rows)


def make_plot(results, plot_rows):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(1, 2, figsize=(13, 5.2))
    fs = [r["f"] for r in plot_rows]
    x = np.arange(len(fs)); w = 0.15
    perfect = [r["perfect_profit_eur"] for r in plot_rows]
    floor = [r["floor_profit_eur"] for r in plot_rows]
    ax[0].bar(x - 2*w, perfect, w, label="perfect foresight (ceiling)", color="#1b5e20")
    colors = {"clim": "#90caf9", "persist": "#ffb300", "learned": "#8e24aa"}
    for j, name in enumerate(["clim", "persist", "learned"]):
        vals = [r["policies"][name]["profit_eur"] for r in plot_rows]
        ax[0].bar(x + (j-1)*w, vals, w, label=f"{name} (causal)", color=colors[name])
    ax[0].bar(x + 2*w, floor, w, label="floor (no trade)", color="#9e9e9e")
    ax[0].set_xticks(x); ax[0].set_xticklabels([f"f={f}" for f in fs])
    ax[0].set_ylabel("Mean daily profit [EUR/day]")
    ax[0].set_title("price_id channel: profit by policy\nT1-Nominal, test, seed 0, 91 days")
    ax[0].axhline(results["meta"]["da_only_mean_profit_eur"], ls="--", color="#616161", lw=1,
                  label=f"DA-ONLY ({results['meta']['da_only_mean_profit_eur']:.0f})")
    ax[0].legend(fontsize=7.5, loc="upper left"); ax[0].grid(alpha=0.3, axis="y")

    for name in ["clim", "persist", "learned"]:
        caps = [100*r["policies"][name]["capture_fraction"] for r in plot_rows]
        ax[1].plot(fs, caps, "o-", lw=2, color=colors[name], label=f"{name} (price_id, observable)")
    # overlay Exp-2 imbalance learned capture for comparison
    e2 = results.get("exp2_imbalance_channel") or {}
    if e2:
        e2caps = []
        for f in fs:
            v = e2.get(str(f), {}).get("learned_capture_fraction")
            e2caps.append(100*v if v is not None else np.nan)
        ax[1].plot(fs, e2caps, "s--", lw=2, color="#b71c1c", label="Exp-2 imbalance learned (unobservable)")
    ax[1].axhline(100, ls=":", color="#1b5e20"); ax[1].axhline(0, ls=":", color="#9e9e9e")
    ax[1].set_xlabel("Flexibility reserved at D-1, f"); ax[1].set_ylabel("Capture fraction [%]")
    ax[1].set_title("Capture of the ceiling: observable price_id vs\nunobservable imbalance (Exp 2)")
    ax[1].set_xticks(fs); ax[1].grid(alpha=0.3); ax[1].legend(fontsize=8)
    fig.tight_layout(); fig.savefig(HERE / "capture_id.png", dpi=140)
    print("Saved results.csv, results.json, capture_id.png")


if __name__ == "__main__":
    main()
