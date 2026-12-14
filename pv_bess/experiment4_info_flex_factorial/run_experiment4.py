"""Experiment 4 - Information x Flexibility factorial. Orchestrator.

Fills the I x F plane at fixed market M = discrete intraday auctions. Metric =
realised settled EUR/day (DAM + imbalance channel + aFRR capacity), T1-Nominal
test split, seed 0, soc_init 0.5. aFRR capacity is priced from the real per-period
ISP1 prices in the dataset. Perfect PV in dispatch (the optimistic-PV bound).

Token-independent cells: I{0,1,3} x F{0,1,2} = 9. The I2 (forecast) row is run
only if ENTSOE_API_TOKEN is set (a Manakidis-style imbalance forecaster); without
the token it is skipped and flagged pending.

Hypothesis: in-day value ~ 0 unless BOTH better information AND deliverability-safe
flexibility are present. We report the I x F interaction and, at each F, the
capture of the I3 (perfect) information ceiling.

No repo source modified.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import time
from pathlib import Path

import numpy as np

from pv_bess_gym.benchmark.tasks import make_task_env, load_protocol, split_days

import harness as H

HERE = Path(__file__).resolve().parent
SEED = 0
INFOS = ["I0", "I1", "I3"]
FLEXES = ["F0", "F1", "F2"]
INFO_LABEL = {"I0": "none (DAM proxy)", "I1": "provisional-at-lag (approx)",
              "I2": "forecast (token-gated)", "I3": "perfect"}
FLEX_LABEL = {"F0": "balanced + strict reserve", "F1": "open, reserve deliverable",
              "F2": "F1 + per-MTU reserve"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-days", type=int, default=0, help="subsample first N test days (0=all)")
    args = ap.parse_args()

    t0 = time.time()
    proto = load_protocol()
    env = make_task_env("T1-Nominal", protocol=proto)
    soc0 = float(proto["episode"]["soc_init"])
    test_days = split_days(env, "test", proto)
    if args.max_days:
        test_days = test_days[: args.max_days]
    L = env.episode_len
    print(f"Test days: {len(test_days)}  soc0={soc0}  dt={env.market.dt_h}")

    token = os.environ.get("ENTSOE_API_TOKEN")
    infos = list(INFOS)
    if token:
        infos = ["I0", "I1", "I2", "I3"]
        print("ENTSOE_API_TOKEN present -> I2 forecast row will be attempted.")
    else:
        print("ENTSOE_API_TOKEN NOT set -> I2 forecast row skipped (pending token).")

    # Precompute per-day D-1 plan (schedule S, committed band) and the arrays.
    day_cache = {}
    for d in test_days:
        obs, _ = env.reset(options={"day": int(d), "soc_init": soc0, "activation_seed": SEED})
        plan = H.build_scaled_plan(env, obs, 1.0)       # full battery (scale=1)
        s = env.day_start_index(d)
        gi = np.arange(s, s + L)
        day_cache[d] = {
            "gi": gi,
            "S": np.asarray(plan["schedule"], float)[:L],
            "cap_up0": float(plan["cap_up"]),
            "cap_down0": float(plan["cap_down"]),
            "imb": np.asarray(env._imb[gi], float),
            "dam": np.asarray(env._dam[gi], float),
            "cup": np.asarray(env._cup[gi], float),
            "cdn": np.asarray(env._cdn[gi], float),
        }
    print(f"D-1 plans built for {len(day_cache)} days [{time.time()-t0:.1f}s]")

    # Run the grid.
    grid = {}       # (info, flex) -> dict of mean components
    for flex in FLEXES:
        for info in infos:
            if info == "I2":
                continue    # handled separately below if token present
            acc = {"dam_eur": [], "imbalance_eur": [], "afrr_cap_eur": [], "total_eur": [],
                   "open_throughput_kwh": [], "mean_cap_up_kw": [], "mean_cap_down_kw": []}
            tf = time.time()
            for d in test_days:
                c = day_cache[d]
                r = H.dispatch_day(env, c["gi"], c["S"], soc0, flex, info,
                                   c["imb"], c["dam"], c["cup"], c["cdn"],
                                   c["cap_up0"], c["cap_down0"])
                for kk in acc:
                    acc[kk].append(r[kk])
            m = {kk: float(np.mean(v)) for kk, v in acc.items()}
            grid[(info, flex)] = m
            print(f"  {info} x {flex}: total={m['total_eur']:.2f}  "
                  f"(dam={m['dam_eur']:.1f} imb={m['imbalance_eur']:+.2f} "
                  f"cap={m['afrr_cap_eur']:.1f}) EUR/day  "
                  f"openThru={m['open_throughput_kwh']:.0f}kWh [{time.time()-tf:.1f}s]")

    # --- I2 forecast row (token-gated) ---
    i2_status = "skipped: ENTSOE_API_TOKEN not set (pending token)"
    if token:
        try:
            i2_status = run_i2_row(env, test_days, day_cache, soc0, grid)
        except Exception as e:  # noqa: BLE001
            i2_status = f"attempted but failed: {type(e).__name__}: {e}"
        print(f"  I2 row: {i2_status}")

    results = assemble(grid, infos, test_days, soc0, token, i2_status)
    save_outputs(results, grid, infos)
    print(f"\nTotal {time.time()-t0:.1f}s")
    print_interaction(results)
    return results


def run_i2_row(env, test_days, day_cache, soc0, grid):
    """Placeholder hook for the Manakidis-style ENTSO-E forecaster (I2).

    Only reached if ENTSOE_API_TOKEN is set. Building the forecaster (entsoe-py
    pull of GR load actual vs DA forecast and wind/solar forecast vs actual, then
    a near-term system-imbalance model) is the token-gated work; this hook raises
    so the token-independent plane is never blocked.
    """
    raise NotImplementedError("I2 forecaster not built in the token-independent run")


def capture(grid, info, flex):
    """Capture of the I3 information ceiling at fixed F:
       (total(info,F) - total(I0,F)) / (total(I3,F) - total(I0,F))."""
    t_i = grid[(info, flex)]["total_eur"]
    t_lo = grid[("I0", flex)]["total_eur"]
    t_hi = grid[("I3", flex)]["total_eur"]
    denom = t_hi - t_lo
    if abs(denom) < 1e-6:
        return float("nan")
    return (t_i - t_lo) / denom


def assemble(grid, infos, test_days, soc0, token, i2_status):
    base = grid[("I0", "F0")]["total_eur"]      # the no-info, no-flex corner
    cells = []
    for flex in FLEXES:
        for info in infos:
            if (info, flex) not in grid:
                continue
            m = grid[(info, flex)]
            cells.append({
                "info": info, "info_label": INFO_LABEL[info],
                "flex": flex, "flex_label": FLEX_LABEL[flex],
                "total_eur_day": round(m["total_eur"], 2),
                "dam_eur_day": round(m["dam_eur"], 2),
                "imbalance_eur_day": round(m["imbalance_eur"], 2),
                "afrr_cap_eur_day": round(m["afrr_cap_eur"], 2),
                "inday_value_eur_day": round(m["total_eur"] - base, 2),   # vs I0xF0 corner
                "capture_of_perfect_at_F": round(capture(grid, info, flex), 4),
                "mean_cap_up_kw": round(m["mean_cap_up_kw"], 1),
                "mean_cap_down_kw": round(m["mean_cap_down_kw"], 1),
            })
    return {
        "meta": {
            "task": "T1-Nominal", "split": "test", "n_days": len(test_days),
            "seed": SEED, "soc_init": soc0,
            "market": "discrete intraday auctions (3 IDA clearings; re-plan gates="
                      + str(list(H.GATE_STEPS)) + ")",
            "value_channel": "physical imbalance position (metered - schedule), single-price",
            "settlement_clock": "Stage-1: 30-min ISP pre 2025-10-01, 15-min after "
                                "(test split is all post-switch -> 15-min throughout)",
            "pv_in_dispatch": "perfect (optimistic-PV bound, as Exp 1-3)",
            "afrr_capacity_price": "real per-period ISP1 prices in the dataset",
            "afrr_activation": "in the physics via deliverability reservation; "
                               "synthetic activation revenue excluded from the objective",
            "degradation": "excluded from objective and metric (as Exp 1-3)",
            "i0xf0_baseline_total_eur_day": round(base, 2),
            "entsoe_token_present": bool(token),
            "I2_status": i2_status,
            "vintage_approximation_flag": "I1 uses the realised imbalance lagged ~30 min "
                                          "(final != as-published provisional price)",
        },
        "cells": cells,
    }


def save_outputs(results, grid, infos):
    (HERE / "results.json").write_text(json.dumps(results, indent=2))
    cols = ["info", "info_label", "flex", "flex_label", "total_eur_day", "dam_eur_day",
            "imbalance_eur_day", "afrr_cap_eur_day", "inday_value_eur_day",
            "capture_of_perfect_at_F", "mean_cap_up_kw", "mean_cap_down_kw"]
    with open(HERE / "results.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=cols)
        w.writeheader()
        for c in results["cells"]:
            w.writerow({k: c[k] for k in cols})
    make_heatmap(results, grid, infos)


def make_heatmap(results, grid, infos):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    base = results["meta"]["i0xf0_baseline_total_eur_day"]
    rows = infos                 # y
    colmap = FLEXES              # x
    M = np.full((len(rows), len(colmap)), np.nan)
    for i, info in enumerate(rows):
        for j, flex in enumerate(colmap):
            if (info, flex) in grid:
                M[i, j] = grid[(info, flex)]["total_eur"] - base

    fig, ax = plt.subplots(figsize=(7.6, 5.4))
    im = ax.imshow(M, cmap="viridis", aspect="auto", origin="lower")
    ax.set_xticks(range(len(colmap)))
    ax.set_xticklabels([f"{f}\n{FLEX_LABEL[f]}" for f in colmap], fontsize=8)
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels([f"{i}\n{INFO_LABEL[i]}" for i in rows], fontsize=8)
    for i in range(len(rows)):
        for j in range(len(colmap)):
            if not np.isnan(M[i, j]):
                ax.text(j, i, f"{M[i, j]:+.1f}", ha="center", va="center",
                        color="w" if M[i, j] < (np.nanmax(M) * 0.6) else "k", fontsize=10)
    ax.set_xlabel("Flexibility  F")
    ax.set_ylabel("Information  I")
    ax.set_title("Experiment 4: in-day value [EUR/day] above the I0xF0 corner\n"
                 "T1-Nominal, test, seed 0, discrete-IDA market")
    cb = fig.colorbar(im, ax=ax)
    cb.set_label("EUR/day above I0xF0 baseline")
    fig.tight_layout()
    fig.savefig(HERE / "heatmap.png", dpi=140)
    plt.close(fig)
    print("Saved results.csv, results.json, heatmap.png")


def print_interaction(results):
    g = {(c["info"], c["flex"]): c for c in results["cells"]}
    print("\nIn-day value [EUR/day above I0xF0]:")
    header = "        " + "".join(f"{f:>12}" for f in FLEXES)
    print(header)
    for info in ["I0", "I1", "I3"]:
        line = f"  {info:5}"
        for flex in FLEXES:
            v = g.get((info, flex), {}).get("inday_value_eur_day")
            line += f"{(v if v is not None else float('nan')):>12.2f}"
        print(line)


if __name__ == "__main__":
    main()
