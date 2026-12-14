"""Audit #2-#6 - head-to-head under identical constraints, with per-day statistics.

Controllers (all: same PV assumption, aFRR handling, deliverability guard, single-price
settlement, F1/F2, COARSE IDA cadence (0,32,64) -- the directly comparable baseline
cadence; the fine ~T-70 cadence is 5-10x costlier and the existing Exp-5 run already
showed it does not help):

  e  I0_DAM            : DAM-proxy baseline (harness.dispatch_day I0)
  -  I3_perfect        : perfect-foresight ceiling (context only)
  a  I2_point          : point pi_IMB forecast  (controller.dispatch_point)
  b  I2_regEV          : regime expected-value   (controller.dispatch_regime_ev, 3 means)
  *  I2_regCVaR_mean   : OLD regime-CVaR, 3 regime-MEAN atoms (controller.dispatch_regime_cvar)
  c  I2_regCVaR_absEmp : regime-CVaR, empirical conditional ABSOLUTE price dist (#3)
  d  I2_regCVaR_sprEmp : regime-CVaR, empirical conditional DAM-anchored SPREAD dist (#4)

Keeps the full 91-day daily-profit vector for every (controller,flex). Reports, per cell:
average EUR/day, downside CVaR of daily profit (alpha=0.5 and 0.1), battery throughput
(MWh/day), and PAIRED bootstrap 95% CIs (10k) of Delta vs DAM and Delta vs point.

Writes: headtohead.json, audit_comparison.csv, perday_profit.npz.
"""
from __future__ import annotations

import csv
import json
import time
from pathlib import Path

import numpy as np

import audit_lib as A
import controller as C
import harness as H

HERE = Path(__file__).resolve().parent
COARSE = (0, 32, 64)
LAM, ALPHA = 0.5, 0.5            # controller risk weight / tail (unchanged from Exp-5)
N_ATOMS = 7                      # empirical quantile atoms per regime
N_BOOT = 10000
FLEXES = ["F1", "F2"]

CONTROLLERS = ["I0_DAM", "I3_perfect", "I2_point", "I2_regEV",
               "I2_regCVaR_mean", "I2_regCVaR_absEmp", "I2_regCVaR_sprEmp"]


def run_cell(ctx, scen, row, flex, gates):
    """Return per-day dict of settled components (lists over the 91 test days)."""
    env, cache, soc0, test = ctx["env"], ctx["cache"], ctx["soc0"], ctx["test"]
    pf, rm = ctx["pf"], ctx["rm"]

    def pt_fn(dstart, g): return pf.predict_block(dstart, g)
    def pr_fn(dstart, g): return rm.predict_proba_block(dstart, g)

    keys = ("total_eur", "imbalance_eur", "afrr_cap_eur", "dam_eur", "open_throughput_kwh")
    acc = {k: [] for k in keys}
    for d in test:
        c = cache[d]
        a = (env, c["gi"], c["S"], soc0, flex)
        z = (c["imb"], c["dam"], c["cup"], c["cdn"], c["cap_up0"], c["cap_down0"], gates)
        if row == "I0_DAM":
            r = H.dispatch_day(env, c["gi"], c["S"], soc0, flex, "I0",
                               c["imb"], c["dam"], c["cup"], c["cdn"], c["cap_up0"], c["cap_down0"])
        elif row == "I3_perfect":
            r = H.dispatch_day(env, c["gi"], c["S"], soc0, flex, "I3",
                               c["imb"], c["dam"], c["cup"], c["cdn"], c["cap_up0"], c["cap_down0"])
        elif row == "I2_point":
            r = C.dispatch_point(*a, pt_fn, *z)
        elif row == "I2_regEV":
            r = C.dispatch_regime_ev(*a, pr_fn, rm.delta, *z)
        elif row == "I2_regCVaR_mean":
            r = C.dispatch_regime_cvar(*a, pr_fn, rm.delta, *z[:-1], gates, lam=LAM, alpha=ALPHA)
        elif row == "I2_regCVaR_absEmp":
            r = A.dispatch_regime_cvar_emp(*a, pr_fn, scen, *z, mode="absolute", lam=LAM, alpha=ALPHA)
        elif row == "I2_regCVaR_sprEmp":
            r = A.dispatch_regime_cvar_emp(*a, pr_fn, scen, *z, mode="spread", lam=LAM, alpha=ALPHA)
        else:
            raise ValueError(row)
        for k in keys:
            acc[k].append(float(r[k]))
    return {k: np.array(v) for k, v in acc.items()}


def main():
    t0 = time.time()
    ctx = A.setup(verbose=True)
    scen = A.empirical_regime_scenarios(ctx["rm"], ctx["fs"], ctx["train"],
                                        ctx["env"].day_start_index, n_atoms=N_ATOMS)
    print("empirical atoms built; spread_atoms:", flush=True)
    from regime_classifier import CLASSES
    for cname in CLASSES:
        print(f"  {cname}: spread_q={np.round(scen['spread_atoms'][cname],1)} "
              f"price_q={np.round(scen['price_atoms'][cname],1)}", flush=True)
    print("old 3-mean deltas:", {k: round(v, 2) for k, v in ctx["rm"].delta.items()}, flush=True)

    perday = {}        # (row,flex) -> dict of arrays
    for flex in FLEXES:
        for row in CONTROLLERS:
            tf = time.time()
            perday[(row, flex)] = run_cell(ctx, scen, row, flex, COARSE)
            tot = perday[(row, flex)]["total_eur"]
            print(f"  {row:18s} x {flex}: mean_total={tot.mean():8.2f}  [{time.time()-tf:.1f}s]",
                  flush=True)

    # ---------------- corner (coarse I0xF0) for 'above corner' framing ---------------- #
    f0 = run_cell(ctx, scen, "I0_DAM", "F0", COARSE)
    corner = float(f0["total_eur"].mean())
    print(f"corner (I0xF0) = {corner:.2f}", flush=True)

    # ---------------- statistics ---------------- #
    results = {"meta": {"corner_total_eur_day": round(corner, 2), "n_days": len(ctx["test"]),
                        "cadence": "coarse_IDA_0_32_64", "flexes": FLEXES,
                        "controller_cvar_lambda": LAM, "controller_cvar_alpha": ALPHA,
                        "n_empirical_atoms_per_regime": N_ATOMS, "n_bootstrap": N_BOOT},
               "empirical_scenarios": {
                   "spread_atoms": {k: [round(x, 2) for x in v] for k, v in scen["spread_atoms"].items()},
                   "price_atoms": {k: [round(x, 2) for x in v] for k, v in scen["price_atoms"].items()},
                   "quantile_levels": [round(x, 3) for x in scen["levels"]],
                   "old_3mean_delta_spread": {k: round(v, 3) for k, v in ctx["rm"].delta.items()},
               },
               "cells": {}}

    csv_rows = []
    for flex in FLEXES:
        dam_daily = perday[("I0_DAM", flex)]["total_eur"]
        point_daily = perday[("I2_point", flex)]["total_eur"]
        for row in CONTROLLERS:
            tot = perday[(row, flex)]["total_eur"]
            thru = perday[(row, flex)]["open_throughput_kwh"] / 1000.0   # MWh/day
            avg = float(tot.mean())
            cell = {
                "avg_eur_day": round(avg, 2),
                "above_corner_eur_day": round(avg - corner, 2),
                "downside_cvar_a50_eur_day": round(A.downside_cvar(tot, 0.5), 2),
                "downside_cvar_a10_eur_day": round(A.downside_cvar(tot, 0.1), 2),
                "throughput_mwh_day": round(float(thru.mean()), 3),
                "imbalance_eur_day": round(float(perday[(row, flex)]["imbalance_eur"].mean()), 2),
                "afrr_cap_eur_day": round(float(perday[(row, flex)]["afrr_cap_eur"].mean()), 2),
            }
            # paired bootstrap vs DAM and vs point
            for base_name, base in [("vs_DAM", dam_daily), ("vs_point", point_daily)]:
                md, lo, hi, exc, fpos = A.paired_bootstrap(tot, base, n_boot=N_BOOT)
                cell[base_name] = {"delta_eur_day": round(md, 2),
                                   "ci95": [round(lo, 2), round(hi, 2)],
                                   "ci_excludes_zero": exc, "frac_boot_positive": round(fpos, 4)}
            results["cells"][f"{row}|{flex}"] = cell
            csv_rows.append({
                "flex": flex, "controller": row,
                "avg_eur_day": cell["avg_eur_day"],
                "above_corner": cell["above_corner_eur_day"],
                "delta_vs_DAM": cell["vs_DAM"]["delta_eur_day"],
                "ci95_vs_DAM_lo": cell["vs_DAM"]["ci95"][0], "ci95_vs_DAM_hi": cell["vs_DAM"]["ci95"][1],
                "vs_DAM_excl0": cell["vs_DAM"]["ci_excludes_zero"],
                "delta_vs_point": cell["vs_point"]["delta_eur_day"],
                "ci95_vs_point_lo": cell["vs_point"]["ci95"][0], "ci95_vs_point_hi": cell["vs_point"]["ci95"][1],
                "vs_point_excl0": cell["vs_point"]["ci_excludes_zero"],
                "downside_cvar_a50": cell["downside_cvar_a50_eur_day"],
                "downside_cvar_a10": cell["downside_cvar_a10_eur_day"],
                "throughput_mwh_day": cell["throughput_mwh_day"],
            })

    (HERE / "headtohead.json").write_text(json.dumps(results, indent=2))
    # per-day vectors
    np.savez(HERE / "perday_profit.npz",
             **{f"{r}__{f}": perday[(r, f)]["total_eur"] for f in FLEXES for r in CONTROLLERS})
    with open(HERE / "audit_comparison.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(csv_rows[0].keys()))
        w.writeheader(); w.writerows(csv_rows)
    print(f"\nwrote headtohead.json, audit_comparison.csv, perday_profit.npz [{time.time()-t0:.1f}s]",
          flush=True)
    return results


if __name__ == "__main__":
    main()
