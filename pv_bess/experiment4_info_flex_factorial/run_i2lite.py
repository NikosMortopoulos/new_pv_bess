"""Experiment 4 - I2-lite (TOKEN-FREE) row + updated I x F factorial.

Builds the token-free I2-lite near-term imbalance-price forecaster
(i2lite_forecaster.I2LiteForecaster), reports its skill (MAE / R^2 / Kendall-tau)
against the I1 lagged-persistence baseline and climatology baselines, then runs
I2 x {F0,F1,F2} with EXACTLY the Experiment-4 settings (T1-Nominal test, seed 0,
soc_init 0.5, perfect PV in dispatch, discrete-IDA gates, deliverability guard,
30/15 settlement clock, single-price, aFRR capacity from ISP1, activation in the
physics only). Reuses harness._block_lp / phys / settlement clock for dispatch.

The 9 token-independent cells I{0,1,3} x F{0,1,2} are recomputed identically to
run_experiment4.py so the grid is internally consistent, then I2 is slotted
between I1 and I3. Outputs (results.csv, results.json, heatmap.png) are rewritten
with the 12-cell grid; sibling i2lite_skill.{csv,json} hold the forecaster skill.

I2-lite is a conservative LOWER BOUND on a realistic forecaster: it omits the
ENTSO-E system-state features (net-load error, wind, balancing activations) the
Manakidis-style version would add. A null result here is therefore NOT conclusive.

No repo source modified; nothing pushed.
"""
from __future__ import annotations

import csv
import json
import time
from pathlib import Path

import numpy as np
from scipy.stats import kendalltau

from pv_bess_gym.benchmark.tasks import make_task_env, load_protocol, split_days

import harness as H
from i2lite_forecaster import I2LiteForecaster, GATE_STEPS, LAG_STEPS

HERE = Path(__file__).resolve().parent
SEED = 0
INFOS = ["I0", "I1", "I2", "I3"]
FLEXES = ["F0", "F1", "F2"]
INFO_LABEL = {
    "I0": "none (DAM proxy)",
    "I1": "provisional-at-lag (approx)",
    "I2": "I2-lite forecast (token-free, in-hand features)",
    "I3": "perfect",
}
FLEX_LABEL = {"F0": "balanced + strict reserve", "F1": "open, reserve deliverable",
              "F2": "F1 + per-MTU reserve"}


# --------------------------------------------------------------------------- #
# I2 dispatch: receding-horizon at the discrete IDA gates, price_hat from the
# I2-lite forecaster (mirrors the harness I1 branch, swapping the price model).
# --------------------------------------------------------------------------- #
def dispatch_day_i2(env, gi, S, soc0, flex, fc, imb, dam, cup, cdn, cap_up0, cap_down0):
    p = H.phys(env)
    L = p["L"]
    pv = np.asarray(env._pv_act[gi], float)[:L]
    S = np.asarray(S, float)[:L]
    e0 = float(np.clip(soc0 * p["e_max_kwh"], p["e_min"], p["e_max"]))
    per_mtu = (flex == "F2")
    track = (flex == "F0")
    day_start = int(gi[0])

    if track:
        metered, q, cu, cd, _ = H._block_lp(p, pv, S, S, e0, cap_up0, cap_down0,
                                             per_mtu=False, track=True)
    else:
        metered = np.zeros(L); q = np.zeros(L); cu = np.zeros(L); cd = np.zeros(L)
        gates = [g for g in GATE_STEPS if g < L]
        e_start = e0
        for ig, g in enumerate(gates):
            nxt = gates[ig + 1] if ig + 1 < len(gates) else L
            price_hat = fc.predict_block(day_start, g)        # forecast over [g, L)
            m_blk, q_blk, cu_blk, cd_blk, _ = H._block_lp(
                p, pv[g:], S[g:], price_hat, e_start, cap_up0, cap_down0,
                per_mtu=per_mtu, cup=(cup[g:] if cup is not None else None),
                cdn=(cdn[g:] if cdn is not None else None))
            napp = nxt - g
            metered[g:nxt] = m_blk[:napp]; q[g:nxt] = q_blk[:napp]
            cu[g:nxt] = cu_blk[:napp]; cd[g:nxt] = cd_blk[:napp]
            e = e_start
            for t in range(napp):
                e = p["sd"] * (e - (p["dt"] / p["eta"]) * max(q_blk[t], 0.0)
                               + (p["dt"] * p["eta"]) * max(-q_blk[t], 0.0))
            e_start = e

    interval_size = H.settlement_interval_steps(env, gi)
    dam_eur = float(np.sum(p["k"] * dam * S))
    imb_eur = H.imbalance_eur_clock(metered, S, imb, p["dt"], interval_size)
    afrr_cap_eur = float(np.sum(p["k"] * (cup * cu + cdn * cd)))
    return {
        "dam_eur": dam_eur, "imbalance_eur": imb_eur, "afrr_cap_eur": afrr_cap_eur,
        "total_eur": dam_eur + imb_eur + afrr_cap_eur,
        "open_throughput_kwh": float(np.sum(np.abs(q)) * p["dt"]),
        "mean_cap_up_kw": float(np.mean(cu)), "mean_cap_down_kw": float(np.mean(cd)),
    }


# --------------------------------------------------------------------------- #
# Skill table: forecaster vs baselines over the exact gate-anchored samples that
# the dispatch price_hat sees on the test split.
# --------------------------------------------------------------------------- #
def _metrics(y, yhat):
    y = np.asarray(y, float); yhat = np.asarray(yhat, float)
    mae = float(np.mean(np.abs(y - yhat)))
    ss_res = float(np.sum((y - yhat) ** 2))
    ss_tot = float(np.sum((y - np.mean(y)) ** 2))
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else float("nan")
    tau = float(kendalltau(y, yhat).statistic)
    return {"MAE": mae, "R2": r2, "KendallTau": tau}


def skill_table(fc, env, test_days, step_clim):
    """Collect gate-anchored (y, predictions) on test and score each method.
    Methods: I2-lite forecast, I1 lagged-persistence (dam+spread), climatology
    (train step-of-day mean), DAM-proxy (I0). Full-horizon and near-term(<=30min)."""
    gates = [g for g in GATE_STEPS if g < fc.L]
    cols = {k: {"y": [], "f_i2": [], "f_i1": [], "f_clim": [], "f_dam": [], "lead": []}
            for k in ("all",)}
    rec = cols["all"]
    for d in test_days:
        ds = int(env.day_start_index(d))
        for ig, g in enumerate(gates):
            nxt = gates[ig + 1] if ig + 1 < len(gates) else fc.L
            X, G_t = fc._block_features(ds, g, nxt)
            y = fc.imb[G_t]
            pred_i2 = fc.model.predict(X)
            imb_obs, spread_obs, _, _, _ = fc._anchors(ds, g)
            dam_blk = fc.dam[G_t]
            pred_i1 = dam_blk + spread_obs                 # exact harness-I1 persistence
            pred_clim = step_clim[np.arange(g, nxt)]       # train step-of-day mean
            pred_dam = dam_blk                             # I0 DAM proxy
            rec["y"].append(y); rec["f_i2"].append(pred_i2); rec["f_i1"].append(pred_i1)
            rec["f_clim"].append(pred_clim); rec["f_dam"].append(pred_dam)
            rec["lead"].append(np.arange(g, nxt) - g)
    for kk in rec:
        rec[kk] = np.concatenate(rec[kk])

    def score(mask):
        y = rec["y"][mask]
        return {
            "I2-lite (token-free)": _metrics(y, rec["f_i2"][mask]),
            "I1 lag-persistence":   _metrics(y, rec["f_i1"][mask]),
            "Climatology (step-of-day)": _metrics(y, rec["f_clim"][mask]),
            "I0 DAM-proxy":         _metrics(y, rec["f_dam"][mask]),
        }

    allmask = np.ones(len(rec["y"]), bool)
    nearmask = rec["lead"] <= LAG_STEPS                    # <= ~30 min ahead
    return {
        "n_samples_full_horizon": int(allmask.sum()),
        "n_samples_near_term": int(nearmask.sum()),
        "full_horizon": score(allmask),
        "near_term_le_30min": score(nearmask),
        "note": ("skill over the exact gate-anchored price_hat samples the dispatch "
                 "sees; full-horizon spans the whole 8h IDA block, near-term is "
                 "lead <= 30 min. Target = realised single-price imbalance (EUR/MWh)."),
    }


# --------------------------------------------------------------------------- #
def capture(grid, info, flex):
    t_i = grid[(info, flex)]["total_eur"]
    t_lo = grid[("I0", flex)]["total_eur"]
    t_hi = grid[("I3", flex)]["total_eur"]
    denom = t_hi - t_lo
    return float("nan") if abs(denom) < 1e-6 else (t_i - t_lo) / denom


def main():
    t0 = time.time()
    proto = load_protocol()
    env = make_task_env("T1-Nominal", protocol=proto)
    soc0 = float(proto["episode"]["soc_init"])
    train_days = split_days(env, "train", proto)
    test_days = split_days(env, "test", proto)
    L = env.episode_len
    print(f"train={len(train_days)} test={len(test_days)} soc0={soc0} dt={env.market.dt_h} L={L}")

    # Fit the I2-lite forecaster on TRAIN (strictly precedes TEST -> walk-forward).
    fc = I2LiteForecaster(env, L)
    fc.fit(train_days, env.day_start_index)
    print(f"I2-lite fitted on {fc._train_shape[0]} train samples, "
          f"{fc._train_shape[1]} features [{time.time()-t0:.1f}s]")

    # Climatology (step-of-day mean imbalance) from TRAIN.
    step_sum = np.zeros(L); step_n = np.zeros(L)
    for d in train_days:
        s = env.day_start_index(d)
        step_sum += fc.imb[s:s + L]; step_n += 1
    step_clim = step_sum / np.maximum(step_n, 1)

    # Skill table on TEST.
    skill = skill_table(fc, env, test_days, step_clim)
    (HERE / "i2lite_skill.json").write_text(json.dumps(skill, indent=2))
    with open(HERE / "i2lite_skill.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["regime", "method", "MAE_eur_mwh", "R2", "KendallTau"])
        for regime in ("full_horizon", "near_term_le_30min"):
            for meth, m in skill[regime].items():
                w.writerow([regime, meth, round(m["MAE"], 2), round(m["R2"], 4),
                            round(m["KendallTau"], 4)])
    print("\n== I2-lite skill vs baselines (TEST) ==")
    for regime in ("full_horizon", "near_term_le_30min"):
        print(f"[{regime}]  (n={skill['n_samples_full_horizon'] if regime=='full_horizon' else skill['n_samples_near_term']})")
        for meth, m in skill[regime].items():
            print(f"   {meth:28s} MAE={m['MAE']:7.2f}  R2={m['R2']:+.3f}  tau={m['KendallTau']:+.3f}")

    # Per-day D-1 plans + arrays (identical to run_experiment4).
    day_cache = {}
    for d in test_days:
        obs, _ = env.reset(options={"day": int(d), "soc_init": soc0, "activation_seed": SEED})
        plan = H.build_scaled_plan(env, obs, 1.0)
        s = env.day_start_index(d); gi = np.arange(s, s + L)
        day_cache[d] = {
            "gi": gi, "S": np.asarray(plan["schedule"], float)[:L],
            "cap_up0": float(plan["cap_up"]), "cap_down0": float(plan["cap_down"]),
            "imb": np.asarray(env._imb[gi], float), "dam": np.asarray(env._dam[gi], float),
            "cup": np.asarray(env._cup[gi], float), "cdn": np.asarray(env._cdn[gi], float),
        }
    print(f"\nD-1 plans built for {len(day_cache)} days [{time.time()-t0:.1f}s]")

    # Run the 12-cell grid.
    grid = {}
    for flex in FLEXES:
        for info in INFOS:
            acc = {k: [] for k in ("dam_eur", "imbalance_eur", "afrr_cap_eur", "total_eur",
                                   "open_throughput_kwh", "mean_cap_up_kw", "mean_cap_down_kw")}
            tf = time.time()
            for d in test_days:
                c = day_cache[d]
                if info == "I2":
                    r = dispatch_day_i2(env, c["gi"], c["S"], soc0, flex, fc,
                                        c["imb"], c["dam"], c["cup"], c["cdn"],
                                        c["cap_up0"], c["cap_down0"])
                else:
                    r = H.dispatch_day(env, c["gi"], c["S"], soc0, flex, info,
                                       c["imb"], c["dam"], c["cup"], c["cdn"],
                                       c["cap_up0"], c["cap_down0"])
                for kk in acc:
                    acc[kk].append(r[kk])
            m = {kk: float(np.mean(v)) for kk, v in acc.items()}
            grid[(info, flex)] = m
            print(f"  {info} x {flex}: total={m['total_eur']:.2f}  "
                  f"(dam={m['dam_eur']:.1f} imb={m['imbalance_eur']:+.2f} "
                  f"cap={m['afrr_cap_eur']:.1f}) EUR/day [{time.time()-tf:.1f}s]")

    results = assemble(grid, test_days, soc0, skill)
    save_outputs(results, grid)
    print(f"\nTotal {time.time()-t0:.1f}s")
    print_interaction(results)
    return results, skill


def assemble(grid, test_days, soc0, skill):
    base = grid[("I0", "F0")]["total_eur"]
    cells = []
    for flex in FLEXES:
        for info in INFOS:
            m = grid[(info, flex)]
            cells.append({
                "info": info, "info_label": INFO_LABEL[info],
                "flex": flex, "flex_label": FLEX_LABEL[flex],
                "total_eur_day": round(m["total_eur"], 2),
                "dam_eur_day": round(m["dam_eur"], 2),
                "imbalance_eur_day": round(m["imbalance_eur"], 2),
                "afrr_cap_eur_day": round(m["afrr_cap_eur"], 2),
                "inday_value_eur_day": round(m["total_eur"] - base, 2),
                "capture_of_perfect_at_F": round(capture(grid, info, flex), 4),
                "mean_cap_up_kw": round(m["mean_cap_up_kw"], 1),
                "mean_cap_down_kw": round(m["mean_cap_down_kw"], 1),
            })
    i2_skill_full = skill["full_horizon"]["I2-lite (token-free)"]
    return {
        "meta": {
            "task": "T1-Nominal", "split": "test", "n_days": len(test_days),
            "seed": SEED, "soc_init": soc0,
            "market": "discrete intraday auctions (3 IDA clearings; re-plan gates="
                      + str(list(GATE_STEPS)) + ")",
            "value_channel": "physical imbalance position (metered - schedule), single-price",
            "settlement_clock": "Stage-1: 30-min ISP pre 2025-10-01, 15-min after "
                                "(test split all post-switch -> 15-min throughout)",
            "pv_in_dispatch": "perfect (optimistic-PV bound, as Exp 1-3)",
            "afrr_capacity_price": "real per-period ISP1 prices in the dataset",
            "afrr_activation": "in the physics via deliverability reservation; "
                               "synthetic activation revenue excluded from the objective",
            "degradation": "excluded from objective and metric (as Exp 1-3)",
            "i0xf0_baseline_total_eur_day": round(base, 2),
            "entsoe_token_present": False,
            "I2_status": ("built TOKEN-FREE (I2-lite): HistGradientBoosting on in-hand "
                          "features only; fitted on train (Jan-Jul), evaluated on test "
                          "(Oct-Dec). Conservative LOWER BOUND on a realistic forecaster "
                          "(omits ENTSO-E system-state features)."),
            "I2_skill_full_horizon": {k: round(v, 4) for k, v in i2_skill_full.items()},
            "vintage_approximation_flag": "I1 uses the realised imbalance lagged ~30 min "
                                          "(final != as-published provisional price)",
        },
        "cells": cells,
    }


def save_outputs(results, grid):
    (HERE / "results.json").write_text(json.dumps(results, indent=2))
    cols = ["info", "info_label", "flex", "flex_label", "total_eur_day", "dam_eur_day",
            "imbalance_eur_day", "afrr_cap_eur_day", "inday_value_eur_day",
            "capture_of_perfect_at_F", "mean_cap_up_kw", "mean_cap_down_kw"]
    with open(HERE / "results.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=cols)
        w.writeheader()
        for c in results["cells"]:
            w.writerow({k: c[k] for k in cols})
    make_heatmap(results, grid)


def make_heatmap(results, grid):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    base = results["meta"]["i0xf0_baseline_total_eur_day"]
    rows = INFOS
    M = np.full((len(rows), len(FLEXES)), np.nan)
    for i, info in enumerate(rows):
        for j, flex in enumerate(FLEXES):
            M[i, j] = grid[(info, flex)]["total_eur"] - base
    fig, ax = plt.subplots(figsize=(7.8, 6.0))
    im = ax.imshow(M, cmap="viridis", aspect="auto", origin="lower")
    ax.set_xticks(range(len(FLEXES)))
    ax.set_xticklabels([f"{f}\n{FLEX_LABEL[f]}" for f in FLEXES], fontsize=8)
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels([f"{i}\n{INFO_LABEL[i]}" for i in rows], fontsize=7)
    for i in range(len(rows)):
        for j in range(len(FLEXES)):
            if not np.isnan(M[i, j]):
                ax.text(j, i, f"{M[i, j]:+.1f}", ha="center", va="center",
                        color="w" if M[i, j] < (np.nanmax(M) * 0.6) else "k", fontsize=10)
    ax.set_xlabel("Flexibility  F"); ax.set_ylabel("Information  I")
    ax.set_title("Experiment 4: in-day value [EUR/day] above the I0xF0 corner\n"
                 "T1-Nominal, test, seed 0, discrete-IDA  (I2 = token-free I2-lite)")
    cb = fig.colorbar(im, ax=ax); cb.set_label("EUR/day above I0xF0 baseline")
    fig.tight_layout(); fig.savefig(HERE / "heatmap.png", dpi=140); plt.close(fig)
    print("Saved results.csv, results.json, heatmap.png, i2lite_skill.{csv,json}")


def print_interaction(results):
    g = {(c["info"], c["flex"]): c for c in results["cells"]}
    print("\nIn-day value [EUR/day above I0xF0]:")
    print("        " + "".join(f"{f:>12}" for f in FLEXES))
    for info in INFOS:
        line = f"  {info:5}"
        for flex in FLEXES:
            v = g.get((info, flex), {}).get("inday_value_eur_day")
            line += f"{(v if v is not None else float('nan')):>12.2f}"
        print(line)
    print("\ncapture_of_perfect_at_F:")
    print("        " + "".join(f"{f:>12}" for f in FLEXES))
    for info in INFOS:
        line = f"  {info:5}"
        for flex in FLEXES:
            v = g.get((info, flex), {}).get("capture_of_perfect_at_F")
            line += f"{(v if v is not None else float('nan')):>12.4f}"
        print(line)


if __name__ == "__main__":
    main()
