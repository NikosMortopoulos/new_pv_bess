"""Experiment 5 - Regime-aware probabilistic I2 controller. Full driver.

Deliverables (brief):
  A  corrected point-forecast I2 (imbalance lags >=75 min, W6 excluded) -> skill
     tau/MAE/R2 and the I2 factorial row (F1,F2).
  B1 calibrated 3-class regime classifier (SHORT/NEUTRAL/LONG).
  B2 per-regime conditional pi_IMB distributions (train).
  B3 regime-aware controllers (expected-value and CVaR) through F1,F2.
  B4 economic comparison: regime-aware vs corrected point vs DAM-proxy floor.
  C  evaluation: per-class precision/recall + confusion, calibration (Brier/ECE +
     reliability), extreme-event (top-decile |pi_IMB| days), decision-weighted
     economic loss.

Dispatch is run at two cadences: coarse (0,32,64) = Experiment-4 discrete-IDA
(directly comparable to the stated baselines) and fine (every 4 steps ~ 60 min) =
realistic rolling ~T-70 intraday re-positioning (the forecaster's native horizon).
Reserve-deliverability guard, single-price settlement clock, aFRR-capacity-only
objective and perfect-PV dispatch are IDENTICAL to Experiment 4.  No repo source
modified; nothing pushed.
"""
from __future__ import annotations

import csv
import json
import sys
import time
from pathlib import Path

import numpy as np
from scipy.stats import kendalltau

sys.path.insert(0, str(Path(__file__).resolve().parent))
from pv_bess_gym.benchmark.tasks import make_task_env, load_protocol, split_days

import controller as C   # inserts the Experiment-4 harness path
import harness as H
from features import FeatureSpace, GATE_STEPS
from point_forecaster import PointForecaster
from regime_classifier import RegimeModel, label_from_SI, CLASSES

HERE = Path(__file__).resolve().parent
XLSX = str(HERE.parent / "System_Imbalance_Forecasting_Sensitivity_Analysis_Data_2025.xlsx")
SEED = 0
FLEXES = ["F0", "F1", "F2"]
COARSE = (0, 32, 64)
FINE = tuple(range(0, 96, 4))
LAM, ALPHA = 0.5, 0.5     # CVaR risk weight / tail level (documented)


def metrics(y, yh):
    y = np.asarray(y, float); yh = np.asarray(yh, float)
    m = ~np.isnan(y) & ~np.isnan(yh); y, yh = y[m], yh[m]
    mae = float(np.mean(np.abs(y - yh)))
    ssr = float(np.sum((y - yh) ** 2)); sst = float(np.sum((y - y.mean()) ** 2))
    r2 = 1.0 - ssr / sst if sst > 0 else float("nan")
    tau = float(kendalltau(y, yh).statistic)
    return {"MAE": round(mae, 3), "R2": round(r2, 4), "KendallTau": round(tau, 4)}


def main():
    t0 = time.time()
    proto = load_protocol()
    env = make_task_env("T1-Nominal", protocol=proto)
    soc0 = float(proto["episode"]["soc_init"])
    L = env.episode_len
    train = split_days(env, "train", proto)
    test = split_days(env, "test", proto)
    alld = list(range(len(env.day_starts)))

    def mon(d):
        return env._ts[env.day_start_index(d)].month
    valid = [d for d in alld if d not in set(train) and d not in set(test) and mon(d) in (8, 9)]
    print(f"train={len(train)} valid(Aug-Sep)={len(valid)} test={len(test)} L={L} soc0={soc0}")

    fs = FeatureSpace(env, L, XLSX)
    pf = PointForecaster(fs).fit(train, env.day_start_index)
    rm = RegimeModel(fs).fit(train, valid, env.day_start_index)
    print(f"fitted pf+rm [{time.time()-t0:.1f}s] coverage={fs.coverage:.4f}")

    # -------------------- skill (deliverable A) -------------------- #
    Xte, yte, Gte = fs.build_samples(test, env.day_start_index, target="price")
    dam_te = fs.dam[Gte]
    pred_gate = pf.model.predict(Xte)
    # I1 lagged-persistence proxy (DAM + gate anchor spread), climatology
    # per-step native T-70 skill
    ys, ps, ds = [], [], []
    for d in test:
        s = env.day_start_index(d)
        for t in range(L):
            X, Gt = fs.block_features(s, t, t + 1)
            ys.append(fs.imb[Gt[0]]); ps.append(pf.model.predict(X)[0]); ds.append(fs.dam[Gt[0]])
    ys, ps, ds = map(np.array, (ys, ps, ds))
    skill = {
        "gate_anchored_dispatch": {
            "point_forecast_I2": metrics(yte, pred_gate),
            "DAM_proxy_I0": metrics(yte, dam_te),
            "n": int(len(yte)),
        },
        "native_T70_per_step": {
            "point_forecast_I2": metrics(ys, ps),
            "DAM_proxy_I0": metrics(ys, ds),
            "n": int(len(ys)),
        },
        "note": ("gate_anchored = the price_hat the 8h-block dispatch actually sees "
                 "(anchor broadcast across the block); native_T70 = each step forecast "
                 "from its own >=75-min anchor (lead=0). Target = settled pi_IMB EUR/MWh."),
    }
    print("A skill gate-anchored:", skill["gate_anchored_dispatch"]["point_forecast_I2"],
          "| DAM", skill["gate_anchored_dispatch"]["DAM_proxy_I0"])
    print("A skill native T-70 :", skill["native_T70_per_step"]["point_forecast_I2"],
          "| DAM", skill["native_T70_per_step"]["DAM_proxy_I0"])

    # -------------------- per-day cache -------------------- #
    cache = {}
    for d in test:
        obs, _ = env.reset(options={"day": int(d), "soc_init": soc0, "activation_seed": SEED})
        plan = H.build_scaled_plan(env, obs, 1.0)
        s = env.day_start_index(d); gi = np.arange(s, s + L)
        cache[d] = {
            "gi": gi, "S": np.asarray(plan["schedule"], float)[:L],
            "cap_up0": float(plan["cap_up"]), "cap_down0": float(plan["cap_down"]),
            "imb": np.asarray(env._imb[gi], float), "dam": np.asarray(env._dam[gi], float),
            "cup": np.asarray(env._cup[gi], float), "cdn": np.asarray(env._cdn[gi], float),
        }
    print(f"cache built [{time.time()-t0:.1f}s]")

    # -------------------- factorial grid -------------------- #
    # price/proba block callbacks bound to absolute day_start
    def dam_fn(dstart, g): return fs.dam[dstart + g: dstart + L]
    def perf_fn(dstart, g): return fs.imb[dstart + g: dstart + L]
    def pt_fn(dstart, g): return pf.predict_block(dstart, g)
    def pr_fn(dstart, g): return rm.predict_proba_block(dstart, g)

    ROWS = ["I0_DAM", "I3_perfect", "I2_point", "I2_regEV", "I2_regCVaR"]

    def run_cell(row, flex, gates):
        acc = {k: [] for k in ("dam_eur", "imbalance_eur", "afrr_cap_eur", "total_eur",
                                "open_throughput_kwh", "mean_cap_up_kw", "mean_cap_down_kw")}
        for d in test:
            c = cache[d]
            a = (env, c["gi"], c["S"], soc0, flex)
            z = (c["imb"], c["dam"], c["cup"], c["cdn"], c["cap_up0"], c["cap_down0"], gates)
            if row == "I0_DAM":
                # full-info single-solve (cadence-invariant); reproduces brief anchors exactly
                r = H.dispatch_day(env, c["gi"], c["S"], soc0, flex, "I0",
                                   c["imb"], c["dam"], c["cup"], c["cdn"], c["cap_up0"], c["cap_down0"])
            elif row == "I3_perfect":
                r = H.dispatch_day(env, c["gi"], c["S"], soc0, flex, "I3",
                                   c["imb"], c["dam"], c["cup"], c["cdn"], c["cap_up0"], c["cap_down0"])
            elif row == "I2_point":
                r = C.dispatch_point(*a, pt_fn, *z)
            elif row == "I2_regEV":
                r = C.dispatch_regime_ev(*a, pr_fn, rm.delta, *z)
            else:
                r = C.dispatch_regime_cvar(*a, pr_fn, rm.delta, *z[:-1], gates, lam=LAM, alpha=ALPHA)
            for k in acc:
                acc[k].append(r[k])
        return {k: float(np.mean(v)) for k, v in acc.items()}

    grids = {}
    for cad_name, gates in [("coarse", COARSE), ("fine", FINE)]:
        grid = {}
        for flex in FLEXES:
            for row in ROWS:
                tf = time.time()
                grid[(row, flex)] = run_cell(row, flex, gates)
                m = grid[(row, flex)]
                print(f"  [{cad_name}] {row:11s} x {flex}: total={m['total_eur']:8.2f} "
                      f"imb={m['imbalance_eur']:+8.2f} cap={m['afrr_cap_eur']:6.1f} [{time.time()-tf:.1f}s]")
        grids[cad_name] = grid
    print(f"grids done [{time.time()-t0:.1f}s]")

    # -------------------- assemble economics (B4) -------------------- #
    corner = grids["coarse"][("I0_DAM", "F0")]["total_eur"]
    econ = assemble_econ(grids, corner)
    # -------------------- evaluation (C) -------------------- #
    evalC = evaluate_C(fs, rm, pf, test, env, cache, corner, grids)

    results = {
        "meta": {
            "task": "T1-Nominal", "split": "test (Oct-Dec 2025)", "n_days": len(test),
            "train": "Jan-Jul 2025", "valid_calibration": "Aug-Sep 2025", "seed": SEED,
            "soc_init": soc0, "i0xf0_corner_total_eur_day": round(corner, 2),
            "coarse_gates": list(COARSE), "fine_gates_step": 4,
            "regime_thresholds_SI": {"lo_tercile": round(rm.thr_lo, 2), "hi_tercile": round(rm.thr_hi, 2)},
            "regime_delta_spread": {k: round(v, 3) for k, v in rm.delta.items()},
            "cvar_lambda": LAM, "cvar_alpha": ALPHA,
            "settlement": "single-price, Stage-1 clock (test all 15-min)",
            "afrr": "capacity from ISP1 in objective; synthetic activation excluded",
            "feature_coverage": round(fs.coverage, 4), "n_features": len(fs.feat_names),
        },
        "A_skill": skill,
        "B2_conditional_price": rm.cond,
        "B4_economics": econ,
        "C_evaluation": evalC,
    }
    (HERE / "results.json").write_text(json.dumps(results, indent=2))
    write_csv(econ)
    print(f"\nTotal {time.time()-t0:.1f}s")
    return results


def assemble_econ(grids, corner):
    out = {}
    for cad in ("coarse", "fine"):
        g = grids[cad]
        rows = []
        for flex in ("F1", "F2"):
            ceil = g[("I3_perfect", flex)]["total_eur"] - corner
            floor = g[("I0_DAM", flex)]["total_eur"] - corner
            for row in ["I0_DAM", "I2_point", "I2_regEV", "I2_regCVaR", "I3_perfect"]:
                tot = g[(row, flex)]["total_eur"]
                above = tot - corner
                rows.append({
                    "cadence": cad, "flex": flex, "row": row,
                    "total_eur_day": round(tot, 2),
                    "eur_day_above_corner": round(above, 2),
                    "capture_pct_of_ceiling": round(above / ceil, 4) if abs(ceil) > 1e-6 else None,
                    "clears_DAM_floor": bool(above > floor + 1e-6),
                    "imbalance_eur_day": round(g[(row, flex)]["imbalance_eur"], 2),
                    "afrr_cap_eur_day": round(g[(row, flex)]["afrr_cap_eur"], 2),
                })
        out[cad] = {"ceiling_F1": round(g[("I3_perfect", "F1")]["total_eur"] - corner, 2),
                    "ceiling_F2": round(g[("I3_perfect", "F2")]["total_eur"] - corner, 2),
                    "floor_F1": round(g[("I0_DAM", "F1")]["total_eur"] - corner, 2),
                    "floor_F2": round(g[("I0_DAM", "F2")]["total_eur"] - corner, 2),
                    "rows": rows}
    return out


def evaluate_C(fs, rm, pf, test, env, cache, corner, grids):
    from sklearn.metrics import confusion_matrix, precision_recall_fscore_support, brier_score_loss
    Xte, yte, Gte = fs.build_samples(test, env.day_start_index, target="price")
    ycls = label_from_SI(fs.SI[Gte], rm.thr_lo, rm.thr_hi)
    m = ycls >= 0
    Xg, yg, Gg = Xte[m], ycls[m], Gte[m]
    proba = rm.predict_proba_X(Xg)
    yhat = proba.argmax(1)

    cm = confusion_matrix(yg, yhat, labels=[0, 1, 2]).tolist()
    prec, rec, f1, supp = precision_recall_fscore_support(yg, yhat, labels=[0, 1, 2], zero_division=0)
    per_class = {CLASSES[i]: {"precision": round(float(prec[i]), 4), "recall": round(float(rec[i]), 4),
                              "f1": round(float(f1[i]), 4), "support": int(supp[i])} for i in range(3)}
    acc = float(np.mean(yhat == yg))

    # calibration: one-vs-rest Brier + ECE per class
    calib = {}
    for i, name in enumerate(CLASSES):
        p = proba[:, i]; y = (yg == i).astype(int)
        brier = float(brier_score_loss(y, p))
        bins = np.linspace(0, 1, 11); idx = np.clip(np.digitize(p, bins) - 1, 0, 9)
        ece = 0.0; rel = []
        for b in range(10):
            sel = idx == b
            if sel.sum() == 0:
                continue
            conf = float(p[sel].mean()); frac = float(y[sel].mean()); w = sel.mean()
            ece += w * abs(conf - frac); rel.append([round(conf, 3), round(frac, 3), int(sel.sum())])
        calib[name] = {"brier": round(brier, 4), "ece": round(float(ece), 4), "reliability": rel}

    # extreme-event: top-decile |pi_IMB| DAYS by mean |pi| and by daily spread range
    day_absmean, day_spread = {}, {}
    for d in test:
        c = cache[d]
        day_absmean[d] = float(np.mean(np.abs(c["imb"])))
        day_spread[d] = float(np.max(c["imb"] - c["dam"]) - np.min(c["imb"] - c["dam"]))
    thr_abs = np.quantile(list(day_absmean.values()), 0.9)
    thr_spr = np.quantile(list(day_spread.values()), 0.9)
    tail_days_abs = [d for d in test if day_absmean[d] >= thr_abs]
    tail_days_spr = [d for d in test if day_spread[d] >= thr_spr]

    # classifier accuracy on tail-abs steps
    tail_set = set(tail_days_abs)
    step_day = np.repeat([d for d in test], 0)  # placeholder
    # recompute per-sample day membership for gate samples
    gates = [g for g in GATE_STEPS if g < fs.L]
    day_of_sample = []
    for d in test:
        for ig, g in enumerate(gates):
            nxt = gates[ig + 1] if ig + 1 < len(gates) else fs.L
            day_of_sample.extend([d] * (nxt - g))
    day_of_sample = np.array(day_of_sample)[m]
    tail_mask = np.array([d in tail_set for d in day_of_sample])
    acc_tail = float(np.mean(yhat[tail_mask] == yg[tail_mask])) if tail_mask.sum() else None

    # economic capture on tail days (fine cadence): regime-CVaR vs point vs floor, F2
    def tail_total(row, days, gates_):
        vals = []
        for d in days:
            c = cache[d]; a = (env, c["gi"], c["S"], 0.5, "F2")
            z = (c["imb"], c["dam"], c["cup"], c["cdn"], c["cap_up0"], c["cap_down0"], gates_)
            if row == "I0_DAM":
                r = H.dispatch_day(env, c["gi"], c["S"], 0.5, "F2", "I0",
                                   c["imb"], c["dam"], c["cup"], c["cdn"], c["cap_up0"], c["cap_down0"])
            elif row == "I3_perfect":
                r = H.dispatch_day(env, c["gi"], c["S"], 0.5, "F2", "I3",
                                   c["imb"], c["dam"], c["cup"], c["cdn"], c["cap_up0"], c["cap_down0"])
            elif row == "I2_point":
                r = C.dispatch_point(*a, (lambda ds, g: pf.predict_block(ds, g)), *z)
            else:
                r = C.dispatch_regime_cvar(*a, (lambda ds, g: rm.predict_proba_block(ds, g)),
                                           rm.delta, *z[:-1], gates_, lam=LAM, alpha=ALPHA)
            vals.append(r["total_eur"])
        return float(np.mean(vals))

    tail_econ = {}
    for row in ["I0_DAM", "I2_point", "I2_regCVaR", "I3_perfect"]:
        tail_econ[row] = round(tail_total(row, tail_days_abs, FINE) - corner, 2)

    # decision-weighted economic loss: per-MWh P&L of acting on predicted vs true regime
    dvec = np.array([rm.delta["LONG"], rm.delta["NEUTRAL"], rm.delta["SHORT"]])
    spread_real = fs.imb[Gg] - fs.dam[Gg]
    sign_pred = np.sign(dvec[yhat]); sign_true = np.sign(dvec[yg])
    pnl_pred = sign_pred * spread_real
    pnl_oracle = sign_true * spread_real
    dw_loss = float(np.mean(np.maximum(0.0, pnl_oracle - pnl_pred)))
    dw_loss_signed = float(np.mean(pnl_oracle - pnl_pred))

    return {
        "n_samples": int(m.sum()), "accuracy": round(acc, 4),
        "confusion_matrix_rows_true_LONG_NEU_SHORT": cm,
        "per_class": per_class, "calibration": calib,
        "extreme_event": {
            "tail_days_top10pct_abs_pi": len(tail_days_abs),
            "tail_days_top10pct_spread": len(tail_days_spr),
            "classifier_accuracy_on_tail_steps": round(acc_tail, 4) if acc_tail else None,
            "tail_econ_eur_day_above_corner_F2_fine": tail_econ,
        },
        "decision_weighted_loss_eur_per_mwh": {
            "mean_regret_vs_oracle": round(dw_loss, 3),
            "mean_signed_gap_vs_oracle": round(dw_loss_signed, 3),
            "note": ("per-MWh imbalance P&L of a unit open position taking the sign of the "
                     "predicted regime's mean spread vs the SI-true regime's; regret = "
                     "max(0, oracle - pred) weighted by realised |spread|."),
        },
    }


def write_csv(econ):
    with open(HERE / "results.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["cadence", "flex", "row", "total_eur_day", "eur_day_above_corner",
                    "capture_pct_of_ceiling", "clears_DAM_floor", "imbalance_eur_day",
                    "afrr_cap_eur_day"])
        for cad in ("coarse", "fine"):
            for r in econ[cad]["rows"]:
                w.writerow([r["cadence"], r["flex"], r["row"], r["total_eur_day"],
                            r["eur_day_above_corner"], r["capture_pct_of_ceiling"],
                            r["clears_DAM_floor"], r["imbalance_eur_day"], r["afrr_cap_eur_day"]])


if __name__ == "__main__":
    main()
