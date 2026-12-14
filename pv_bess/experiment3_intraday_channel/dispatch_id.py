"""Experiment 3 - in-day dispatch of the reserved battery against the INTRADAY
MARKET price price_id (env._idp), using the genuine rev1 settlement channel.

SETTLEMENT (Part 0 finding, from pv_bess_gym/models/settlement.py):
  scheduled_signed = dam_position + id_adjustment
  dam_eur       = dam_kwh * price_dam
  id_eur        = id_adjustment_kwh * price_id        <-- the intraday channel
  imbalance_eur = (metered - scheduled) * price_imb
So an intraday position adjustment IS settled at price_id in rev1: price_id is a
REAL settlement channel, not an extension. We route the reserved battery's in-day
deviation delta = metered - S_f through the id leg (declare id_adjustment = delta),
so it earns price_id * delta and the imbalance leg stays ~0 (battery physically
delivers the committed-plus-intraday position). This is exactly the rev1 id leg.

    id_channel_eur = sum_t  (dt/1000) * price_id[t] * (metered[t] - S_f[t])

This mirrors Exp 1/2's reserved-battery LP, with price_id substituted for the
imbalance price as both the decision price and the settlement price. The ceiling,
floor and capture framing are identical to Exp 2 so the two channels are directly
comparable.

Policies:
  perfect     : open-loop LP against realized price_id  (ceiling; decide = settle).
  floor       : reserved battery idle (no intraday trade); id_channel_eur ~ 0.
  clim        : CAUSAL, DAM + TRAIN climatological spread. Fixed within-day profile
                (uses only D-1 info) => receding == open-loop (Exp-2 equivalence),
                solved once per day.
  persist     : CAUSAL receding-horizon MPC, persists the last OBSERVED spread onto
                the known DAM curve (uses price_id observability).
  learned     : CAUSAL receding-horizon MPC, iterated GBT spread forecast.

No repo source modified; reuses Exp-1 build_scaled_plan.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import cvxpy as cp

HERE = Path(__file__).resolve().parent
EXP1 = HERE.parent / "experiment1_flexibility_value"
if str(EXP1) not in sys.path:
    sys.path.insert(0, str(EXP1))

from flex_experiment import build_scaled_plan  # noqa: E402  (Exp-1 reuse)


def _phys(env):
    L = env.episode_len
    dt = float(env.market.dt_h)
    bat, grid = env.plant.battery, env.plant.grid
    return dict(
        L=L, dt=dt,
        P=float(bat.p_pcs_kw),
        eta=float(np.clip(bat.eta_nom, 0.85, 0.995)),
        sd=1.0 - bat.self_discharge_per_day * (dt / 24.0),
        usable=(bat.soc_max - bat.soc_min) * bat.e_max_kwh,
        soc_min=bat.soc_min, e_max=bat.e_max_kwh,
        loss=float(grid.loss_frac),
        cap_exp=float(grid.export_cap_kw), cap_imp=float(grid.import_cap_kw),
        k=dt / 1000.0,
    )


def open_loop_lp(env, gi, S_f, p_plan, f, soc0, price_hat, price_settle):
    """Open-loop reserved-battery LP: decide against price_hat (len L, fixed within
    day), settle the resulting deviation at price_settle. Returns id_channel_eur
    (deviation priced at price_settle) and dam_eur."""
    p = _phys(env); L = p["L"]; dt = p["dt"]; k = p["k"]
    pv = env._pv_act[gi]
    S = np.asarray(S_f, float)[:L]; pp = np.asarray(p_plan, float)[:L]
    ph = np.asarray(price_hat, float)[:L]
    ph = np.where(np.isfinite(ph), ph, np.nanmean(ph[np.isfinite(ph)]))
    ps = np.asarray(price_settle, float)[:L]

    res_cap = f * p["usable"]; res_p = f * p["P"]
    er0 = f * (soc0 - p["soc_min"]) * p["e_max"]
    q_dis = cp.Variable(L, nonneg=True); q_ch = cp.Variable(L, nonneg=True)
    er = cp.Variable(L + 1); exp = cp.Variable(L, nonneg=True); imp = cp.Variable(L, nonneg=True)
    curt = cp.Variable(L, nonneg=True)
    q = q_dis - q_ch
    net = pv + pp + q - curt
    metered = (1.0 - p["loss"]) * exp - (1.0 + p["loss"]) * imp
    cons = [er[0] == er0, er >= 0.0, er <= res_cap,
            er[1:] == p["sd"] * (er[:-1] - (dt / p["eta"]) * q_dis + (dt * p["eta"]) * q_ch),
            q_dis + q_ch <= res_p, exp - imp == net,
            exp <= p["cap_exp"], imp <= p["cap_imp"], curt <= pv]
    # decide: maximize channel revenue on the deviation (metered - S) priced at price_hat
    prob = cp.Problem(cp.Maximize(k * ph @ (metered - S)), cons)
    prob.solve(solver=cp.CLARABEL)
    if exp.value is None:
        prob.solve(solver=cp.ECOS)
    metered_v = (1.0 - p["loss"]) * exp.value - (1.0 + p["loss"]) * imp.value
    dam_rev = float(np.sum(k * env._dam[gi] * S))
    id_rev = float(np.sum(k * ps * (metered_v - S)))      # settle deviation at price_settle
    return {"dam_eur": dam_rev, "id_channel_eur": id_rev,
            "reserved_throughput_kwh": float(np.sum(np.abs(q.value)) * dt)}


def floor_dispatch(env, gi, S_f, p_plan, price_settle):
    """Reserved battery idle (no intraday trade). Residual deviation = cap curtailment
    only, priced at price_settle (near-zero channel revenue)."""
    p = _phys(env); k = p["k"]
    pv = env._pv_act[gi]; S = np.asarray(S_f, float); pp = np.asarray(p_plan, float)[:len(gi)]
    net_pre = pv + pp
    curt = np.maximum(net_pre - p["cap_exp"], 0.0)
    net_c = net_pre - curt
    exp_v = np.clip(net_c, 0.0, p["cap_exp"]); imp_v = np.clip(-net_c, 0.0, p["cap_imp"])
    metered = (1.0 - p["loss"]) * exp_v - (1.0 + p["loss"]) * imp_v
    dam_rev = float(np.sum(k * env._dam[gi] * S))
    id_rev = float(np.sum(k * np.asarray(price_settle, float) * (metered - S)))
    return {"dam_eur": dam_rev, "id_channel_eur": id_rev}


def receding_mpc(env, gi, S_f, p_plan, f, soc0, idp_hat_fn, price_settle):
    """Receding-horizon reserved-battery MPC. At each step t it re-solves [t, L)
    against the forward price_id forecast idp_hat_fn(t) (which may use price_id
    observed up to t-1), applies the first step, advances SoC, and settles the
    realized deviation at price_settle (realized price_id)."""
    p = _phys(env); L = p["L"]; dt = p["dt"]; k = p["k"]
    pv = env._pv_act[gi]; S = np.asarray(S_f, float)[:L]; pp = np.asarray(p_plan, float)[:L]
    ps = np.asarray(price_settle, float)[:L]
    er_now = f * (soc0 - p["soc_min"]) * p["e_max"]
    metered_applied = np.zeros(L); q_applied = np.zeros(L)
    for t in range(L):
        H = L - t
        q_dis = cp.Variable(H, nonneg=True); q_ch = cp.Variable(H, nonneg=True)
        er = cp.Variable(H + 1); exp = cp.Variable(H, nonneg=True); imp = cp.Variable(H, nonneg=True)
        curt = cp.Variable(H, nonneg=True)
        q = q_dis - q_ch
        net = pv[t:] + pp[t:] + q - curt
        metered = (1.0 - p["loss"]) * exp - (1.0 + p["loss"]) * imp
        ih = np.asarray(idp_hat_fn(t), float)[:H]
        ih = np.where(np.isfinite(ih), ih, np.nanmean(ih[np.isfinite(ih)]))
        cons = [er[0] == er_now, er >= 0.0, er <= f * p["usable"],
                er[1:] == p["sd"] * (er[:-1] - (dt / p["eta"]) * q_dis + (dt * p["eta"]) * q_ch),
                q_dis + q_ch <= f * p["P"], exp - imp == net,
                exp <= p["cap_exp"], imp <= p["cap_imp"], curt <= pv[t:]]
        prob = cp.Problem(cp.Maximize(k * ih @ (metered - S[t:])), cons)
        try:
            prob.solve(solver=cp.CLARABEL)
        except Exception:
            pass
        if exp.value is None:
            try:
                prob.solve(solver=cp.ECOS)
            except Exception:
                pass
        if exp.value is None:
            net0 = pv[t] + pp[t]; c0 = max(net0 - p["cap_exp"], 0.0); nc = net0 - c0
            m0 = (1.0 - p["loss"]) * min(max(nc, 0.0), p["cap_exp"]) - (1.0 + p["loss"]) * min(max(-nc, 0.0), p["cap_imp"])
            qv = 0.0
        else:
            qv = float((q_dis.value - q_ch.value)[0])
            m0 = (1.0 - p["loss"]) * exp.value[0] - (1.0 + p["loss"]) * imp.value[0]
        metered_applied[t] = m0; q_applied[t] = qv
        er_now = p["sd"] * (er_now - (dt / p["eta"]) * max(qv, 0.0) + (dt * p["eta"]) * max(-qv, 0.0))
    dam_rev = float(np.sum(k * env._dam[gi] * S))
    id_rev = float(np.sum(k * ps * (metered_applied - S)))
    return {"dam_eur": dam_rev, "id_channel_eur": id_rev,
            "reserved_throughput_kwh": float(np.sum(np.abs(q_applied)) * dt)}
