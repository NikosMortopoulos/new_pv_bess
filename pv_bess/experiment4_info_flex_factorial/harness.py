"""Experiment 4 - Information x Flexibility factorial harness.

Fixed market M = discrete intraday auctions (the 3 IDA clearings): the in-day
plan is revised only at a small set of discrete gate steps, NOT continuously
(contrast Exp 3's rolling-60-min proxy). The in-day VALUE channel under test is
the physical imbalance position (metered - committed schedule), settled at the
realised imbalance price (single-price). The Information axis is about the
UNOBSERVABLE in-day imbalance signal; monetising the observable IDA price_id leg
was Exp 3.

Factor I (what the in-day dispatcher knows about the imbalance price):
  I0 none    : DAM price used as the in-day proxy (static, known D-1).  rev1.
  I1 lag     : provisional-at-lag (APPROX). Causal receding solve at the discrete
               IDA gates; at gate g it observes the realised imbalance with a
               ~30-min lag (imb[g-2]) and persists the last observed imbalance-DAM
               spread onto the DAM curve for the forward horizon. Vintage approx:
               the as-published provisional price differs from the final one.
  I3 perfect : perfect imbalance-price foresight (the V-imb ceiling; = Exp 1).

Factor F (flexibility), with the Stage-1 deliverability guard (doc 8.1-A):
  F0 strict  : balanced + strict reserve. schedule == metered (no open position);
               the committed aFRR band is held. In-day imbalance value ~ 0.
  F1 open    : open commercial position; the battery may deviate from schedule,
               BUT the committed aFRR band must stay DELIVERABLE from the CURRENT
               SoC at every step (energy headroom + power headroom), never met by
               relying on a future trade. aFRR band = daily scalar.
  F2 per-MTU : F1 + the aFRR band (cap_up, cap_down) is offered per Dispatch
               Period (a vector), re-offerable each MTU, co-optimised with the
               open position against the ISP1 capacity prices.

Stage-1 settlement clock: the imbalance volume (metered - scheduled) is aggregated
over the settlement interval in force on the delivery date BEFORE pricing -- 30
min before 1 Oct 2025, 15 min after. (The T1-Nominal test split is 2025-10-01..
12-31, so every test day uses the native 15-min ISP and the aggregation is inert
here; the clock is implemented for generality.) Single-price imbalance is kept.
aFRR activation stays in the physics via the deliverability reservation but its
(synthetic) revenue is OUT of the optimised objective.

No repo source modified; reuses Exp-1 build_scaled_plan.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import cvxpy as cp

HERE = Path(__file__).resolve().parent
EXP1 = HERE.parent / "experiment1_flexibility_value"
if str(EXP1) not in sys.path:
    sys.path.insert(0, str(EXP1))
from flex_experiment import build_scaled_plan  # noqa: E402  (Exp-1 reuse)

# Reserve constants replicated from DayAheadMPCConfig defaults (not imported to
# avoid coupling); must match day_ahead_baselines.DayAheadMPCConfig.
RESERVE_MAX_FRACTION = 0.50
RESERVE_SOC_BUFFER_FRACTION = 0.08
RESERVE_SUSTAIN_HOURS = 0.50

SWITCH = pd.Timestamp("2025-10-01")          # 30-min ISP before, 15-min on/after
LAG_STEPS = 2                                 # ~30-min provisional lag for I1
GATE_STEPS = (0, 32, 64)                      # discrete IDA re-plan cadence (00/08/16h)


def phys(env):
    bat, grid = env.plant.battery, env.plant.grid
    dt = float(env.market.dt_h)
    return dict(
        L=int(env.episode_len), dt=dt,
        P=float(bat.p_pcs_kw),
        eta=float(np.clip(bat.eta_nom, 0.85, 0.995)),
        sd=1.0 - bat.self_discharge_per_day * (dt / 24.0),
        e_min=bat.soc_min * bat.e_max_kwh,
        e_max=bat.soc_max * bat.e_max_kwh,
        e_max_kwh=bat.e_max_kwh, soc_min=bat.soc_min,
        loss=float(grid.loss_frac),
        cap_exp=float(grid.export_cap_kw), cap_imp=float(grid.import_cap_kw),
        buffer=RESERVE_SOC_BUFFER_FRACTION * bat.e_max_kwh,
        sustain_h=max(dt, RESERVE_SUSTAIN_HOURS),
        reserve_cap_kw=RESERVE_MAX_FRACTION * float(bat.p_pcs_kw),
        k=dt / 1000.0,
    )


def settlement_interval_steps(env, gi) -> np.ndarray:
    """Number of 15-min steps per settlement interval for each step (2 pre-Oct, 1 after)."""
    ts = env._ts[gi]
    naive = ts.tz_localize(None) if ts.tz is not None else ts
    size = np.where(np.asarray(naive) < np.datetime64(SWITCH), 2, 1).astype(int)
    return size


def imbalance_eur_clock(metered, S, imb, dt, interval_size):
    """Single-price imbalance EUR with the Stage-1 settlement clock.

    Aggregate (metered - S) over each settlement interval, then price the net
    volume at the interval's imbalance price (mean of the 15-min prices in it).
    """
    dev = (np.asarray(metered, float) - np.asarray(S, float))
    L = len(dev)
    total = 0.0
    t = 0
    while t < L:
        n = int(interval_size[t]) if t < len(interval_size) else 1
        n = max(1, min(n, L - t))
        vol_kwh = float(np.sum(dev[t:t + n]) * dt)           # aggregate BEFORE pricing
        price = float(np.mean(imb[t:t + n]))                 # ISP price (constant within a 15-min ISP)
        total += (vol_kwh / 1000.0) * price
        t += n
    return total


def _solve(prob):
    try:
        prob.solve(solver=cp.CLARABEL)
    except Exception:
        pass
    if prob.status not in (cp.OPTIMAL, cp.OPTIMAL_INACCURATE):
        try:
            prob.solve(solver=cp.ECOS)
        except Exception:
            pass


def _block_lp(p, pv, S, price_hat, e_start, cap_up, cap_down, per_mtu,
              cup=None, cdn=None, track=False):
    """Solve the dispatch LP over a block [0, H).

    per_mtu False: cap_up/cap_down are fixed scalars (F0/F1).
    per_mtu True : cap_up/cap_down are per-step variables bounded by reserve_cap_kw
                   (F2), co-optimised with the open position against cup/cdn.
    track True   : F0 -- minimise |metered - S| (strict balanced), band fixed.
    Returns realised metered (len H), q (len H), chosen cap_up/cap_down (len H),
    and the end energy.
    """
    H = len(pv)
    dt, eta, sd = p["dt"], p["eta"], p["sd"]
    k = p["k"]
    q_dis = cp.Variable(H, nonneg=True)
    q_ch = cp.Variable(H, nonneg=True)
    er = cp.Variable(H + 1)
    exp = cp.Variable(H, nonneg=True)
    imp = cp.Variable(H, nonneg=True)
    curt = cp.Variable(H, nonneg=True)
    q = q_dis - q_ch
    net = pv + q - curt
    metered = (1.0 - p["loss"]) * exp - (1.0 + p["loss"]) * imp

    if per_mtu:
        cu = cp.Variable(H, nonneg=True)
        cd = cp.Variable(H, nonneg=True)
        band_cons = [cu <= p["reserve_cap_kw"], cd <= p["reserve_cap_kw"]]
    else:
        cu = np.full(H, float(cap_up))
        cd = np.full(H, float(cap_down))
        band_cons = []

    cons = [
        er[0] == e_start, er >= p["e_min"], er <= p["e_max"],
        er[1:] == sd * (er[:-1] - (dt / eta) * q_dis + (dt * eta) * q_ch),
        exp - imp == net, exp <= p["cap_exp"], imp <= p["cap_imp"], curt <= pv,
        # power deliverability: open position + committed band fits in the PCS
        q_dis + cu <= p["P"], q_ch + cd <= p["P"],
        # energy deliverability: the band is sustainable from the CURRENT SoC
        er[:-1] >= p["e_min"] + p["buffer"] + (p["sustain_h"] / eta) * cu,
        er[:-1] <= p["e_max"] - p["buffer"] - (p["sustain_h"] * eta) * cd,
    ] + band_cons

    if track:
        dev = cp.Variable(H, nonneg=True)
        cons += [dev >= metered - S, dev >= S - metered]
        obj = cp.Maximize(-k * cp.sum(dev))
    else:
        rev = k * price_hat @ (metered - S)
        if per_mtu:
            rev = rev + k * (cup @ cu + cdn @ cd)      # capacity revenue co-optimised
        obj = cp.Maximize(rev)

    prob = cp.Problem(obj, cons)
    _solve(prob)
    if exp.value is None:                               # infeasible fallback: hold plan
        m = np.clip(pv, 0.0, p["cap_exp"]) * (1.0 - p["loss"])
        return m, np.zeros(H), np.full(H, float(cap_up)), np.full(H, float(cap_down)), e_start
    metered_v = (1.0 - p["loss"]) * exp.value - (1.0 + p["loss"]) * imp.value
    cu_v = cu.value if per_mtu else cu
    cd_v = cd.value if per_mtu else cd
    return metered_v, (q_dis.value - q_ch.value), np.asarray(cu_v), np.asarray(cd_v), float(er.value[-1])


def dispatch_day(env, gi, S, soc0, flex, info, imb, dam, cup, cdn, cap_up0, cap_down0):
    """Run one I x F cell for one day. Returns settled EUR components.

    flex in {"F0","F1","F2"}; info in {"I0","I1","I3"}.
    Settlement always at realised imb (with the Stage-1 clock). The decision
    price_hat follows the information level; for I1 the plan is re-solved only at
    the discrete IDA gates (causal, 30-min lag).
    """
    p = phys(env)
    L = p["L"]
    pv = np.asarray(env._pv_act[gi], float)[:L]
    S = np.asarray(S, float)[:L]
    e0 = float(soc0 * p["e_max_kwh"])
    e0 = float(np.clip(e0, p["e_min"], p["e_max"]))
    per_mtu = (flex == "F2")
    track = (flex == "F0")

    if track:
        metered, q, cu, cd, _ = _block_lp(p, pv, S, S, e0, cap_up0, cap_down0,
                                           per_mtu=False, track=True)
    elif info in ("I0", "I3"):
        price_hat = dam.copy() if info == "I0" else imb.copy()
        metered, q, cu, cd, _ = _block_lp(p, pv, S, price_hat, e0, cap_up0, cap_down0,
                                          per_mtu=per_mtu, cup=cup, cdn=cdn)
    else:   # I1 provisional-at-lag, re-planned only at the discrete IDA gates
        metered = np.zeros(L); q = np.zeros(L)
        cu = np.zeros(L); cd = np.zeros(L)
        gates = [g for g in GATE_STEPS if g < L]
        e_start = e0
        for ig, g in enumerate(gates):
            nxt = gates[ig + 1] if ig + 1 < len(gates) else L
            # forward price_hat from the last observed lagged imbalance-DAM spread
            if g - LAG_STEPS >= 0:
                spread = float(imb[g - LAG_STEPS] - dam[g - LAG_STEPS])
            else:
                spread = 0.0
            price_hat = dam[g:] + spread
            m_blk, q_blk, cu_blk, cd_blk, e_end = _block_lp(
                p, pv[g:], S[g:], price_hat, e_start, cap_up0, cap_down0,
                per_mtu=per_mtu, cup=(cup[g:] if cup is not None else None),
                cdn=(cdn[g:] if cdn is not None else None))
            # apply only [g, nxt); advance SoC through the applied steps
            napp = nxt - g
            metered[g:nxt] = m_blk[:napp]
            q[g:nxt] = q_blk[:napp]
            cu[g:nxt] = cu_blk[:napp]
            cd[g:nxt] = cd_blk[:napp]
            e = e_start
            for t in range(napp):
                e = p["sd"] * (e - (p["dt"] / p["eta"]) * max(q_blk[t], 0.0)
                               + (p["dt"] * p["eta"]) * max(-q_blk[t], 0.0))
            e_start = e

    interval_size = settlement_interval_steps(env, gi)
    dam_eur = float(np.sum(p["k"] * dam * S))
    imb_eur = imbalance_eur_clock(metered, S, imb, p["dt"], interval_size)
    afrr_cap_eur = float(np.sum(p["k"] * (cup * cu + cdn * cd)))
    return {
        "dam_eur": dam_eur,
        "imbalance_eur": imb_eur,
        "afrr_cap_eur": afrr_cap_eur,
        "total_eur": dam_eur + imb_eur + afrr_cap_eur,
        "open_throughput_kwh": float(np.sum(np.abs(q)) * p["dt"]),
        "mean_cap_up_kw": float(np.mean(cu)),
        "mean_cap_down_kw": float(np.mean(cd)),
    }
