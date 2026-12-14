"""Dispatch controllers for Experiment 5 (deliverable B3).

Three receding-horizon controllers sharing the EXACT physics, reserve-
deliverability guard and single-price settlement clock of Experiment 4
(harness._block_lp / phys / settlement_interval_steps / imbalance_eur_clock):

  * dispatch_point   : point price_hat = pi_IMB forecast (deliverable A controller).
  * dispatch_regime_ev   : regime-aware EXPECTED-VALUE. Per-step certainty-
      equivalent price = DAM[t] + sum_r p_r(t) * Delta_r, where p_r(t) are the
      calibrated class probabilities and Delta_r the train conditional mean spread
      (pi_IMB - DAM) per regime. A confident regime shifts the price strongly; an
      uncertain step collapses toward DAM, so the open position shrinks.
  * dispatch_regime_cvar : regime-aware risk-averse. At each re-plan gate it builds
      3 price scenarios pi_s[t] = DAM[t] + Delta_s (s in LONG/NEUTRAL/SHORT) with
      scenario weights p_s = block-mean calibrated class probability, then solves a
      single here-and-now dispatch maximising
          (1-lam)*E[value] + lam*CVaR_alpha[value]
      value_s = k * pi_s . (metered - S) (+ capacity revenue once, deterministic).
      CVaR guards against committing the wrong-side position when the block's
      realised regime turns out adverse.

Re-plan cadence is parameterised by `gates`; gates=(0,32,64) reproduces the
Experiment-4 discrete-IDA cadence, a finer grid approximates rolling ~T-70 intraday
re-positioning (the forecaster's native horizon). No repo source modified.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import cvxpy as cp

HERE = Path(__file__).resolve().parent
EXP4 = HERE.parent / "experiment4_info_flex_factorial"
if str(EXP4) not in sys.path:
    sys.path.insert(0, str(EXP4))
import harness as H   # noqa: E402  (phys, _block_lp, settlement clock, build_scaled_plan via its own path)


def _advance_soc(p, e_start, q_blk, n):
    e = e_start
    for t in range(n):
        e = p["sd"] * (e - (p["dt"] / p["eta"]) * max(q_blk[t], 0.0)
                       + (p["dt"] * p["eta"]) * max(-q_blk[t], 0.0))
    return e


def block_lp_cvar(p, pv, S, price_paths, probs, e_start, cap_up, cap_down,
                  per_mtu, cup=None, cdn=None, lam=0.5, alpha=0.5):
    """Risk-averse dispatch over a block, robust across regime price scenarios.

    price_paths: list of (H,) arrays (one per regime scenario).
    probs: (n_scen,) scenario weights (sum to 1).
    Physics/deliverability identical to harness._block_lp.
    """
    H_ = len(pv)
    dt, eta, sd, k = p["dt"], p["eta"], p["sd"], p["k"]
    q_dis = cp.Variable(H_, nonneg=True)
    q_ch = cp.Variable(H_, nonneg=True)
    er = cp.Variable(H_ + 1)
    exp = cp.Variable(H_, nonneg=True)
    imp = cp.Variable(H_, nonneg=True)
    curt = cp.Variable(H_, nonneg=True)
    q = q_dis - q_ch
    net = pv + q - curt
    metered = (1.0 - p["loss"]) * exp - (1.0 + p["loss"]) * imp

    if per_mtu:
        cu = cp.Variable(H_, nonneg=True)
        cd = cp.Variable(H_, nonneg=True)
        band_cons = [cu <= p["reserve_cap_kw"], cd <= p["reserve_cap_kw"]]
    else:
        cu = np.full(H_, float(cap_up))
        cd = np.full(H_, float(cap_down))
        band_cons = []

    cons = [
        er[0] == e_start, er >= p["e_min"], er <= p["e_max"],
        er[1:] == sd * (er[:-1] - (dt / eta) * q_dis + (dt * eta) * q_ch),
        exp - imp == net, exp <= p["cap_exp"], imp <= p["cap_imp"], curt <= pv,
        q_dis + cu <= p["P"], q_ch + cd <= p["P"],
        er[:-1] >= p["e_min"] + p["buffer"] + (p["sustain_h"] / eta) * cu,
        er[:-1] <= p["e_max"] - p["buffer"] - (p["sustain_h"] * eta) * cd,
    ] + band_cons

    cap_rev = 0.0
    if per_mtu:
        cap_rev = k * (cup @ cu + cdn @ cd)

    # scenario position values
    probs = np.asarray(probs, float)
    values = [k * (price_paths[s] @ (metered - S)) for s in range(len(price_paths))]
    exp_val = sum(float(probs[s]) * values[s] for s in range(len(values)))

    # Rockafellar-Uryasev CVaR of a reward (guard the LOW tail)
    eta_var = cp.Variable()
    u = cp.Variable(len(values), nonneg=True)
    cvar_cons = [u[s] >= eta_var - values[s] for s in range(len(values))]
    cvar = eta_var - (1.0 / alpha) * sum(float(probs[s]) * u[s] for s in range(len(values)))
    cons += cvar_cons

    obj = cp.Maximize((1.0 - lam) * exp_val + lam * cvar + cap_rev)
    prob = cp.Problem(obj, cons)
    try:
        prob.solve(solver=cp.CLARABEL)
    except Exception:
        pass
    if prob.status not in (cp.OPTIMAL, cp.OPTIMAL_INACCURATE):
        try:
            prob.solve(solver=cp.ECOS)
        except Exception:
            pass
    if exp.value is None:
        m = np.clip(pv, 0.0, p["cap_exp"]) * (1.0 - p["loss"])
        return m, np.zeros(H_), np.full(H_, float(cap_up)), np.full(H_, float(cap_down)), e_start
    metered_v = (1.0 - p["loss"]) * exp.value - (1.0 + p["loss"]) * imp.value
    cu_v = cu.value if per_mtu else cu
    cd_v = cd.value if per_mtu else cd
    return metered_v, (q_dis.value - q_ch.value), np.asarray(cu_v), np.asarray(cd_v), float(er.value[-1])


def _settle(env, gi, metered, q, cu, cd, S, imb, dam, cup, cdn, p):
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


def dispatch_point(env, gi, S, soc0, flex, price_block_fn, imb, dam, cup, cdn,
                   cap_up0, cap_down0, gates):
    """Receding-horizon point-forecast dispatch. price_block_fn(day_start,g)->(L-g,)."""
    p = H.phys(env); L = p["L"]
    pv = np.asarray(env._pv_act[gi], float)[:L]; S = np.asarray(S, float)[:L]
    e0 = float(np.clip(soc0 * p["e_max_kwh"], p["e_min"], p["e_max"]))
    per_mtu = (flex == "F2"); track = (flex == "F0"); day_start = int(gi[0])
    if track:
        metered, q, cu, cd, _ = H._block_lp(p, pv, S, S, e0, cap_up0, cap_down0,
                                             per_mtu=False, track=True)
    else:
        metered = np.zeros(L); q = np.zeros(L); cu = np.zeros(L); cd = np.zeros(L)
        gl = [g for g in gates if g < L]; e_start = e0
        for ig, g in enumerate(gl):
            nxt = gl[ig + 1] if ig + 1 < len(gl) else L
            price_hat = price_block_fn(day_start, g)
            m_blk, q_blk, cu_blk, cd_blk, _ = H._block_lp(
                p, pv[g:], S[g:], price_hat, e_start, cap_up0, cap_down0,
                per_mtu=per_mtu, cup=(cup[g:] if cup is not None else None),
                cdn=(cdn[g:] if cdn is not None else None))
            napp = nxt - g
            metered[g:nxt] = m_blk[:napp]; q[g:nxt] = q_blk[:napp]
            cu[g:nxt] = cu_blk[:napp]; cd[g:nxt] = cd_blk[:napp]
            e_start = _advance_soc(p, e_start, q_blk, napp)
    return _settle(env, gi, metered, q, cu, cd, S, imb, dam, cup, cdn, p)


def dispatch_regime_ev(env, gi, S, soc0, flex, proba_block_fn, deltas, imb, dam,
                       cup, cdn, cap_up0, cap_down0, gates):
    """Per-step expected-value mixture price = DAM + sum_r p_r(t)*Delta_r."""
    def price_block_fn(day_start, g):
        pr = proba_block_fn(day_start, g)                 # (L-g, 3) LONG/NEU/SHORT
        dblk = dam[g:g + pr.shape[0]]
        mix_spread = pr @ np.array([deltas["LONG"], deltas["NEUTRAL"], deltas["SHORT"]])
        return dblk + mix_spread
    return dispatch_point(env, gi, S, soc0, flex, price_block_fn, imb, dam, cup, cdn,
                          cap_up0, cap_down0, gates)


def dispatch_regime_cvar(env, gi, S, soc0, flex, proba_block_fn, deltas, imb, dam,
                         cup, cdn, cap_up0, cap_down0, gates, lam=0.5, alpha=0.5):
    """Regime-aware CVaR dispatch over 3 scenario price paths DAM+Delta_r."""
    p = H.phys(env); L = p["L"]
    pv = np.asarray(env._pv_act[gi], float)[:L]; S = np.asarray(S, float)[:L]
    e0 = float(np.clip(soc0 * p["e_max_kwh"], p["e_min"], p["e_max"]))
    per_mtu = (flex == "F2"); track = (flex == "F0"); day_start = int(gi[0])
    dvec = np.array([deltas["LONG"], deltas["NEUTRAL"], deltas["SHORT"]])
    if track:
        metered, q, cu, cd, _ = H._block_lp(p, pv, S, S, e0, cap_up0, cap_down0,
                                             per_mtu=False, track=True)
    else:
        metered = np.zeros(L); q = np.zeros(L); cu = np.zeros(L); cd = np.zeros(L)
        gl = [g for g in gates if g < L]; e_start = e0
        for ig, g in enumerate(gl):
            nxt = gl[ig + 1] if ig + 1 < len(gl) else L
            pr = proba_block_fn(day_start, g)             # (L-g,3)
            dblk = dam[g:g + pr.shape[0]]
            price_paths = [dblk + dvec[s] for s in range(3)]
            probs = pr.mean(axis=0)                        # block-mean class prob
            probs = probs / probs.sum()
            m_blk, q_blk, cu_blk, cd_blk, _ = block_lp_cvar(
                p, pv[g:], S[g:], price_paths, probs, e_start, cap_up0, cap_down0,
                per_mtu=per_mtu, cup=(cup[g:] if cup is not None else None),
                cdn=(cdn[g:] if cdn is not None else None), lam=lam, alpha=alpha)
            napp = nxt - g
            metered[g:nxt] = m_blk[:napp]; q[g:nxt] = q_blk[:napp]
            cu[g:nxt] = cu_blk[:napp]; cd[g:nxt] = cd_blk[:napp]
            e_start = _advance_soc(p, e_start, q_blk, napp)
    return _settle(env, gi, metered, q, cu, cd, S, imb, dam, cup, cdn, p)
