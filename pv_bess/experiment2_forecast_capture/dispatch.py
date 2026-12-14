"""Experiment 2 - realistic in-day dispatch of the reserved battery.

Reuses Experiment 1's reserved-flexibility machinery (build_scaled_plan, inday_lp)
unchanged for the PERFECT-foresight ceiling, and adds:

  FORECAST : the reserved battery is dispatched against a PREDICTED pi_IMB
             profile (the forecaster's output), then the realized metered
             trajectory is settled at the REALIZED pi_IMB via the env's
             settlement convention (single imbalance price on metered-scheduled).
  FLOOR    : the committed (1-f) plan is executed with the reserved battery
             idle (q == 0); curtailment only to respect the export cap. This is
             "no in-day deviation".

Receding-horizon note: the forecaster produces a FIXED pi_IMB profile for the
whole delivery day (imbalance is not published intraday, so no new price
information arrives within the day), PV is held at perfect foresight exactly as
in the Exp-1 ceiling (we vary ONLY the price signal), and the reserved-battery
dynamics are deterministic. Under these conditions a receding-horizon loop that
re-solves [t, L) each step with the same forecast yields exactly the open-loop
solution of the full-day LP against that forecast. We therefore solve the single
open-loop LP against imb_hat (and verify the equivalence on a sample day).

No repo source modified. imb_obj drives the decision; imb_settle prices it.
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

from flex_experiment import build_scaled_plan, inday_lp  # noqa: E402  (Exp-1 reuse)


def floor_dispatch(env, gi, S_f, p_plan):
    """Execute the committed plan with the reserved battery idle (no deviation)."""
    dt = float(env.market.dt_h)
    grid = env.plant.grid
    loss = float(grid.loss_frac)
    cap_exp, cap_imp = float(grid.export_cap_kw), float(grid.import_cap_kw)
    k = dt / 1000.0
    pv = env._pv_act[gi]
    S = np.asarray(S_f, float)
    pp = np.asarray(p_plan, float)[:len(gi)]
    net_pre = pv + pp
    curt = np.maximum(net_pre - cap_exp, 0.0)      # minimal cap curtailment only
    net_c = net_pre - curt
    exp_v = np.clip(net_c, 0.0, cap_exp)
    imp_v = np.clip(-net_c, 0.0, cap_imp)
    metered = (1.0 - loss) * exp_v - (1.0 + loss) * imp_v
    dam_rev = float(np.sum(k * env._dam[gi] * S))
    imb_rev = float(np.sum(k * env._imb[gi] * (metered - S)))
    return {"dam_eur": dam_rev, "imbalance_eur": imb_rev}


def forecast_lp(env, gi, S_f, p_plan, f, soc0, imb_hat, discretionary_curt=True):
    """Dispatch the reserved battery against imb_hat; settle at realized env._imb.

    Mirrors Exp-1 inday_lp, but the OBJECTIVE uses the forecast price imb_hat
    while the returned revenue is settled at the realized price env._imb[gi].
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
    imb_real = env._imb[gi]
    imb_hat = np.asarray(imb_hat, float)[:L]
    # fall back to climatology-safe zeros where a forecast is missing
    imb_hat = np.where(np.isfinite(imb_hat), imb_hat, np.nanmean(imb_hat[np.isfinite(imb_hat)]))
    S = np.asarray(S_f, float)[:L]
    pp = np.asarray(p_plan, float)[:L]

    res_cap = f * usable
    res_p = f * P
    er0 = f * (soc0 - bat.soc_min) * bat.e_max_kwh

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
    obj = cp.Maximize(k * imb_hat @ metered)       # decide against the FORECAST
    prob = cp.Problem(obj, cons)
    prob.solve(solver=cp.CLARABEL)
    if prob.status not in (cp.OPTIMAL, cp.OPTIMAL_INACCURATE):
        prob.solve(solver=cp.ECOS)
    metered_v = (1.0 - loss) * exp.value - (1.0 + loss) * imp.value

    dam_rev = float(np.sum(k * env._dam[gi] * S))
    imb_rev = float(np.sum(k * imb_real * (metered_v - S)))   # settle at REALIZED
    return {"dam_eur": dam_rev, "imbalance_eur": imb_rev,
            "reserved_throughput_kwh": float(np.sum(np.abs(q.value)) * dt)}
