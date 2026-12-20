"""Audit-only extension of pv_bess_gym/oracle.py from exp13-shadow-feedback.
Original solver remains unchanged. Added linear terminal salvage, diagnostics
and optional backed proxy. Proxy has constant efficiency, untapered limits
and freely chosen PV curtailment; not a native-feasible certificate.
"""
from __future__ import annotations
import time
from typing import Any, Optional, Sequence
import numpy as np
from scipy import sparse
from scipy.optimize import Bounds, LinearConstraint, milp
from pv_bess_gym.oracle import _Model, OracleResult

def solve_inventory_oracle(
    env: Any,
    days: Sequence[int] | int,
    *,
    soc_init: Optional[float] = None,
    activation_seed: Optional[int] = None,
    allow_imbalance: bool = True,
    deliver_epsilon_kwh: float = 0.0,
    time_limit_s: float = 120.0,
    mip_rel_gap: float = 1e-4,
    terminal_value: float = 0.0,
    backed_proxy: bool = False,
) -> OracleResult:
    """Solve the perfect-foresight problem for ``days`` of ``env`` (one day, or
    consecutive days with SOC carried).

    Plant, market, gate-closure, degradation and settlement flags are read
    from ``env``, so the oracle is solved for the same task as the controllers
    it bounds. ``activation_seed`` selects the same activation realisation the
    environment draws with ``reset(options={"activation_seed": ...})``.
    """
    if not np.isfinite(terminal_value):
        raise ValueError('Terminal value must be finite EUR/kWh')
    if backed_proxy and allow_imbalance:
        raise ValueError('Backed proxy requires schedule delivery')
    opts = env.options
    if opts.settlement != "v2":
        raise ValueError("The oracle models the v2 settlement; build the env with settlement='v2'.")
    days = [int(days)] if np.isscalar(days) else [int(d) for d in days]
    L, N = int(env.episode_len), len(days)
    T = L * N
    dt = float(env.market.dt_h)
    bat, grid, market = env.plant.battery, env.plant.grid, env.market
    P = float(bat.p_pcs_kw)
    aux = float(bat.aux_kw) if opts.battery_aux_drains else -float(bat.aux_kw)
    eta = float(np.clip(bat.eta_nom, 0.85, 0.995))            # maximum efficiency (zero load)
    sd = 1.0 - bat.self_discharge_per_day * (dt / 24.0)
    e_min, e_max = bat.soc_min * bat.e_max_kwh, bat.soc_max * bat.e_max_kwh
    soc0 = env.soc_init if soc_init is None else float(soc_init)
    e0 = float(np.clip(soc0, bat.soc_min, bat.soc_max) * bat.e_max_kwh)
    c_deg = float(bat.deg_eur_per_kwh_throughput)
    loss = float(grid.loss_frac) if opts.metering_losses else 0.0
    cap_exp = float(grid.export_cap_kw) if grid.allow_export else 0.0
    cap_imp = float(grid.import_cap_kw) if grid.allow_import else 0.0
    sched_max = max(grid.export_cap_kw, grid.import_cap_kw)
    gate, block = int(env.intraday_gate_steps), int(env.intraday_block_steps)
    pen_violation = float(market.violation_penalty_eur_per_kw) + float(market.fallback_unavailable_penalty_eur_per_mw) / 1000.0
    pen_shortfall = float(market.fallback_shortfall_penalty_eur_per_mwh)
    if env._pen_short is not None or env._pen_unav is not None:
        raise ValueError("The oracle does not support per-step penalty columns in the dataset.")

    starts = [env.day_start_index(d) for d in days]
    gi = np.concatenate([np.arange(s, s + L) for s in starts])
    pv = env._pv_act[gi]
    dam, idp, imb = env._dam[gi], env._idp[gi], env._imb[gi]
    cup, cdn = env._cup[gi], env._cdn[gi]
    acts = [env.activation_series(s, activation_seed) for s in starts]
    alpha = np.clip(np.concatenate([a[0] for a in acts]), 0.0, 1.0)
    beta = np.clip(np.concatenate([a[1] for a in acts]), 0.0, 1.0)
    en_up = imb if env._en_up is None else env._en_up[gi]
    en_dn = imb if env._en_dn is None else env._en_dn[gi]
    k = dt / 1000.0                                           # kW over one step -> MWh
    M = 3.0 * P                                               # |request| <= P + P, with margin

    m = _Model()
    s = m.var(T, -sched_max, sched_max)                       # DAM schedule
    b = m.var(T, -P, P)                                       # real-time setpoint
    p = m.var(T, -P, P)                                       # realised battery power
    sg = m.var(T, 0.0, 1.0, integer=True)                     # 1: request >= 0 (discharge side)
    short = m.var(T, 0.0, np.inf)                             # undelivered request [kW]
    v1 = m.var(T, 0.0, np.inf)                                # setpoint + up reserve above PCS [kW]
    v2 = m.var(T, 0.0, np.inf)                                # -setpoint + down reserve above PCS [kW]
    dis = m.var(T, 0.0, np.inf)                               # DC-side discharge
    ch = m.var(T, 0.0, np.inf)                                # DC-side charge
    e = m.var(T + 1, e_min, e_max)
    w = m.var(T, 0.0, 0.0 if backed_proxy else np.inf)                                 # free energy disposal [kWh]
    unserved = m.var(T, 0.0, max(aux, 0.0))                   # auxiliary load not served at the floor [kW]
    floor = m.var(T, 0.0, 1.0, integer=True)                  # 1: battery at the SOC floor after the step
    g_max = (1.0 - sd) * e_max
    gain = m.var(T, 0.0, g_max)                               # self-discharge the floor clip gives back [kWh]
    curt = m.var(T, 0.0, np.inf)                              # PV curtailment [kW], at most the PV output
    vp = m.var(T, 0.0, cap_exp)                               # export
    vm = m.var(T, 0.0, cap_imp)                               # import
    deg = m.var(T, 0.0, np.inf)                               # |p| or DC throughput for degradation [kW]
    cap_u = m.var(N, 0.0, P)                                  # aFRR up capacity per day
    cap_d = m.var(N, 0.0, P)

    # Intraday decisions: taken at steps 0, block, 2*block, ... of each day and
    # written to [t + gate, t + gate + block) within the same day.
    id_of_step = np.full(T, -1, dtype=int)
    n_id = 0
    for day_i in range(N):
        for t_dec in range(0, L, block):
            lo, hi = min(L, t_dec + gate), min(L, t_dec + gate + block)
            if lo < hi:
                id_of_step[day_i * L + lo: day_i * L + hi] = n_id
                n_id += 1
    a = m.var(max(n_id, 1), -sched_max, sched_max)

    m.row([(e[0], 1.0)], e0, e0)
    m.add_cost(e[-1], terminal_value)
    if backed_proxy:
        dc_mode = m.var(T, 0., 1., integer=True)
        grid_mode = m.var(T, 0., 1., integer=True)
    for t in range(T):
        d = t // L
        u, dn = cap_u[d], cap_d[d]
        req = [(b[t], 1.0), (u, alpha[t]), (dn, -beta[t])]     # request = b + a+ r+ - a- r-
        # realised power between 0 and the request
        m.row([(p[t], 1.0), (sg[t], -P)], -np.inf, 0.0)                         # p <= P*sg
        m.row([(p[t], 1.0), (sg[t], -P)], -P, np.inf)                           # p >= -P*(1-sg)
        m.row([(p[t], 1.0), (sg[t], M)] + [(c, -v) for c, v in req], -np.inf, M)  # p <= req + M(1-sg)
        m.row([(p[t], 1.0), (sg[t], M)] + [(c, -v) for c, v in req], 0.0, np.inf)  # p >= req - M*sg
        # shortfall = |request - p|
        m.row([(short[t], 1.0), (p[t], 1.0)] + [(c, -v) for c, v in req], 0.0, np.inf)
        m.row([(short[t], 1.0), (p[t], -1.0)] + req, 0.0, np.inf)
        # reserve violation
        m.row([(v1[t], 1.0), (b[t], -1.0), (u, -1.0)], -P, np.inf)
        m.row([(v2[t], 1.0), (b[t], 1.0), (dn, -1.0)], -P, np.inf)
        # DC side: p + aux - unserved = dis - ch
        m.row([(p[t], 1.0), (unserved[t], -1.0), (dis[t], -1.0), (ch[t], 1.0)], -aux, -aux)
        # energy balance at maximum efficiency with free disposal
        m.row(
            [(e[t + 1], 1.0), (e[t], -sd), (dis[t], sd * dt / eta), (ch[t], -sd * dt * eta), (w[t], 1.0), (gain[t], -1.0)],
            0.0, 0.0,
        )
        # at the floor the environment neither serves the auxiliary load nor lets
        # self-discharge pull the energy below e_min
        m.row([(unserved[t], 1.0), (floor[t], -max(aux, 0.0))], -np.inf, 0.0)
        m.row([(gain[t], 1.0), (floor[t], -g_max)], -np.inf, 0.0)
        m.row([(e[t + 1], 1.0), (floor[t], e_max - e_min)], -np.inf, e_max)
        # grid: export - import = pv - curtailment + p
        m.row([(vp[t], 1.0), (vm[t], -1.0), (curt[t], 1.0), (p[t], -1.0)], pv[t], pv[t])
        m.row([(curt[t], 1.0)], 0.0, float(pv[t]))
        # degradation basis
        if opts.degradation_on_ac_power:
            m.row([(deg[t], 1.0), (p[t], -1.0)], 0.0, np.inf)
            m.row([(deg[t], 1.0), (p[t], 1.0)], 0.0, np.inf)
        else:
            m.row([(deg[t], 1.0), (dis[t], -1.0), (ch[t], -1.0)], 0.0, np.inf)

        if backed_proxy:
            # Tighter comparator, not an upper bound on the nonlinear plant.
            # No free disposal, no simultaneous DC charge/discharge or PCC
            # import/export; no planned reserve shortfall or PCS violations.
            dc_bound = P + abs(aux)
            m.row([(dis[t], 1.), (dc_mode[t], -dc_bound)], -np.inf, 0.)
            m.row([(ch[t], 1.), (dc_mode[t], dc_bound)], -np.inf, dc_bound)
            m.row([(vp[t], 1.), (grid_mode[t], -cap_exp)], -np.inf, 0.)
            m.row([(vm[t], 1.), (grid_mode[t], cap_imp)], -np.inf, cap_imp)
            for v in (short[t], v1[t], v2[t]):
                m.row([(v, 1.)], 0., 0.)

        # --- reward ---------------------------------------------------------
        # imbalance volume = metered - requested activation - DAM - ID
        m.add_cost(s[t], k * (dam[t] - imb[t]))
        if id_of_step[t] >= 0:
            m.add_cost(a[id_of_step[t]], k * (idp[t] - imb[t]))
        m.add_cost(vp[t], k * imb[t] * (1.0 - loss))
        m.add_cost(vm[t], -k * imb[t] * (1.0 + loss))
        m.add_cost(u, k * (cup[t] + alpha[t] * (en_up[t] - imb[t])))
        m.add_cost(dn, k * (cdn[t] - beta[t] * (en_dn[t] - imb[t])))
        m.add_cost(deg[t], -c_deg * dt)
        m.add_cost(v1[t], -pen_violation)
        m.add_cost(v2[t], -pen_violation)
        m.add_cost(short[t], -pen_shortfall * k)

        # rev1 A2: the environment bounds the commercial position x + Y by the grid
        # limits, so the oracle does too (keeps U a bound of the same feasible set, only tighter)
        if getattr(opts, "id_position_limit", "off") == "clip":
            pos = [(s[t], 1.0)] + ([(a[id_of_step[t]], 1.0)] if id_of_step[t] >= 0 else [])
            m.row(pos, -float(grid.import_cap_kw), float(grid.export_cap_kw))

        if not allow_imbalance:
            terms = [(vp[t], 1.0 - loss), (vm[t], -(1.0 + loss)), (u, -alpha[t]), (dn, beta[t]), (s[t], -1.0)]
            if id_of_step[t] >= 0:
                terms.append((a[id_of_step[t]], -1.0))
            eps_kw = float(deliver_epsilon_kwh) / dt
            m.row(terms, -eps_kw, eps_kw)

    c = np.zeros(m.n)
    for col, coeff in m.cost.items():
        c[col] = -coeff                                           # milp minimises
    A = sparse.csr_matrix((m.vals, (m.rows, m.cols)), shape=(len(m.row_lb), m.n))
    started = time.time()
    retries = 0
    limit = float(time_limit_s)
    while True:
        res = milp(
            c,
            constraints=LinearConstraint(A, np.array(m.row_lb), np.array(m.row_ub)),
            integrality=np.array(m.integer),
            bounds=Bounds(np.array(m.lb), np.array(m.ub)),
            options={"time_limit": limit, "mip_rel_gap": float(mip_rel_gap), "disp": False},
        )
        # No incumbent at the time limit (seen with the rev1 position bound): retry
        # once with four times the limit. Never triggered on the v3/v4 protocols,
        # where a missing incumbent raised.
        if res.x is not None or retries >= 1:
            break
        retries += 1
        limit *= 4.0
    elapsed = time.time() - started
    if res.x is None:
        raise RuntimeError(f"Oracle MILP returned no solution: {res.message}")

    x = res.x
    objective = float(-res.fun)
    dual = getattr(res, "mip_dual_bound", None)
    if (dual is None or not np.isfinite(dual)) and not res.success:
        raise RuntimeError('No valid solver bound for nonoptimal incumbent')
    upper = float(-dual) if dual is not None and np.isfinite(dual) else objective
    upper = max(upper, objective)

    a_step = np.where(id_of_step >= 0, x[a][np.clip(id_of_step, 0, None)], 0.0)
    cap_u_step, cap_d_step = np.repeat(x[cap_u], L), np.repeat(x[cap_d], L)
    p_act = alpha * cap_u_step - beta * cap_d_step
    metered = (1.0 - loss) * x[vp] - (1.0 + loss) * x[vm]
    breakdown = {
        "dam_eur": float(np.sum(k * dam * x[s])),
        "id_eur": float(np.sum(k * idp * a_step)),
        "imbalance_eur": float(np.sum(k * imb * (metered - p_act - x[s] - a_step))),
        "afrr_capacity_eur": float(np.sum(k * (cup * cap_u_step + cdn * cap_d_step))),
        "afrr_activation_eur": float(np.sum(k * (en_up * alpha * cap_u_step - en_dn * beta * cap_d_step))),
        "degradation_eur": float(np.sum(c_deg * dt * x[deg])),
        "penalties_eur": float(np.sum(pen_violation * (x[v1] + x[v2]) + pen_shortfall * k * x[short])),
        "terminal_salvage_eur": float(terminal_value * x[e[-1]]),
    }
    plan = {
        "day_ahead_kw": x[s].reshape(N, L),
        "id_adjustment_kw": a_step.reshape(N, L),
        "real_time_kw": x[b].reshape(N, L),
        "battery_kw": x[p].reshape(N, L),
        "cap_up_kw": x[cap_u].copy(),
        "cap_down_kw": x[cap_d].copy(),
        "curtailment_kw": x[curt].reshape(N, L),
        "disposal_kwh": x[w].reshape(N, L),
        "simultaneous_dc_kw": np.minimum(x[dis], x[ch]).reshape(N, L),
        "simultaneous_grid_kw": np.minimum(x[vp], x[vm]).reshape(N, L),
        "shortfall_kw": x[short].reshape(N, L),
        "violation_kw": (x[v1]+x[v2]).reshape(N, L),
        "imbalance_kw": (metered-p_act-x[s]-a_step).reshape(N, L),
        "soc": x[e] / bat.e_max_kwh,
    }
    return OracleResult(
        upper_bound_eur=upper,
        objective_eur=objective,
        mip_gap=float(getattr(res, "mip_gap", 0.0) or 0.0),
        status=str(res.message),
        solve_seconds=float(elapsed),
        days=days,
        activation_seed=activation_seed,
        retries=retries,
        plan=plan,
        breakdown=breakdown,
    )

