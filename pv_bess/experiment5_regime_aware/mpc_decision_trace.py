"""Read-only, opt-in RiskAgent MPC diagnostics. No solver decisions are changed."""
from __future__ import annotations

import json
from pathlib import Path
import numpy as np
import pandas as pd


def value(x):
    """Snapshot a numeric CVXPY expression or constant, without retaining solver state."""
    v = getattr(x, "value", x)
    return None if v is None else np.asarray(v, dtype=float).copy()


def number(x):
    v = value(x)
    return None if v is None else float(v)


def stat(obj, name):
    return obj.get(name) if isinstance(obj, dict) else getattr(obj, name, None)


def capture_solver(d, prob):
    d["solver_status"] = prob.status
    stats = prob.solver_stats
    d["solver_name"] = stat(stats, "solver_name")
    d["solve_seconds"] = stat(stats, "solve_time")
    extra = stat(stats, "extra_stats")
    # CVXPY/HiGHS versions differ. Unknown values stay blank, never zero.
    for field in ("mip_gap", "mip_dual_bound", "mip_node_count"):
        v = stat(extra, field)
        if v is None:
            v = stat(stat(extra, "info"), field)
        d[field] = float(v) if v is not None and np.isfinite(v) else None


def capture_solution(d, prob, q, e, meters, activation, position, ys, active,
                     bad, ret, id_cash, deg, slack, continuation, threshold,
                     short, lo, hi, dt, prices, eps, beta, alpha, penalty, E):
    qv, ev, pos = value(q), value(e), value(position)
    mv = np.stack([value(m) for m in meters])
    imbalance = mv - activation - pos
    returns = value(ret)
    cash, degradation = number(id_cash), number(deg)
    imbalance_cash = dt / 1000 * (prices * imbalance).sum(axis=1)
    sv = value(slack)
    cvar = None if threshold is None else number(threshold) - value(short).sum() / (alpha * len(returns))
    expected = float(returns.mean())
    terminal = number(continuation)
    penalty_eur = -penalty * float(sv.sum())
    risk = 0. if cvar is None else beta * (cvar - expected)
    d.update(plan_kw=qv, energy_kwh=ev, soc=ev/E, meter_kw=mv,
             predicted_activation_kw=np.asarray(activation).copy(), new_position_kw=pos,
             imbalance_kw=imbalance, proposed_trade_kw=[number(y) for y in ys],
             trade_enabled=[number(z) for z in active],
             delivery_bad_flags=[value(b) for b in bad], scenario_return_eur=returns,
             scenario_imbalance_eur=imbalance_cash, expected_imbalance_eur=float(imbalance_cash.mean()), id_cash_eur=cash,
             degradation_contribution_eur=-degradation, expected_return_eur=expected,
             cvar_eur=cvar, risk_adjustment_eur=risk, terminal_contribution_eur=terminal,
             terminal_penalty_contribution_eur=penalty_eur,
             terminal_band_lower_kwh=lo, terminal_band_upper_kwh=hi,
             terminal_slack_lower_kwh=float(sv[0]), terminal_slack_upper_kwh=float(sv[1]),
             objective_eur=float(prob.value),
             objective_residual_eur=float(prob.value)-(expected+risk+terminal+penalty_eur),
             delivery_tolerance_kwh=eps, cvar_threshold_eur=number(threshold),
             cvar_shortfall_eur=value(short),
             max_constraint_violation=max(float(np.max(c.violation())) for c in prob.constraints),
             # Complete primal values (including internal PCC/battery binaries).
             primal_variables=[dict(name=v.name(),shape=list(v.shape),value=value(v))
                               for v in prob.variables()])


def json_value(x):
    if isinstance(x, np.ndarray):
        return x.tolist()
    if isinstance(x, np.generic):
        return x.item()
    raise TypeError(type(x).__name__)


def at(x, i):
    return None if x is None or i >= len(x) else x[i]


def tables(decisions, key, timestamps, executed_steps=None):
    """Normalize decisions, optionally joining outcomes AFTER the episode."""
    gates, horizon, trades, curves, scenarios, variables, contexts = [], [], [], [], [], [], []
    actual = {} if executed_steps is None else dict(enumerate(executed_steps))
    if executed_steps is not None and len(executed_steps)!=len(timestamps):
        raise ValueError("Execution/forecast slot count mismatch")
    actual_columns=("pv_kw","pv_fcst_kw","price_imb_eur_mwh","price_id_eur_mwh",
                    "p_batt_base_kw","p_batt_req_kw","p_batt_real_kw","soc","metered_kw",
                    "imbalance_kwh","id_adjustment_kw","scheduled_position_kw","act_up_kw",
                    "act_down_kw","reward","dam_eur","id_eur","imbalance_eur","penalties_eur")
    def stamp(t):
        if 0 <= t < len(timestamps):
            return str(timestamps[t])
        if t == len(timestamps) and len(timestamps)>1:
            return str(pd.Timestamp(timestamps[-1])+pd.Timedelta(minutes=15))
        return None
    for d in decisions:
        t, end = d["gate_t"], d["end_t"]
        k = dict(key, gate_t=t, gate_timestamp=stamp(t))
        gate = dict(k, **{a:b for a,b in d.items()
                    if a != "gate_t" and (b is None or np.isscalar(b))})
        for a in ("primal_variables", "terminal_context", "cvar_shortfall_eur"):
            if d.get(a) is not None:
                gate[a+"_json"] = json.dumps(d[a], default=json_value)
        gates.append(gate)
        for v in d.get("primal_variables",[]):
            if v.get("value") is None: continue
            array=np.asarray(v["value"])
            for index in np.ndindex(array.shape):
                variables.append(dict(k,variable_name=v["name"],
                    variable_shape="x".join(map(str,array.shape)),variable_index=",".join(map(str,index)),
                    value=float(array[index])))
        if d.get("terminal_context") is not None:
            for index,v in enumerate(d["terminal_context"]):
                contexts.append(dict(k,feature_index=index,value=float(v)))
        for j, (pv, price) in enumerate(zip(d["scenario_pv_kw"], d["scenario_imb_price_eur_mwh"])):
            for i in range(end-t):
                probs = at(d.get("regime_probabilities"), i)
                ev = d.get("energy_kwh"); soc = d.get("soc")
                activation = d.get("predicted_activation_kw")
                if activation is None:
                    activation = [d["observed_activation_kw"]]+[0.]*(end-t-1)
                q = at(d.get("plan_kw"), i)
                m = d.get("meter_kw"); im = d.get("imbalance_kw")
                horizon.append(dict(k, scenario=j, scenario_weight=1/len(d["scenario_pv_kw"]),
                    scenario_source_day=at(d.get("scenario_source_days"),j),
                    delivery_t=t+i, delivery_timestamp=stamp(t+i), lead_minutes=i*d["dt_h"]*60,
                    pv_forecast_kw=pv[i], mean_pv_forecast_kw=d["mean_pv_kw"][i],
                    imbalance_price_eur_mwh=price[i], mean_imbalance_price_eur_mwh=d["mean_imb_price_eur_mwh"][i],
                    dam_price_eur_mwh=d["dam_price_eur_mwh"][i], id_price_eur_mwh=d["id_price_eur_mwh"][i],
                    regime_spread_eur_mwh=at(d["regime_spread_eur_mwh"],i),
                    regime_0_prob=at(probs,0),regime_1_prob=at(probs,1),regime_2_prob=at(probs,2),
                    dam_position_kw=d["dam_position_kw"][i], existing_id_position_kw=d["existing_id_position_kw"][i],
                    base_position_kw=d["base_position_kw"][i], proposed_position_kw=at(d.get("new_position_kw"),i),
                    predicted_base_battery_kw=q, predicted_activation_kw=activation[i],
                    predicted_total_battery_kw=None if q is None else q+activation[i],
                    predicted_energy_start_kwh=at(ev,i),predicted_energy_end_kwh=at(ev,i+1),
                    predicted_soc_start=at(soc,i),predicted_soc_end=at(soc,i+1),
                    predicted_meter_kw=None if m is None else m[j,i],
                    predicted_imbalance_kw=None if im is None else im[j,i],
                    predicted_imbalance_eur=None if im is None else d["dt_h"]/1000*price[i]*im[j,i],
                    selected_plan_kw=at(d.get("selected_plan_kw"),i)))
                # Outcomes are joined in export, never in the agent or solver.
                if executed_steps is not None:
                    observed=actual.get(t+i,{})
                    horizon[-1].update({"actual_"+col:observed.get(col) for col in actual_columns})
            scenarios.append(dict(k,scenario=j,scenario_weight=1/len(d["scenario_pv_kw"]),
                imbalance_eur=at(d.get("scenario_imbalance_eur"),j),
                return_eur=at(d.get("scenario_return_eur"),j),
                sidc_eur=d.get("id_cash_eur"),degradation_eur=d.get("degradation_contribution_eur")))
            for b, (g, start, stop) in enumerate(d["trade_specs"]):
                _,_,lb,ub=d["trade_bounds"][b]
                proposed=at(d.get("proposed_trade_kw"),b)
                z=at(d.get("trade_enabled"),b)
                flags=at(d.get("delivery_bad_flags"),b)
                error=None if im is None else float(d["dt_h"]*im[j,start-t:stop-t].sum())
                eps=d.get("delivery_tolerance_kwh")
                trades.append(dict(k,scenario=j,trade_index=b,trade_gate_t=g,
                    trade_gate_timestamp=stamp(g),delivery_start_t=start,delivery_stop_t=stop,
                    delivery_start_timestamp=stamp(start),delivery_stop_timestamp_exclusive=stamp(stop),
                    currently_eligible=g==t,proposed_trade_kw=proposed,
                    proposed_trade_kwh=None if proposed is None else proposed*(stop-start)*d["dt_h"],
                    proposed_trade_cash_eur=None if proposed is None else proposed*d["dt_h"]/1000*float(np.sum(d["id_price_eur_mwh"][start-t:stop-t])),
                    submitted_trade_kw=d.get("submitted_sidc_kw") if g==t else None,
                    lower_kw=lb,upper_kw=ub,trade_enabled=z,
                    delivery_bad_flag=at(flags,j),net_delivery_error_kwh=error,
                    delivery_margin_kwh=None if error is None or eps is None else eps-abs(error),
                    delivery_constraint_enforced=bool(d["delivery_constraints"] and z is not None and z>.5
                                                     and flags is not None and flags[j]<.5)))
                if executed_steps is not None:
                    observed=[actual.get(i,{}) for i in range(start,stop)]
                    errs=[v.get("imbalance_kwh") for v in observed]
                    trades[-1]["realized_block_imbalance_kwh"]=None if any(v is None for v in errs) else float(sum(errs))
                    # Future proposals are hypothetical, not executed orders.
                    trades[-1]["realized_delivery_id_kw"]=observed[0].get("id_adjustment_kw") if observed else None
        if d["terminal_curve"] is not None:
            knots, vals=d["terminal_curve"]
            for i,(energy,v) in enumerate(zip(knots,vals)):
                curves.append(dict(k,knot=i,energy_kwh=energy,curve_value_eur=v,
                                   centered_value_eur=v-vals[len(vals)//2]))
    return {"gates":gates,"horizon":horizon,"trades":trades,"terminal_curve":curves,
            "scenarios":scenarios,"variables":variables,"terminal_context":contexts}


def write_episode(directory, decisions, key, timestamps, executed_steps=None):
    directory=Path(directory)
    directory.mkdir(parents=True,exist_ok=True)
    for name, rows in tables(decisions,key,timestamps,executed_steps).items():
        df=pd.DataFrame(rows)
        if df.empty:
            # Empty files still have a parseable header.
            columns={"variables":["variable_name","variable_shape","variable_index","value"],
                     "terminal_context":["feature_index","value"],
                     "terminal_curve":["knot","energy_kwh","curve_value_eur","centered_value_eur"],
                     "trades":["scenario","trade_index","trade_gate_t","proposed_trade_kw","submitted_trade_kw"]}
            df=pd.DataFrame(columns=[*key,"gate_t","gate_timestamp",*columns.get(name,[])])
        df.to_csv(directory/(name+".csv"),index=False)
