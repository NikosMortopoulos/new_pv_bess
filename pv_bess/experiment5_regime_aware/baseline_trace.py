"""Opt-in, read-only audit of native controller methods and CVXPY solves.

Serial execution only: Problem.solve is temporarily wrapped inside a context
manager and always restored. No extra optimization, no changes to constraints,
solver options, observations or returned actions.
"""
from __future__ import annotations

import dataclasses
import functools
import gzip
import inspect
import json
import math
from pathlib import Path

import cvxpy as cp
import numpy as np


def plain(x):
    """JSON snapshots; nonfinite/missing values are null, not zero."""
    if isinstance(x, np.ndarray):
        return plain(x.tolist())
    if isinstance(x, np.generic):
        return plain(x.item())
    if isinstance(x, float):
        return x if math.isfinite(x) else None
    if isinstance(x, (str, bool, int)) or x is None:
        return x
    if isinstance(x, slice):
        return dict(start=x.start, stop=x.stop, step=x.step)
    if isinstance(x, (list, tuple)):
        return [plain(v) for v in x]
    if isinstance(x, dict):
        return {str(k): plain(v) for k, v in x.items()}
    if dataclasses.is_dataclass(x) and not isinstance(x, type):
        return plain(dataclasses.asdict(x))
    if isinstance(x, cp.Expression):
        return dict(expression=str(x), shape=list(x.shape), value=plain(x.value))
    return str(x)


def write_line(stream, rec):
    stream.write(json.dumps(plain(rec), allow_nan=False, separators=(",", ":"))+"\n")


def snapshot_locals(frame):
    # Explicitly avoid retaining objects, environment, controller, frames or
    # actual future data. The caller's local model inputs are already online.
    result = {}
    for k, v in frame.f_locals.items():
        if isinstance(v, (np.ndarray, np.generic, float, int, bool, str, slice, cp.Expression)):
            result[k] = plain(v)
        elif k in ("horizon", "trade", "handles", "objective_terms", "revenue_terms",
                   "penalty_terms"):
            result[k] = plain(v)
    return result


def semantic_frames(frame):
    frames = []
    while frame is not None:
        name = frame.f_code.co_name
        if name in ("_solve_d1_cooptimization", "_solve_realtime_mpc",
                    "_solve_intraday_mpc", "solve_in_day", "solve_d1", "solve_checked"):
            frames.append(frame)
        if name == "act":
            break
        frame = frame.f_back
    return frames


def record_constraint(c):
    try:
        v = c.violation()
        max_violation = float(np.max(np.asarray(v))) if np.size(v) else 0.
    except (ValueError, TypeError):
        max_violation = None
    args = [plain(a) for a in c.args]
    # CVXPY Inequality stores lhs <= rhs; signed slack = rhs-lhs.
    slack = None
    if isinstance(c, cp.constraints.nonpos.Inequality) and len(c.args) == 2:
        lhs, rhs = [a.value for a in c.args]
        if lhs is not None and rhs is not None:
            slack = plain(np.asarray(rhs)-np.asarray(lhs))
    return dict(id=c.id, kind=type(c).__name__, expression=str(c), args=args,
                slack=slack, binding=plain(np.abs(np.asarray(slack, dtype=float)) <= 1e-5) if slack is not None else None, dual=plain(c.dual_value), max_violation=max_violation)


class Trace:
    METHODS = ("_build_d1_plan", "_solve_d1_cooptimization",
               "_rbc_intraday_action", "_solve_intraday_mpc",
               "_expected_delivery_kw", "_pv_forecast_for_slice",
               "_position_bounds_kw", "_rbc_realtime_dispatch_kw",
               "_realtime_dispatch_kw", "_solve_realtime_mpc",
               "_build_realtime_horizon", "_soc_limited_dispatch_bounds",
               "_clip_low_level", "_clip_intraday", "_clip_day_ahead",
               "_fallback_day_ahead_schedule", "_rbc_reserve_offer")

    def __init__(self, folder, agent, env):
        self.folder, self.agent, self.env = Path(folder), agent, env
        self.seq = 0
        self.current = None
        self.methods = []
        self.solves = 0
        self.capture_error = None
        self.actions = []
        self.solve_summary = []

    def __enter__(self):
        self.folder.mkdir(parents=True, exist_ok=True)
        self.stream = gzip.open(self.folder/"decisions.jsonl.gz", "wt", encoding="utf-8")
        self.solver_stream = gzip.open(self.folder/"solves.jsonl.gz", "wt", encoding="utf-8")
        (self.folder/"controller_config.json").write_text(json.dumps(plain(dict(
            controller_class=type(self.agent).__name__,
            config=getattr(self.agent,"config",None),
            battery=getattr(self.agent,"battery_cfg",None),
            grid=getattr(self.agent,"grid_cfg",None),
            joint_risk=getattr(self.agent,"risk",None),
            joint_terminal_value=getattr(self.agent,"value",None),
            joint_soc_target=getattr(self.agent,"soc_target",None))),
            indent=2,allow_nan=False),encoding="utf-8")
        self.original_solve = cp.Problem.solve
        original = self.original_solve
        trace = self

        def wrapped(problem, *args, **kwargs):
            frames = semantic_frames(inspect.currentframe().f_back)
            if trace.current is None or not frames:
                return original(problem, *args, **kwargs)
            sid = trace.seq
            trace.seq += 1
            trace.current["solve_ids"].append(sid)
            before = [dict(function=f.f_code.co_name, locals=snapshot_locals(f)) for f in frames]
            status_before = problem.status
            try:
                result = original(problem, *args, **kwargs)
            except Exception as exc:
                write_line(trace.solver_stream, dict(solve_id=sid, t=trace.current["t"],
                    phase=frames[-1].f_code.co_name, before=before, exception=repr(exc),
                    status_before=status_before, solver_options=kwargs))
                trace.solve_summary.append(dict(solve_id=sid,t=trace.current["t"],
                    phase=frames[-1].f_code.co_name,status="exception",exception=repr(exc)))
                raise
            # Snapshot before the next solve of a cached CVXPY problem.
            try:
                stats = problem.solver_stats
                expression = problem.objective.args[0]
                terms = expression.args if type(expression).__name__ == "AddExpression" else [expression]
                write_line(trace.solver_stream, dict(
                    solve_id=sid, t=trace.current["t"], phase=frames[-1].f_code.co_name,
                    source=[dict(function=f.f_code.co_name, file=Path(f.f_code.co_filename).name,
                                 line=f.f_lineno) for f in frames],
                    before=before,
                    after=[dict(function=f.f_code.co_name, locals=snapshot_locals(f)) for f in frames],
                    solver_options=kwargs, status=problem.status, objective_sense=type(problem.objective).__name__,
                    objective_eur=problem.value, objective_terms=[plain(term) for term in terms],
                    solver=dict(name=stats.solver_name, seconds=stats.solve_time,
                                iterations=stats.num_iters) if stats else None,
                    variables=[dict(id=v.id, name=v.name(), shape=list(v.shape), value=plain(v.value),
                                    attributes=plain(v.attributes)) for v in problem.variables()],
                    parameters=[dict(id=p.id, name=p.name(), value=plain(p.value)) for p in problem.parameters()],
                    constraints=[record_constraint(c) for c in problem.constraints]))
                trace.solve_summary.append(dict(solve_id=sid,t=trace.current["t"],
                    phase=frames[-1].f_code.co_name,status=problem.status,objective_eur=problem.value,
                    solver=stats.solver_name if stats else None, seconds=stats.solve_time if stats else None))
                trace.solves += 1
            except Exception as exc:
                # Native agents sometimes catch all solver exceptions. Never
                # turn an instrumentation error into a controller fallback.
                trace.capture_error = exc
            return result
        cp.Problem.solve = wrapped

        # Methods are called once, as usual. Capture nested returns, including
        # RBC predictions/bounds and MPC fallbacks/clipping decisions.
        for name in self.METHODS:
            method = getattr(self.agent, name, None)
            if not callable(method):
                continue
            had = name in self.agent.__dict__
            old = self.agent.__dict__.get(name)
            self.methods.append((name, had, old))
            def make_wrapper(method, name):
                @functools.wraps(method)
                def call(*args, **kwargs):
                    result = method(*args, **kwargs)
                    if trace.current is not None:
                        # Observation is logged once per act, not repeatedly.
                        vals = [plain(a) for a in args if not isinstance(a, dict)]
                        trace.current["methods"].append(dict(name=name, args=vals,
                                                            kwargs=plain(kwargs), result=plain(result)))
                    return result
                return call
            setattr(self.agent, name, make_wrapper(method, name))
        return self

    def __exit__(self, *exc):
        cp.Problem.solve = self.original_solve
        for name, had, old in reversed(self.methods):
            if had:
                setattr(self.agent, name, old)
            else:
                delattr(self.agent, name)
        self.stream.close()
        self.solver_stream.close()
        import pandas as pd
        pd.DataFrame(self.solve_summary).to_csv(self.folder/"solve_summary.csv",index=False)

    def act(self, obs):
        t = int(self.env.t)
        rec = dict(t=t, observation=plain(obs), soc_before=float(self.env.battery.soc),
                   solve_ids=[], methods=[])
        # These native battery methods only compute limits; neither updates SOC.
        rec["directional_limits_dis_charge_kw"] = plain(self.env.battery.directional_limits_kw())
        rec["energy_limits_dis_charge_kw"] = plain(self.env.battery.energy_limits_kw(self.env.market.dt_h))
        self.current = rec
        try:
            action = self.agent.act(obs)
            if self.capture_error is not None:
                raise RuntimeError("Optimization trace capture failed") from self.capture_error
            rec["action"] = plain(action)
            self.actions.append(rec["action"])
            # Explain the un-clipped RBC dispatch using exactly its source rule.
            if any(m["name"]=="_rbc_realtime_dispatch_kw" for m in rec["methods"]):
                cfg=self.agent.config
                ph=np.asarray(obs["physical"],float)
                tracking=cfg.tracking_gain*(ph[16]-ph[2])
                bias=0.
                if ph[7]<=cfg.low_price_eur_mwh and ph[0]<.85:
                    bias=-cfg.price_bias_fraction*self.agent.battery_cfg.p_pcs_kw
                elif ph[7]>=cfg.high_price_eur_mwh and ph[0]>.20:
                    bias=cfg.price_bias_fraction*self.agent.battery_cfg.p_pcs_kw
                rec["rbc_rt_formula"]=dict(tracking_kw=tracking,price_bias_kw=bias,
                                            unclipped_kw=tracking+bias)
            # If present, the joint plan's first/unexecuted base dispatch
            # is distinct from the physically guarded submitted action.
            if hasattr(self.agent,"plan") and hasattr(self.agent,"plan_gate"):
                idx=t-self.agent.plan_gate
                plan=self.agent.plan
                rec["joint_unclipped_rt_kw"]=float(plan[idx]) if 0<=idx<len(plan) else 0.
            for k in ("_d1_cap_up_kw", "_d1_cap_down_kw", "plan", "plan_gate",
                      "solve_failures", "id_failures", "guard_interventions",
                      "guard_infeasible", "fallback_steps"):
                if hasattr(self.agent, k):
                    rec[k] = plain(getattr(self.agent, k))
            write_line(self.stream, rec)
            return action
        finally:
            self.current = None


class TracedAgent:
    def __init__(self, agent, trace):
        self.agent, self.trace = agent, trace

    def reset(self):
        return self.agent.reset()

    def act(self, obs):
        return self.trace.act(obs)
