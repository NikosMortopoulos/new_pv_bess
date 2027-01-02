"""Scoped residual hook; does not modify the frozen Combined-60 sources."""
from __future__ import annotations
import inspect
from unittest.mock import patch
import numpy as np
from .learning import ACTIONS_KW, FEATURES, features


# Nominal residual may not increase aggregate predicted imbalance on either
# the already closed prefix or the other (still unchanged) future deliveries.
BUDGET_TOL_KWH = .01


def correction_bounds(trade, baseline, action_index):
    lo,hi,lower,upper=trade
    target=float(np.clip(baseline+ACTIONS_KW[action_index],lower,upper))
    return (lo,hi,target,target)


def outside_budgets(trade, residual, dt, tol=BUDGET_TOL_KWH):
    lo,hi,_,_=trade
    r=np.asarray(residual,float)
    return tuple((a,b,float(dt*np.abs(r[a:b]).sum()+tol))
                 for a,b in ((0,lo),(hi,len(r))) if a<b)


def attach(agent, choose, day_in_block):
    """Wrap one agent's act call. Single-process sequential native rollouts only.

    The first solve remains the original backed baseline. A nonzero proposal
    receives a second solve with the requested trade fixed and with the
    baseline's outside-block imbalance budgets. Reject rather than approximate
    an infeasible correction. Native act still applies its RT guard and audits.
    """
    import combined60.mpc as mpc
    original_act=agent.act
    original_solve=mpc.solve_in_day
    signature=inspect.signature(original_solve)
    records=[]
    agent.residual_records=records
    if not agent.backed_trade:
        raise ValueError("Residual requires backed baseline")

    def act(obs):
        gate=int(agent.env.t)
        context=agent._day_ahead_context_chunks(obs)

        def wrapped(*args,**kwargs):
            bound=signature.bind(*args,**kwargs)
            p=bound.arguments
            trade=p.get("trade")
            # No intervention on RT-only, no-trade reference, or failed baseline.
            if trade is None:
                return original_solve(*args,**kwargs)
            if not p.get("backed_trade",False):
                raise RuntimeError("Unbacked trade in residual path")
            plan,y=original_solve(*args,**kwargs)
            diag=p.get("diagnostics")
            if diag is None:
                raise RuntimeError("Missing original MPC diagnostics")
            base=dict(diag,baseline_y_kw=float(y))
            x=features(p,base,gate=gate,day_in_block=day_in_block,
                capacity=agent.battery_cfg.e_max_kwh,
                dam=context[gate:gate+len(p["pv"]),1])
            action_index=int(choose(x))
            if not 0<=action_index<len(ACTIONS_KW):
                raise ValueError("Invalid residual action")
            requested=correction_bounds(trade,float(y),action_index)
            row=dict(gate_t=gate,delivery_start=gate+trade[0],delivery_stop=gate+trade[1],
                baseline_kw=float(y),action_index=action_index,
                residual_requested_kw=float(ACTIONS_KW[action_index]),
                target_clipped_kw=requested[2],executed_kw=float(y),
                status="zero" if action_index==0 else "clipped_zero",
                accepted=False,baseline_objective_eur=float(base["objective"]),
                candidate_objective_eur=float(base["objective"]),
                baseline_terminal_kwh=float(base["terminal_energy_kwh"]),
                candidate_terminal_kwh=float(base["terminal_energy_kwh"]))
            row.update({"s_"+k:float(v) for k,v in zip(FEATURES,x)})
            records.append(row)
            if action_index==0 or abs(requested[2]-y)<1e-4:
                return plan,y
            candidate={}
            # Parameter binding avoids relying on the positional argument layout.
            p["trade"]=requested
            p["diagnostics"]=candidate
            p["imbalance_budgets"]=tuple(p.get("imbalance_budgets",()))+outside_budgets(
                trade,base["planned_imbalance_kw"],p["dt"])
            try:
                new_plan,new_y=original_solve(*bound.args,**bound.kwargs)
            except (RuntimeError,mpc.cp.error.SolverError) as err:
                row.update(status="rejected",reason=str(err))
                return plan,y
            # Verify the returned trade and target residual: no unsupported execution.
            if (abs(new_y-requested[2])>2e-4 or
                candidate["planned_sidc_abs_imbalance_kwh"]>1e-3):
                row.update(status="rejected",reason="Candidate failed backing certification")
                return plan,y
            diag.clear()
            diag.update(candidate)
            row.update(status="accepted",accepted=True,executed_kw=float(new_y),
                candidate_objective_eur=float(candidate["objective"]),
                candidate_terminal_kwh=float(candidate["terminal_energy_kwh"]))
            return new_plan,new_y

        # Do not affect other agent calls or leave the solver patched after errors.
        with patch.object(mpc,"solve_in_day",wrapped):
            action=original_act(obs)
        for row in records[-1:]:
            if row["gate_t"]==gate:
                row["actual_order_kw"]=float(action["intraday"][0])
                row["executed_delta_kw"]=row["actual_order_kw"]-row["baseline_kw"]
        return action

    agent.act=act
    return records
