"""Reuse an exact native trajectory up to each counterfactual gate.

No simplification of physical dynamics, optimization, or settlement.
The original slow replay remains the reference implementation.
"""
from __future__ import annotations
import copy
import numpy as np


class SnapshotUnavailable(RuntimeError):
    """Copying simulator/agent state is unsupported; use the reference replay."""


def same_prefix(env, reward, info, baseline, t):
    ref=baseline.iloc[t]
    if (not np.isclose(float(env.battery.soc),float(ref.soc),atol=2e-5) or
        not np.isclose(float(reward),float(ref.reward),atol=1e-4) or
        not np.isclose(float(info["scheduled_position_kw"]),float(ref.scheduled_position_kw),atol=1e-3)):
        raise RuntimeError(f"Fast prefix replay mismatch at slot {t}")


def clone(env,agent,obs,fs):
    # Joint copy preserves aliases, including agent.env, battery, action space,
    # random generators and any mutable episode state. Only read-only vintage
    # features and exogenous forecast caches are shared.
    memo={id(fs):fs}
    for name in ("forecast_cache","downside_cache"):
        value=getattr(agent,name,None)
        if value is not None:memo[id(value)]=value
    # The D1 agent caches a compiled CVXPY problem, including a native
    # Clarabel DefaultSolver that cannot be pickled/deep-copied. This cache
    # is only needed to build/solve D1, not to execute the accepted schedule.
    # Never discard it if the day-ahead gate is still open. Keep the parent
    # cache intact and preserve every other field in the branch.
    d1_cache=getattr(agent,"_d1_cache",None)
    if d1_cache is not None:
        mask=np.asarray(obs.get("action_mask",[]),float)
        if mask.size==0 or mask.flat[0]>.5 or int(env.t)<=0:
            raise SnapshotUnavailable("Cannot omit compiled D1 cache before commitment")
        memo[id(d1_cache)]=None
    try:
        e,a,o=copy.deepcopy((env,agent,obs),memo)
    except Exception as exc:
        raise SnapshotUnavailable(str(exc)) from exc
    if e is env or a is agent or e.battery is env.battery or a.env is not e:
        raise SnapshotUnavailable("Deepcopy did not isolate simulator and agent")
    return e,a,o


def replay_branches(env,fs,agent_for,day,seed,pending,baseline,tail,context_fn):
    """Yield (gate, SOC, result, context); only requested branches run.

    The prefix trajectory is never modified by a counterfactual. The cloned
    agent retains its earlier plans, D1 commitment and solver counters.
    """
    if not pending:return
    gates={}
    for t,soc in pending:gates.setdefault(t,[]).append(soc)
    a=agent_for(day,.5);a.reset()
    obs,_=env.reset(options={"day":int(day),"soc_init":.5,"activation_seed":int(seed)})
    for t in range(max(gates)+1):
        if t in gates:
            before=float(obs["physical"][0])
            context=context_fn(env,fs,a,obs,day,t)
            for soc in gates[t]:
                e,branch,o=clone(env,a,obs,fs)
                e.battery.soc=float(soc);o=e._get_obs()
                if not np.isclose(float(o["physical"][0]),soc,atol=1e-5):
                    raise RuntimeError("Fast SOC intervention did not reach observation")
                suffix=abs_imbalance=throughput=shortfall=0.
                for k in range(t,e.episode_len):
                    o,reward,terminated,truncated,info=e.step(branch.act(o))
                    suffix+=float(reward-info["dam_eur"]-info["afrr_capacity_eur"])
                    abs_imbalance+=abs(float(info["imbalance_kwh"]))
                    throughput+=float(info["throughput_kwh"])
                    shortfall+=float(info["shortfall_mwh"])
                    if bool(terminated or truncated)!=(k==e.episode_len-1):
                        raise RuntimeError("Incomplete fast intraday branch")
                final=float(e.battery.soc)
                result=dict(initial_soc=soc,observed_prebranch_soc=before,final_soc=final,
                    suffix_value_eur=suffix+tail*e.plant.battery.e_max_kwh*final,
                    solve_failures=int(branch.solve_failures),realized_abs_imbalance_kwh=abs_imbalance,
                    realized_throughput_kwh=throughput,realized_shortfall_mwh=shortfall)
                yield t,soc,result,context
        if t==max(gates):break
        obs,reward,terminated,truncated,info=env.step(a.act(obs))
        same_prefix(env,reward,info,baseline,t)
        if terminated or truncated:raise RuntimeError("Prefix terminated early")


def assert_parity(fast,reference):
    """Compare every exported target/diagnostic and every context feature."""
    for name in ("branch","context"):
        x,y=fast[name],reference[name]
        if x.keys()!=y.keys():raise RuntimeError(f"Fast {name} schema differs")
        for key in x:
            atol={"suffix_value_eur":1e-4,"realized_abs_imbalance_kwh":1e-4,
                  "realized_throughput_kwh":1e-4,"realized_shortfall_mwh":1e-7,
                  "final_soc":2e-6,"observed_prebranch_soc":2e-6}.get(key,1e-5)
            if not np.isclose(float(x[key]),float(y[key]),rtol=0.,atol=atol,equal_nan=True):
                raise RuntimeError(f"Fast replay parity failed {name}.{key}: {x[key]} vs {y[key]}")
