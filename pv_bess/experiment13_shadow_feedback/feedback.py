"""Experimental, instance-local two-pass D1 adapter; original joint MPC unchanged."""
import time
import numpy as np
from valuation import Plant, solve_path, validate_gradient

def attach_feedback(agent, id_spread, imb_spread, *, alpha=.5, trust_dam=30.,
                    trust_reserve=40., check_duals=True):
    """Attach only to a newly constructed original_joint instance.
    Never pass an in-day cache to the D1 valuation. Spreads are frozen prior
    historical medians. Original context DAM/capacity is benchmark information.
    """
    import cvxpy as cp
    if not 0<=alpha<=1 or min(trust_dam,trust_reserve)<=0:
        raise ValueError("Invalid feedback configuration")
    id_spread,imb_spread=np.asarray(id_spread,float),np.asarray(imb_spread,float)
    original=agent._build_d1_plan
    agent.feedback_log={}
    def build(obs):
        started=time.perf_counter()
        ref=original(obs)
        log=agent.feedback_log
        log.clear(); log.update(alpha=alpha,trust_dam_kw=trust_dam,
          trust_reserve_kw=trust_reserve, status='reference',reference=ref)
        def finish(status,plan):
            log.update(status=status,elapsed_seconds=time.perf_counter()-started)
            return plan
        if alpha==0: return finish('alpha_zero',ref)
        if 'battery_kw' not in ref: return finish('original_fallback',ref)
        n=len(ref['schedule'])
        if id_spread.shape!=(n,) or imb_spread.shape!=(n,): raise ValueError('Spread shape')
        prob,h=agent._d1_problem(n)
        if prob.status!=cp.OPTIMAL: return finish('reference_not_optimal',ref)
        bat,grid=agent.battery_cfg,agent.grid_cfg
        p=Plant(P=bat.p_pcs_kw,E=bat.e_max_kwh,emin=bat.e_max_kwh*bat.soc_min,
          emax=bat.e_max_kwh*bat.soc_max,eta=agent.eta,aux=bat.aux_kw,
          sd=agent.self_discharge_factor,export=grid.export_cap_kw if grid.allow_export else 0.,
          import_=grid.import_cap_kw if grid.allow_import else 0.,
          loss=grid.loss_frac,dt=agent.dt_hours,sustain=max(agent.dt_hours,agent.config.reserve_sustain_hours),
          buffer=agent.reserve_soc_buffer_kwh,taper=max(bat.taper_margin_soc*bat.e_max_kwh,1e-6),
          trade=float(min(-agent.action_space['intraday'].low[0],agent.action_space['intraday'].high[0])),
          degradation=bat.deg_eur_per_kwh_throughput)
        # Extract ONLY D1 populated parameters, not actual PV, activation,
        # later auction prices, or the precomputed RT regime cache.
        pv=np.asarray(h['pv'].value,float); dam=np.asarray(h['dam'].value,float)
        e0=float(h['e_init'].value)
        x0=np.r_[ref['schedule'],ref['cap_up'],ref['cap_down']].astype(float)
        term_value=float(agent.value)
        def estimate(x): return solve_path(x,e0,pv,dam+id_spread,dam+imb_spread,p,term_value,
            block=agent.env.intraday_block_steps,gate=agent.env.intraday_gate_steps)
        log.update(forecast_pv_kw=pv,dam_eur_mwh=dam,id_eur_mwh=dam+id_spread,
                   imbalance_eur_mwh=dam+imb_spread,activation_forecast='zero',
                   initial_energy_kwh=e0,terminal_value_eur_kwh=term_value)
        try:
            v0=estimate(x0)
            log['reference_valuation']=v0
            if check_duals:
                checks=validate_gradient(x0,estimate)
                log['finite_difference_checks']=checks
                if not all(c['passed'] for c in checks):
                    return finish('dual_validation_failed',ref)
            g=v0['gradient']
            x=cp.hstack([h['schedule'],h['cap_up'],h['cap_down']])
            k=p.dt/1000.
            cash=k*(h['dam']@h['schedule']+h['up_sum']*h['cap_up']+h['down_sum']*h['cap_down'])
            # Blend, rather than double count native planning penalties and
            # downstream tracking/terminal/degradation terms.
            native=prob.objective.expr
            native0=float(native.value); cash0=float(cash.value)
            bound=np.r_[np.full(n,trust_dam),trust_reserve,trust_reserve]
            tangent=v0['Q']+g@(x-x0)
            blended=(1-alpha)*native+alpha*(cash+tangent)
            second=cp.Problem(cp.Maximize(blended),list(prob.constraints)+[x-x0<=bound,x-x0>=-bound])
            second.solve(solver=agent.config.solver,warm_start=False,
              max_iter=agent.config.solver_max_iter,verbose=False)
            if second.status!=cp.OPTIMAL or x.value is None:
                return finish('second_solve_failed',ref)
            if any(np.max(np.asarray(c.violation()))>2e-4 for c in second.constraints):
                return finish('second_constraint_violation',ref)
            plan=dict(schedule=agent._clip_day_ahead(h['schedule'].value),
                cap_up=float(np.clip(h['cap_up'].value,0,agent.reserve_power_cap_kw)),
                cap_down=float(np.clip(h['cap_down'].value,0,agent.reserve_power_cap_kw)),
                battery_kw=np.asarray(h['p_dis'].value-h['p_ch'].value),
                planned_imbalance_abs_kw=np.asarray(h['imbalance_abs'].value))
            x1=np.r_[plan['schedule'],plan['cap_up'],plan['cap_down']]
            v1=estimate(x1)
            pred=float(g@(x1-x0)); actual=float(v1['Q']-v0['Q'])
            gain=(1-alpha)*(float(native.value)-native0)+alpha*(float(cash.value)-cash0+actual)
            log.update(candidate=plan,candidate_valuation=v1,
                tangent_delta_eur=pred,revalued_Q_delta_eur=actual,blended_gain_eur=gain,
                original_objective_reference_eur=native0,original_objective_candidate_eur=float(native.value),
                reference_d1_cash_eur=cash0,candidate_d1_cash_eur=float(cash.value),
                dam_cash_delta_eur=float(k*dam@(x1[:n]-x0[:n])),
                reserve_up_cash_delta_eur=float(k*h['up_sum'].value*(x1[-2]-x0[-2])),
                reserve_down_cash_delta_eur=float(k*h['down_sum'].value*(x1[-1]-x0[-1])),
                trust_region_active=np.isclose(np.abs(x1-x0),bound,atol=.01))
            # Refuse candidates based on material fictitious mode overlap or
            # non-native below-cap curtailment. PCC is a separate strict screen
            # on candidate forecasts, not evidence of actual reserve delivery.
            if gain<=1e-6: return finish('no_revalued_gain',ref)
            for key in ('simultaneous_dc_kw','simultaneous_grid_kw','voluntary_curtail_kw'):
                if v1[key]>.01: return finish('relaxation_not_physical_'+key,ref)
            if max(np.max(v1['pcc_up_deficit_kw']),np.max(v1['pcc_down_deficit_kw']))>.01:
                return finish('forecast_pcc_reserve_deficit',ref)
            return finish('candidate_accepted_forecast_only',plan)
        except (RuntimeError, ValueError, cp.error.SolverError) as err:
            log['error']=str(err)
            return finish('valuation_or_solver_failure',ref)
    agent._build_d1_plan=build
    return agent
