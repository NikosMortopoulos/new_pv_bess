"""Delivery-first risk-neutral MPC. Experiment 9 remains unchanged."""
from __future__ import annotations

import cvxpy as cp
import numpy as np

from run_exp6_native import physical_path
from run_native_mpc import meter_constraints, observed_activation_kw, TERMINAL_PENALTY
from run_exp8_joint import RiskAgent, H, S, EPS_KWH, eligible_blocks, scenario_window
from run_mpc_horizons import signal
from mpc_decision_trace import capture_solution, capture_solver, value as snapshot

# Explicit experimental choice: the old 25 kWh hourly allowance divided
# among four quarter-hours, enforced for EVERY modelled scenario.
SLOT_EPS_KWH = EPS_KWH / 4.
LEX_TOL_KWH = 1e-4
FEAS_TOL = 2e-4


def checked(prob):
    if prob.status not in (cp.OPTIMAL, cp.OPTIMAL_INACCURATE, cp.USER_LIMIT):
        return False
    if not all(v.value is not None and np.isfinite(v.value).all() for v in prob.variables()):
        return False
    return all(np.max(np.asarray(c.violation())) <= FEAS_TOL for c in prob.constraints)


def solve_delivery_window(bat, grid, dt, pvs, prices, id_price, e0, target,
                          cu, cd, activation_now, remaining, value, position, trades,
                          *, locked_steps, decision=None, time_limit=30., regularization=None):
    """Minimize predicted absolute delivery error, then maximize expected money.

    Every slot of the COMPLETE schedule is in the first objective, including
    DAM and previously accepted SIDC. New trades must pass strict conditional
    delivery bounds in every scenario. The second stage may not increase
    overall first-stage mismatch or any locked-slot mismatch. All errors are
    in kWh. Prioritize a feasible delivery-only incumbent if an economic
    solve is unsuccessful, rather than reverting to speculative dispatch.

    Experiment 11 opt-in: delivery priority applies to error in excess of
    the existing slot tolerance; positive tracking weights penalize all
    error in the economic tie-break. With no opt-in, Exp10 is unchanged.
    """
    pvs, prices = np.asarray(pvs, float), np.asarray(prices, float)
    pos, id_price = np.asarray(position,float), np.asarray(id_price,float)
    if pvs.ndim!=2 or pvs.shape!=prices.shape or pvs.shape[0] not in (1,S):
        raise ValueError("Invalid scenario shapes")
    ns,n=pvs.shape
    if n<1 or pos.shape!=(n,) or id_price.shape!=(n,) or not 0<=locked_steps<=n:
        raise ValueError("Invalid delivery window")
    if not all(np.isfinite(v).all() for v in (pvs,prices,pos,id_price)):
        raise ValueError("Nonfinite MPC inputs")
    band = SLOT_EPS_KWH if regularization is not None else 0.
    from exp11_weights import excess_kwh, tracking_cost_eur
    P,E=bat.p_pcs_kw,bat.e_max_kwh
    a=np.zeros(n); a[0]=activation_now
    q,e,m0,deg,cons=physical_path(bat,grid,dt,pvs[0],e0,cu,cd,a)
    meters=[m0]
    for pv in pvs[1:]:
        ex,im,gcons=meter_constraints(pv,q+a,
            grid.export_cap_kw if grid.allow_export else 0.,
            grid.import_cap_kw if grid.allow_import else 0.,P)
        cons+=gcons
        meters.append((1-grid.loss_frac)*ex-(1+grid.loss_frac)*im)

    ys,zs=[],[]; newpos=pos; id_cash=0.
    # Bounds are those of the native commercial position/action space.
    for lo,hi,lb,ub in trades:
        if not (locked_steps<=lo<hi<=n and lb<=0<=ub):
            raise ValueError("Trade overlaps closed gate or invalid bounds")
        mask=np.zeros(n); mask[lo:hi]=1.
        y=cp.Variable(name=f"id_{lo}_{hi}_kw")
        z=cp.Variable(boolean=True,name=f"id_{lo}_{hi}_enabled")
        cons += [y>=lb*z,y<=ub*z]
        ys.append(y); zs.append(z)
        newpos=newpos+mask*y
        id_cash+=dt/1000.*float(id_price@mask)*y

    # Every committed interval is accounted for, including slots where no
    # SIDC trade is currently possible. No binary can switch this off.
    errors=[dt*(m-a-newpos) for m in meters]
    slack=cp.Variable((ns,n),nonneg=True,name="delivery_abs_kwh")
    for j,err in enumerate(errors):
        cons += [slack[j]>=err-band,slack[j]>=-err-band]
    # Conditional strict backing only for NEW trade(s). The big-M follows
    # from metered injection, requested activation and schedule power bounds.
    grid_bound=max(grid.export_cap_kw,grid.import_cap_kw)
    big=dt*(grid_bound*(1+grid.loss_frac)+grid_bound+P)+SLOT_EPS_KWH+1.
    for (lo,hi,_,_),z in zip(trades,zs):
        for err in errors:
            cons += [err[lo:hi]<=SLOT_EPS_KWH+big*(1-z),
                    -err[lo:hi]<=SLOT_EPS_KWH+big*(1-z)]

    ret=cp.hstack([dt/1000.*(p@(m-a-newpos))+id_cash-deg
                   for p,m in zip(prices,meters)])
    # Keep Experiment 9 terminal treatment and physical dynamics fixed.
    emin,emax=bat.soc_min*E,bat.soc_max*E
    eta=float(np.clip(bat.eta_nom,.85,.995)); aux=bat.aux_kw
    sd=1-bat.self_discharge_per_day*dt/24
    lo=hi=target
    for _ in range(remaining):
        lo=max(emin,lo/sd-dt*eta*max(P-cd-aux,0.))
        hi=min(emax,hi/sd+dt/eta*(max(P-cu,0.)+aux))
    ts=cp.Variable(2,nonneg=True,name="terminal_slack_kwh")
    cons += [e[-1]+ts[0]>=lo,e[-1]-ts[1]<=hi]
    continuation=value*e[-1] if remaining else 0.
    economic=cp.sum(ret)/ns-TERMINAL_PENALTY*cp.sum(ts)+continuation
    unregularized=economic
    if regularization is not None:
        rho_pos,rho_neg,weight_spread=regularization.weights(prices,id_price)
        cost=sum(cp.sum(cp.multiply(rho_pos[j],cp.pos(err))+
                        cp.multiply(rho_neg[j],cp.pos(-err)))
                 for j,err in enumerate(errors))/(1000.*ns)
        economic=economic-cost
    delivery=cp.sum(slack)/ns

    # Stage 1 is in physical units, independent of forecast prices.
    first=cp.Problem(cp.Minimize(delivery),cons)
    first.solve(solver="HIGHS",time_limit=time_limit,mip_rel_gap=0.,mip_abs_gap=1e-5)
    if decision is not None:
        stats={}; capture_solver(stats,first)
        decision.update({"delivery_"+k:v for k,v in stats.items()})
    if not checked(first):
        raise RuntimeError(f"No feasible delivery-first plan: {first.status}")
    best=float(first.value)
    first_vars=[(v,np.array(v.value,copy=True)) for v in first.variables()]
    # The closed-gate positions are irrevocable. Protect each of their
    # per-scenario errors from increasing in the economic tie-break.
    first_err=np.stack([np.asarray(err.value,float) for err in errors])
    second_cons=cons+[delivery<=best+LEX_TOL_KWH]
    if locked_steps:
        locked_abs=np.maximum(np.abs(first_err[:,:locked_steps]),band)+LEX_TOL_KWH
        for j,err in enumerate(errors):
            second_cons += [err[:locked_steps]<=locked_abs[j],-err[:locked_steps]<=locked_abs[j]]
    second=cp.Problem(cp.Maximize(economic),second_cons)
    use_economic=False
    # Only use the profit stage if the delivery minimum is certified by
    # the backend. A time-limited incumbent is executed delivery-first.
    if first.status==cp.OPTIMAL:
        try:
            second.solve(solver="HIGHS",time_limit=time_limit,mip_rel_gap=.002)
            use_economic=checked(second)
        except cp.error.SolverError:
            use_economic=False
    if decision is not None:
        st={}; capture_solver(st,second)
        decision.update({"economic_"+k:v for k,v in st.items()})
    if not use_economic:
        # CVXPY may clear values on unsuccessful calls; restore snapshots.
        for v,val in first_vars:
            v.save_value(val)
    err_final=np.stack([np.asarray(err.value,float) for err in errors])
    first_excess=excess_kwh(first_err,band)
    final_excess=excess_kwh(err_final,band)
    mismatch=float(final_excess.sum()/ns)
    if mismatch>best+LEX_TOL_KWH+FEAS_TOL:
        raise RuntimeError("Delivery priority violated")
    if locked_steps and np.max(final_excess[:,:locked_steps]-first_excess[:,:locked_steps])>LEX_TOL_KWH+FEAS_TOL:
        raise RuntimeError("Closed-gate delivery priority violated")
    status=str(second.status if use_economic else first.status)
    if decision is not None:
        # Reuse the proven trace export shape. Its objective must be the
        # economic expression even when the first-stage incumbent is used.
        from types import SimpleNamespace
        chosen=second if use_economic else first
        capture_solver(decision,chosen)
        trace_prob=SimpleNamespace(value=float(economic.value),variables=chosen.variables,
                                     constraints=chosen.constraints)
        capture_solution(decision,trace_prob,q,e,meters,a,newpos,ys,zs,
            [np.zeros(ns) for _ in zs],ret,id_cash,deg,ts,continuation,
            None,None,lo,hi,dt,prices,EPS_KWH,0.,1/3,TERMINAL_PENALTY,E)
        decision.update(delivery_min_kwh=best,delivery_final_kwh=mismatch,
            delivery_extra_kwh=mismatch-best,delivery_locked_initial_kwh=float(first_excess[:,:locked_steps].sum()/ns),
            delivery_locked_final_kwh=float(final_excess[:,:locked_steps].sum()/ns),
            slot_tolerance_kwh=SLOT_EPS_KWH,delivery_stage_certified=first.status==cp.OPTIMAL,
            economic_stage_used=use_economic,delivery_phase1_error_kwh=first_err)
        if regularization is not None:
            reg_cost=tracking_cost_eur(err_final,rho_pos,rho_neg)
            cost_eur=float(reg_cost.sum()/ns)
            decision.update(delivery_metric="excess_above_slot_band",
                delivery_priority_band_kwh=band,
                phase1_absolute_error_kwh=float(np.abs(first_err).sum()/ns),
                final_absolute_error_kwh=float(np.abs(err_final).sum()/ns),
                tracking_mode=regularization.mode,rho0_eur_mwh=regularization.rho0,
                tracking_gamma=regularization.gamma,
                tracking_rho_pos_eur_mwh=rho_pos,tracking_rho_neg_eur_mwh=rho_neg,
                tracking_weight_spread_eur_mwh=weight_spread,
                tracking_cost_slot_eur=reg_cost,tracking_cost_eur=cost_eur,
                tracking_contribution_eur=-cost_eur,
                unregularized_economic_objective_eur=float(unregularized.value),
                objective_residual_eur=decision["objective_residual_eur"]+cost_eur)
    return np.asarray(q.value,float),[float(y.value) for y in ys],status,use_economic


class DeliveryAgent(RiskAgent):
    """Identical D1, forecasts, timing and guard; new opt-in delivery-first policy."""
    def reset(self):
        super().reset()
        self.delivery_only_solves=0
        self.delivery_certified_solves=0

    def solve_window(self,*args,**kwargs):
        return solve_delivery_window(*args,**kwargs)

    def act(self,obs):
        mask=np.asarray(obs["action_mask"]); action=self._blank_action()
        if mask[0]>.5:
            plan=self._build_d1_plan(obs)
            self._day_ahead_schedule=self._clip_day_ahead(plan["schedule"])
            self._d1_cap_up_kw=float(plan["cap_up"]); self._d1_cap_down_kw=float(plan["cap_down"])
            action["day_ahead"]=self._day_ahead_schedule.copy()
            action["day_ahead_afrr"]=np.array([self._d1_cap_up_kw,self._d1_cap_down_kw],np.float32)
        t,L=int(self.env.t),int(self.env.episode_len)
        x=np.asarray(obs["physical"],float); cu,cd=self._d1_cap_up_kw,self._d1_cap_down_kw
        a=observed_activation_kw(self.env,x,cu,cd)
        target=self._target_slice()
        due=bool(mask[1]>.5 and target.start<target.stop)
        decision=None
        if t%2==0 or due:
            end=min(L,t+H); n=end-t
            context=self._day_ahead_context_chunks(obs)
            pv=np.maximum(context[t:end,0].copy(),0.); pv[0]=max(x[2],0.)
            dam,spread=self.forecast_cache[(int(self.env._i0),t)]
            price=signal(dam[:n],spread[:n],"D",True,self.dt_hours)
            source_days=[]
            if self.scenario_mode=="point":
                pvs,prices=pv[None,:],price[None,:]
            else:
                pvs,prices=scenario_window(self.scenario_lib,pv,dam[:n],price,t,
                    bool(mask[0]>.5),self.env._wx_visible_steps,self.battery_cfg.p_pcs_kw,source_days)
            ids=np.asarray(self.env.id_adjustment_profile_kw[t:end],float)
            pos=np.asarray(self._day_ahead_schedule[t:end],float)+ids
            specs=eligible_blocks(t,end,L,self.env.intraday_gate_steps,self.env.intraday_block_steps,due,self.future)
            trades=[]
            for g,lo,hi in specs:
                lb,ub=self._position_bounds_kw(slice(lo,hi))
                lb=max(lb,float(self.action_space["intraday"].low[0])); ub=min(ub,float(self.action_space["intraday"].high[0]))
                pos[lo-t:hi-t]=self._day_ahead_schedule[lo:hi]
                trades.append((lo-t,hi-t,lb,ub))
            next_gate=t if due else t+((-t)%self.env.intraday_block_steps or self.env.intraday_block_steps)
            locked=min(n,next_gate+self.env.intraday_gate_steps-t)
            # Solver status and priority diagnostics are cheap enough to
            # collect without full trajectories on normal runs.
            if self.decision_trace:
                probs=self.regime_trace.get((int(self.env._i0),t))
                decision=dict(gate_t=t,end_t=end,dt_h=self.dt_hours,current_sidc_due=due,
                    scenario_mode=self.scenario_mode,delivery_constraints=True,beta=0.,
                    initial_energy_kwh=float(x[1]),initial_soc=float(x[0]),cap_up_kw=cu,cap_down_kw=cd,
                    target_energy_kwh=self.soc_target*self.battery_cfg.e_max_kwh,
                    mean_pv_kw=pv.copy(),mean_imb_price_eur_mwh=price.copy(),
                    dam_price_eur_mwh=dam[:n].copy(),regime_spread_eur_mwh=spread[:n].copy(),
                    regime_probabilities=None if probs is None else probs[:n].copy(),
                    scenario_pv_kw=pvs.copy(),scenario_imb_price_eur_mwh=prices.copy(),
                    scenario_source_days=source_days,scenario_count=len(pvs),
                    id_price_eur_mwh=context[t:end,2].copy(),base_position_kw=pos.copy(),
                    dam_position_kw=self._day_ahead_schedule[t:end].copy(),existing_id_position_kw=ids.copy(),
                    trade_specs=list(specs),trade_bounds=list(trades),terminal_curve=None,
                    terminal_value_eur_per_kwh=self.value,terminal_mode="none" if end==L else "fixed",
                    terminal_context=None,observed_activation_kw=a,accepted=False,fallback_status="not_used",
                    locked_steps=locked)
                self.decisions.append(decision)
            try:
                self.plan,ys,status,economic=self.solve_window(self.battery_cfg,self.grid_cfg,
                    self.dt_hours,pvs,prices,context[t:end,2],x[1],
                    self.soc_target*self.battery_cfg.e_max_kwh,cu,cd,a,L-end,self.value,pos,trades,
                    locked_steps=locked,decision=decision)
                self.limited_solves+=int(status==cp.USER_LIMIT)
                self.delivery_only_solves+=int(not economic)
                self.delivery_certified_solves+=int(economic or status==cp.OPTIMAL)
                self.prospective_trades+=sum(g>t for g,_,_ in specs)
                if due:
                    if not specs or specs[0][0]!=t: raise RuntimeError("Missing eligible trade")
                    action["intraday"]=self._clip_intraday(np.array([ys[0]],np.float32))
                    self.id_abs_kwh+=abs(float(action["intraday"][0]))*(target.stop-target.start)*self.dt_hours
                    self.id_solves+=1
                if decision is not None: decision["accepted"]=True
            except (RuntimeError,cp.error.SolverError) as exc:
                self.solve_failures+=1; self.id_failures+=int(due); self.risk_fallbacks+=1
                self.plan=np.empty(0)
                if decision is not None: decision.update(error=str(exc),fallback_status="tracking")
            self.plan_gate=t
        idx=t-self.plan_gate
        if not 0<=idx<len(self.plan):
            # No speculative fallback; track the actually committed position
            # using current measured PV, activation and meter losses.
            scheduled=float(self._day_ahead_schedule[t])+float(self.env.id_adjustment_profile_kw[t])
            meter_target=scheduled+a
            injection=meter_target/(1-self.grid_cfg.loss_frac if meter_target>=0 else 1+self.grid_cfg.loss_frac)
            q=injection-max(x[2],0.)-a
            self.fallback_steps+=1
        else: q=float(self.plan[idx])
        dis,ch=self.env.battery.directional_limits_kw()
        if self.env.battery.energy_limited_power:
            ed,ec=self.env.battery.energy_limits_kw(self.dt_hours); dis,ch=min(dis,ed),min(ch,ec)
        lo,hi=-self.battery_cfg.p_pcs_kw+cd,self.battery_cfg.p_pcs_kw-cu
        safe_lo,safe_hi=max(lo,-ch-a),min(hi,dis-a)
        if safe_lo<=safe_hi: applied=float(np.clip(q,safe_lo,safe_hi))
        else:
            self.guard_infeasible+=1
            applied=float(np.clip(np.clip(q,-ch-a,dis-a),lo,hi))
        self.guard_interventions+=int(abs(applied-q)>1e-5)
        action["real_time"]=self._clip_low_level(applied)
        if decision is not None:
            decision.update(selected_plan_kw=self.plan.copy(),unclipped_rt_kw=q,
                submitted_rt_kw=float(action["real_time"][0]),
                submitted_sidc_kw=float(action["intraday"][0]) if due else None,
                guard_lower_kw=safe_lo,guard_upper_kw=safe_hi)
        return action
