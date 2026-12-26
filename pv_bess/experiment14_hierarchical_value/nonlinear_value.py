"""Nonlinear deployment of Exp15E pretrained curves; no future realized data."""
from __future__ import annotations
import numpy as np
from run_15a import summarize_visible
from run_16 import CalibratedAgent
from run_exp6_native import PilotAgent
from decision_calibration import predict


from pwl_value import calibrated_curve


def projected_context(agent, obs, end):
    """Estimate the terminal-gate feature schema from CURRENT published vintage.
    Actual future PV/SOC/activation and future market publications are not read.
    Unknown activation is missing, as is any unavailable price signal.
    Future SIDC decisions are unknown; carry current net positions forward.
    """
    env,fs=agent.env,agent.fs
    t=int(env.t)
    x,_=fs.block_features(env.day_start_index(agent.day),t,fs.L)
    offset=end-t
    tail=x[offset:]
    pv=tail[:,fs.feat_names.index("pv_fc_t")]
    out=dict(slot=float(end),current_pv_kw=float(pv[0]),
             cap_up_kw=float(agent._d1_cap_up_kw),cap_down_kw=float(agent._d1_cap_down_kw),
             observed_activation_kw=np.nan)
    for name in ("pv_fc_t","dam_t","cup_t","cdn_t","id_spread_t"):
        out.update(summarize_visible(tail[:,fs.feat_names.index(name)],name))
    position=np.asarray(agent._day_ahead_schedule[end:],float)+np.asarray(env.id_adjustment_profile_kw[end:],float)
    out.update(summarize_visible(position,"position"))
    out.update(summarize_visible(position[:env.intraday_gate_steps],"locked_position"))
    dam,spread=agent.forecast_cache[(int(env._i0),t)]
    signal=dam[:len(spread)]+spread
    # Current cache frequently ends before the terminal gate. Do not fetch
    # the future-gate cache; the model imputer handles missing signal.
    visible=signal[offset:]
    if not len(visible): visible=np.full(1,np.nan)
    out.update(summarize_visible(visible,"imb_signal"))
    return out


class NonlinearAgent(CalibratedAgent):
    def __init__(self,*args,shifts=(0.,0.,0.,0.),**kwargs):
        self.shifts=tuple(shifts)
        super().__init__(*args,**kwargs)

    def reset(self):
        super().reset()
        self._d1_terminal_curve=None

    def _build_d1_plan(self,obs):
        # V1 is conditional on the next day's early publication vintage.
        a=self.gains["midnight"]
        if self.early_context is not None and (a or any(self.shifts[:2])):
            self._d1_terminal_curve=calibrated_curve(
                self.models["midnight"],self.early_context,self.battery_cfg.e_max_kwh,
                self.linear_midnight_value,a,*self.shifts[:2])
            self.calibration_records.append(dict(t=0,kind="midnight_curve",
                energy_knots=list(self._d1_terminal_curve[0]),values=list(self._d1_terminal_curve[1])))
        if not self.gains["flex"]:
            return PilotAgent._build_d1_plan(self,obs)

        # Predicted downstream cash excludes DAM/capacity and terminal reward.
        # Include expected terminal value once in the candidate score.
        original_fraction=self.config.reserve_max_fraction
        rows=[]; fallback=None
        for tag,frac in (("reference",original_fraction),("reserve25",.25),("reserve40",.40)):
            self.config.reserve_max_fraction=frac
            self.reserve_power_cap_kw=frac*self.battery_cfg.p_pcs_kw
            self._d1_cache=None
            plan=PilotAgent._build_d1_plan(self,obs)
            state=(int(self.d1_fallback),self.d1_solver_status,self.d1_solver_retry)
            if tag=="reference": fallback=(plan,state,frac)
            if state[0]: continue
            ctx=self._d1_features(obs,plan)
            dt=self.dt_hours/1000.
            known=float(dt*(self._episode_dam_prices(obs)@np.asarray(plan["schedule"],float)
                +sum(np.sum(v)*plan[k] for v,k in zip(self._episode_afrr_cap_prices(obs),("cap_up","cap_down")))))
            downstream=float(predict(self.models["flex"],ctx)[0])
            energy=float(plan["terminal_energy_kwh"])
            terminal=(self.linear_midnight_value*(energy-.5*self.battery_cfg.e_max_kwh)
                      if self._d1_terminal_curve is None else float(np.interp(energy,*self._d1_terminal_curve)))
            score=known+self.gains["flex"]*downstream+terminal
            rows.append((score,tag,plan,state,frac,known,downstream,energy,terminal))
        if rows:
            _,selected,plan,state,frac,*_=max(rows,key=lambda x:x[0])
        else:
            plan,state,frac=fallback; selected="fallback"
        self.calibration_records.extend(dict(t=0,kind="d1_candidate",name=tag,score=score,
            known_cash=known,predicted_downstream=downstream,terminal_energy_kwh=energy,
            terminal_value=term,selected=tag==selected) for score,tag,_,_,_,known,downstream,energy,term in rows)
        self.d1_fallback,self.d1_solver_status,self.d1_solver_retry=state
        self.config.reserve_max_fraction=frac
        self.reserve_power_cap_kw=frac*self.battery_cfg.p_pcs_kw
        self._d1_cache=None
        return plan

    def _terminal_curve_for_gate(self,obs,end):
        t=int(self.env.t)
        if end==self.env.episode_len:
            return self._d1_terminal_curve
        a=self.gains["intraday"]
        slots=self.models["intraday"].get("branch_slots",[24,48,72])
        if not (a or any(self.shifts[2:])) or not min(slots)<=end<=max(slots):
            return None
        ctx=projected_context(self,obs,end)
        curve=calibrated_curve(self.models["intraday"],ctx,self.battery_cfg.e_max_kwh,
                               self.linear_day_value,a,*self.shifts[2:])
        self.calibration_records.append(dict(t=t,kind="intraday_projected_curve",terminal_slot=end,
            energy_knots=list(curve[0]),values=list(curve[1]),signal_coverage=ctx["imb_signal_coverage"]))
        return curve

    def act(self,obs):
        # Bypass 16A's current-SOC marginal proxy.
        return PilotAgent.act(self,obs)
