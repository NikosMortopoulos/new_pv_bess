"""Native economic MPC and joint SIDC/RT orchestration (original solver bodies).
D-1 optimization is inherited from local day_ahead.py. RT projection uses local safety.py.
"""
from __future__ import annotations
import copy
import cvxpy as cp
import numpy as np
from .day_ahead import DayAheadOnlyAgent
from .forecasting import signal, GATE_STEP, CASES
from .safety import meter_kw, reserve_feasible_interval, minimum_imbalance_interval, fixed_delivery_trade_audit

TERMINAL_PENALTY = .5  # EUR/kWh of forecast end-of-day deviation, not settled revenue


def observed_activation_kw(env, physical, cu, cd):
    """Reuse the plant's actual signal conversion (fraction or absolute kW)."""
    return float(env._activation_from_signal(float(physical[12]), cu)
                 - env._activation_from_signal(float(physical[13]), cd))


def meter_constraints(pv, battery, export_cap, import_cap, rating):
    """Exact clipping at the PCC; no independent voluntary curtailment action."""
    n = len(pv)
    ex, im, spill, unserved = (cp.Variable(n, nonneg=True) for _ in range(4))
    z, zo, zu = (cp.Variable(n, boolean=True) for _ in range(3))
    # battery is bounded in +/-rating by the prediction model.
    cons = [
        ex <= export_cap*z, im <= import_cap*(1-z),
        zo <= z, zu <= 1-z,
        ex >= export_cap*zo, im >= import_cap*zu,
        spill <= cp.multiply(np.maximum(pv+rating-export_cap,0.),zo),
        unserved <= cp.multiply(np.full(n,max(rating-import_cap,0.)),zu),
        ex-im+spill-unserved == pv+battery,
    ]
    return ex, im, cons


def terminal_pwl(energy, knots, values, *, concave_fast=False):
    """Exact graph of a one-dimensional piecewise-linear continuation value."""
    knots, values = np.asarray(knots,float), np.asarray(values,float)
    if (knots.ndim != 1 or len(knots)<2 or values.shape!=knots.shape
            or not np.isfinite(knots).all() or not np.isfinite(values).all()
            or np.any(np.diff(knots)<=0)):
        raise ValueError("Invalid terminal value curve")
    # Exact hypograph formulation for maximization of a concave PWL curve.
    # Default remains the exact graph for callers that require equality.
    slopes = np.diff(values)/np.diff(knots)
    if concave_fast and np.all(np.diff(slopes)<=0):
        v = cp.Variable()
        centered = values-values[len(values)//2]
        return v, [energy>=knots[0], energy<=knots[-1],
                   v<=centered[:-1]+cp.multiply(slopes, energy-knots[:-1])]
    w = cp.Variable(len(knots),nonneg=True)
    z = cp.Variable(len(knots)-1,boolean=True)
    constraints = [cp.sum(w)==1, cp.sum(z)==1, energy==knots@w,
                   w[0]<=z[0], w[-1]<=z[-1]]
    if len(knots)>2:
        constraints += [w[1:-1]<=z[:-1]+z[1:]]
    return (values-values[len(values)//2])@w, constraints


def solve_native_window(bat, grid, dt, pv, price, e0, target, cu, cd,
                        activation_now, remaining, value, terminal_curve=None):
    """MILP prediction model. Base power is the only executed control variable.

    Nominal efficiency; auxiliary drain and directional taper modelled.
    Current activation observed, future activation predicted zero; nominal
    reserve power headroom retained. Terminal penalty is soft because true
    execution has load-dependent efficiency and unpredictable activation.
    """
    pv, price = np.asarray(pv,float), np.asarray(price,float)
    n = len(pv)
    if n < 1 or price.shape != (n,) or not np.isfinite(pv).all() or not np.isfinite(price).all() or np.any(pv<0):
        raise ValueError("Invalid native MPC forecast")
    P, E = bat.p_pcs_kw, bat.e_max_kwh
    emin, emax = bat.soc_min*E, bat.soc_max*E
    eta = float(np.clip(bat.eta_nom, .85, .995))
    sd = 1-bat.self_discharge_per_day*dt/24
    aux = bat.aux_kw
    a = np.zeros(n); a[0] = activation_now
    base = cp.Variable(n)
    actual = base+a
    d,c = cp.Variable(n,nonneg=True),cp.Variable(n,nonneg=True)
    z = cp.Variable(n,boolean=True)
    e = cp.Variable(n+1)
    cons = [
        base >= -P+cd, base <= P-cu,
        actual >= -P, actual <= P,
        d-c == actual+aux,
        d <= (P+aux)*z, c <= (P+aux)*(1-z),
        e[0] == float(np.clip(e0,emin,emax)), e >= emin, e <= emax,
        e[1:] == sd*(e[:-1]-dt/eta*d+dt*eta*c),
    ]
    margin = max(bat.taper_margin_soc*E,1e-6)
    cons += [actual <= P/margin*(e[:-1]-emin),
             -actual <= P/margin*(emax-e[:-1])]
    exmax = grid.export_cap_kw if grid.allow_export else 0.
    immax = grid.import_cap_kw if grid.allow_import else 0.
    ex,im,gcons = meter_constraints(pv,actual,exmax,immax,P)
    cons += gcons
    meter = (1-grid.loss_frac)*ex-(1+grid.loss_frac)*im
    # Keep midnight target reachable in the approximate zero-activation model.
    # Soft slacks prevent hard infeasibility from reserve/plant mismatch.
    dis = max(P-cu,0.)
    ch = max(P-cd-aux,0.)
    lower = upper = target
    for _ in range(remaining):
        lower = max(emin, lower/sd-dt*eta*ch)
        upper = min(emax, upper/sd+dt/eta*(dis+aux))
    slack = cp.Variable(2,nonneg=True)
    cons += [e[-1]+slack[0]>=lower, e[-1]-slack[1]<=upper]
    obj = dt/1000*(price@meter) - TERMINAL_PENALTY*cp.sum(slack)
    if remaining:
        if terminal_curve is None:
            obj += value*e[-1]
        else:
            continuation, cc = terminal_pwl(e[-1], *terminal_curve)
            cons += cc
            obj += continuation
    if bat.deg_eur_per_kwh_throughput:
        obj -= bat.deg_eur_per_kwh_throughput*dt*cp.norm1(actual)
    prob=cp.Problem(cp.Maximize(obj),cons)
    prob.solve(solver="HIGHS")
    if prob.status != cp.OPTIMAL or base.value is None:
        raise RuntimeError(f"Native prediction solve {prob.status}")
    result=np.asarray(base.value,float)
    if not np.isfinite(result).all() or any(np.max(np.asarray(cn.violation()))>1e-4 for cn in cons):
        raise RuntimeError("Native prediction feasibility check failed")
    return result


class NativeEconomicAgent(DayAheadOnlyAgent):
    """Original D-1 QP, no SIDC, economic base-power dispatch at L3."""

    def __init__(self, env, fs, forecast_cache, case, informed, value, soc_target):
        self.fs, self.forecast_cache = fs, forecast_cache
        self.case, self.informed, self.value, self.soc_target = case,informed,value,soc_target
        super().__init__(env)

    def reset(self):
        super().reset()
        self.plan = np.empty(0)
        self.plan_gate = -1
        self.fallback_steps = 0
        self.solve_failures = 0
        self.guard_interventions = 0
        self.guard_infeasible = 0

    def _terminal_curve(self, obs, end):
        return None

    def _rbc_realtime_dispatch_kw(self, obs):
        # DayAheadOnlyAgent.act has already constructed the original D-1 plan.
        t, L = int(self.env.t), int(self.env.episode_len)
        physical = np.asarray(obs["physical"],float)
        cu,cd = self._d1_cap_up_kw,self._d1_cap_down_kw
        a = observed_activation_kw(self.env, physical, cu, cd)
        if t % GATE_STEP == 0:
            end = L if CASES[self.case] is None else min(L,t+CASES[self.case])
            n = end-t
            # This context is the original environment's observed weather
            # product, with its documented short-lead availability assumption.
            pv = self._day_ahead_context_chunks(obs)[t:end,0].copy()
            pv[0] = physical[2]
            pv = np.maximum(pv,0.)
            dam,spread = self.forecast_cache[(int(self.env._i0),t)]
            price = signal(dam[:n],spread[:n],self.case,self.informed,self.dt_hours)
            try:
                self.plan = solve_native_window(
                    self.battery_cfg,self.grid_cfg,self.dt_hours,pv,price,physical[1],
                    self.soc_target*self.battery_cfg.e_max_kwh,cu,cd,a,L-end,self.value,
                    terminal_curve=self._terminal_curve(obs,end) if end<L else None)
                self.plan_gate=t
            except (RuntimeError,cp.error.SolverError):
                self.solve_failures += 1
                self.plan=np.empty(0); self.plan_gate=t
        idx=t-self.plan_gate
        if not 0 <= idx < len(self.plan):
            self.fallback_steps += 1
            q=super()._rbc_realtime_dispatch_kw(obs)
        else:
            q=float(self.plan[idx])
        # Exact present-state guard from the native battery, including
        # observed activation. Does not use any future realization.
        dis,ch=self.env.battery.directional_limits_kw()
        if self.env.battery.energy_limited_power:
            ed,ec=self.env.battery.energy_limits_kw(self.dt_hours)
            dis,ch=min(dis,ed),min(ch,ec)
        lo,hi=-self.battery_cfg.p_pcs_kw+cd,self.battery_cfg.p_pcs_kw-cu
        safe_lo,safe_hi=max(lo,-ch-a),min(hi,dis-a)
        if safe_lo <= safe_hi:
            applied=float(np.clip(q,safe_lo,safe_hi))
        else:
            self.guard_infeasible += 1
            applied=float(np.clip(np.clip(q,-ch-a,dis-a),lo,hi))
        self.guard_interventions += abs(applied-q)>1e-5
        return applied

H=32


SCENARIOS=3


NEIGHBORS=24


DEFAULT_RISK=25.


def hourly(a):
    a=np.asarray(a,float)
    if a.ndim!=1 or len(a)%4 or not np.isfinite(a).all():
        raise ValueError("Expected finite complete 15-minute day")
    return a.reshape(-1,4).mean(axis=1)


def historical_library(env,days):
    """Only called on embargoed historical training days, not evaluation days."""
    rows=[]
    for day in days:
        s=env.day_start_index(day); sl=slice(s,s+env.episode_len)
        pfc=hourly(env._wx[env._wx_da][0][sl])
        dfc=hourly(env._dam_fc[sl])
        act_up,act_dn=env.activation_series(s,2026)
        up,dn=hourly(act_up),hourly(act_dn)
        if np.any((up<0)|(up>1)|(dn<0)|(dn>1)):
            raise ValueError("Pilot expects synthetic fractional activation")
        rows.append(dict(day=int(day),pfc=pfc,dfc=dfc,
            pv_error=hourly(env._pv_act[sl])-pfc,
            dam_error=hourly(env._dam[sl])-dfc,
            imb_error=hourly(env._imb[sl])-dfc,
            id_error=hourly(env._idp[sl])-dfc,
            up=up,dn=dn))
    if not rows:
        raise ValueError("Empty historical library")
    return rows


def scenario_paths(pv,dam,library,P,plant_pv_max):
    """Forecast-conditioned historical day paths. Equal weights, three strata.

    Nearest-neighbor selection uses only D-1 forecast curves; spread terciles
    of the neighbors choose representative historical days, preserving the
    joint time series within each selected day.
    """
    pv,dam=np.asarray(pv,float),np.asarray(dam,float)
    if len(library)<SCENARIOS:
        raise ValueError("Need at least three historical days")
    ranked=sorted(library,key=lambda r: (float(np.mean(((r["pfc"]-pv)/P)**2)
                                 +np.mean(((r["dfc"]-dam)/100.)**2)),r["day"]))
    close=ranked[:NEIGHBORS]
    close=sorted(close,key=lambda r: (float(np.mean(r["imb_error"]-r["dam_error"])),r["day"]))
    paths=[]
    for group in np.array_split(np.arange(len(close)),SCENARIOS):
        r=close[int(group[len(group)//2])]
        paths.append(dict(day=r["day"],pv=np.clip(pv+r["pv_error"],0.,plant_pv_max),
            dam=dam+r["dam_error"],imb=dam+r["imb_error"],id=dam+r["id_error"],
            up=r["up"],dn=r["dn"],weight=len(group)/len(close)))
    return paths


def mean_path(paths):
    """Same scenario ensemble, replaced by its weighted conditional mean."""
    out={k:sum(r["weight"]*r[k] for r in paths) for k in ("pv","dam","imb","id","up","dn")}
    return dict(out,day=-1,weight=1.)


def native_current_options(battery, dt, activation, interval):
    """Exact native state transitions for feasible current commands.
    Singleton tracking interval is exact; use five points plus zero on plateaus.
    No future realized data or mutation of the actual battery.
    """
    lo,hi=map(float,interval)
    commands=np.unique(np.r_[np.linspace(lo,hi,5),np.clip(0.,lo,hi)])
    result=[]
    for q in commands:
        b=copy.copy(battery)
        step=b.step(float(q+activation),dt)
        if not np.isclose(step["p_real_kw"],q+activation,atol=2e-5,rtol=0.):
            raise RuntimeError("Current tracking interval not physically executable")
        result.append((float(q),float(step["e1_kwh"])))
    return np.asarray(result,float)


def physical_path(bat,grid,dt,pv,e0,cu,cd,activation,*,reserve_buffer=None,enforce_import_feasibility=False,
                  native_options=None):
    """Nominal-efficiency mixed-integer path, exact direction and PCC clipping."""
    pv=np.asarray(pv,float); n=len(pv)
    P,E=bat.p_pcs_kw,bat.e_max_kwh
    emin,emax=bat.soc_min*E,bat.soc_max*E
    eta=float(np.clip(bat.eta_nom,.85,.995)); aux=bat.aux_kw
    sd=1-bat.self_discharge_per_day*dt/24
    q=cp.Variable(n); actual=q+activation
    dis,ch=cp.Variable(n,nonneg=True),cp.Variable(n,nonneg=True)
    z=cp.Variable(n,boolean=True); energy=cp.Variable(n+1)
    margin=max(bat.taper_margin_soc*E,1e-6)
    cons=[actual>=-P,actual<=P,
          dis-ch==actual+aux,dis<=(P+aux)*z,ch<=(P+aux)*(1-z),
          energy[0]==float(np.clip(e0,emin,emax)),energy>=emin,energy<=emax]
    if native_options is None:
        cons += [q>=-P+cd,q<=P-cu,
                 energy[1:]==sd*(energy[:-1]-dt/eta*dis+dt*eta*ch),
                 actual<=P/margin*(energy[:-1]-emin),
                 -actual<=P/margin*(emax-energy[:-1])]
    else:
        # Current command obeys the native lexicographic feasible set even
        # when reserve headroom conflicts with actual delivery. The subsequent
        # nominal trajectory retains committed reserve headroom.
        opts=np.asarray(native_options,float)
        if opts.ndim!=2 or opts.shape[1]!=2 or not len(opts) or not np.isfinite(opts).all():
            raise ValueError("Invalid native current transitions")
        if len(opts)==1:
            cons += [q[0]==opts[0,0],energy[1]==opts[0,1]]
        else:
            select=cp.Variable(len(opts),boolean=True)
            cons += [cp.sum(select)==1,q[0]==opts[:,0]@select,energy[1]==opts[:,1]@select]
        if n>1:
            # Native floor clipping can leave the battery idle at minimum
            # inventory despite auxiliaries/self-discharge. Clip only at the
            # floor, only without AC discharge, never create dispatchable energy.
            floor=cp.Variable(n-1,boolean=True)
            lost=cp.Variable(n-1,nonneg=True)
            max_loss=(1-sd)*emin+sd*dt*aux/eta
            cons += [q[1:]>=-P+cd,q[1:]<=P-cu,
                     actual[1:]<=P/margin*(energy[1:-1]-emin),
                     -actual[1:]<=P/margin*(emax-energy[1:-1]),
                     energy[2:]==sd*(energy[1:-1]-dt/eta*dis[1:]+dt*eta*ch[1:])+lost,
                     lost<=max_loss*floor,
                     energy[2:]<=emin+(emax-emin)*(1-floor),
                     actual[1:]<=P*(1-floor)]
    if reserve_buffer is not None:
        buffer,sustain=reserve_buffer
        cons += [energy[:-1]>=emin+buffer+sustain/eta*cu,
                 energy[:-1]<=emax-buffer-sustain*eta*cd]
    ex,im,gcons=meter_constraints(pv,actual,grid.export_cap_kw if grid.allow_export else 0.,
                                  grid.import_cap_kw if grid.allow_import else 0.,P)
    cons+=gcons
    if enforce_import_feasibility:
        # A clipped/unserved import is not available for battery charging.
        import_cap=grid.import_cap_kw if grid.allow_import else 0.
        cons += [actual>=-import_cap-pv]
    meter=(1-grid.loss_frac)*ex-(1+grid.loss_frac)*im
    deg=bat.deg_eur_per_kwh_throughput*dt*cp.norm1(actual)
    return q,energy,meter,deg,cons


def solve_checked(obj,cons):
    prob=cp.Problem(cp.Maximize(obj),cons)
    prob.solve(solver="HIGHS")
    if prob.status!=cp.OPTIMAL:
        raise RuntimeError(f"Pilot solve: {prob.status}")
    if any(np.max(np.asarray(c.violation()))>2e-4 for c in cons):
        raise RuntimeError("Pilot feasibility check failed")
    return float(prob.value)


def solve_d1(bat,grid,pv,dam,cap_up_price,cap_dn_price,e0,target,paths,config,risk):
    """Common hourly DAM schedule/reserve; scenario-specific SIDC and dispatch.

    Nominal path physically backs DAM without activation. All recourse paths
    retain reserve power and sustain-energy margins. Recourse uses perfect
    scenario foresight, so predicted objective is not deployable profit.
    """
    n=len(pv); P,E=bat.p_pcs_kw,bat.e_max_kwh
    emin,emax=bat.soc_min*E,bat.soc_max*E
    eta=float(np.clip(bat.eta_nom,.85,.995))
    buffer=config.reserve_soc_buffer_fraction*E
    sustain=config.reserve_sustain_hours
    S=cp.Variable(n,nonneg=True)
    cu,cd=cp.Variable(nonneg=True),cp.Variable(nonneg=True)
    q0,e_nom,m0,_,cons=physical_path(bat,grid,1.,pv,e0,cu,cd,np.zeros(n),
                                     reserve_buffer=(buffer,sustain))
    cons += [cu<=config.reserve_max_fraction*P,cd<=config.reserve_max_fraction*P,
             cu+cd<=P,S==m0,S<=grid.export_cap_kw,e_nom[-1]==target]
    # Scenario-specific actual DAM clearing prices; first-stage schedule shared.
    expected_dam=sum(r["weight"]*r["dam"] for r in paths)
    obj=(expected_dam@S+float(np.sum(cap_up_price))*cu+
         float(np.sum(cap_dn_price))*cd)/1000.
    # Tiny tie-break against cycling in the nominal schedule, not settled cost.
    obj-=1e-5*cp.norm1(q0)
    for r in paths:
        activation=cp.multiply(r["up"],cu)-cp.multiply(r["dn"],cd)
        q,e,m,deg,c=physical_path(bat,grid,1.,r["pv"],e0,cu,cd,activation,
                                  reserve_buffer=(buffer,sustain))
        y=cp.Variable(n)
        pos=S+y
        cons += c+[y[0]==0,y>=-max(grid.import_cap_kw,grid.export_cap_kw),
                   y<=max(grid.import_cap_kw,grid.export_cap_kw),
                   pos>=-grid.import_cap_kw,pos<=grid.export_cap_kw]
        # Activation energy assumed priced at scenario imbalance price;
        # activation and imbalance adjustment then cancel in total revenue.
        rec=(r["imb"]@(m-S)+(r["id"]-r["imb"])@y
             -risk*cp.norm1(m-activation-pos))/1000.
        rec-=deg+TERMINAL_PENALTY*cp.abs(e[-1]-target)
        obj+=r["weight"]*rec
    predicted=solve_checked(obj,cons)
    schedule=np.maximum(np.asarray(S.value,float),0.)
    up=float(max(cu.value,0.)); down=float(max(cd.value,0.))
    nominal=np.asarray(q0.value,float); energy=np.asarray(e_nom.value,float)
    # Diagnostic headroom relative to the physically backed nominal plan.
    # This is NOT a separately partitioned battery or an imposed RT tube.
    up_margin=np.maximum(P-up-nominal,0.)
    down_margin=np.maximum(P-down+nominal,0.)
    e_up=np.maximum(energy[:-1]-emin-buffer-sustain/eta*up,0.)
    e_dn=np.maximum(emax-buffer-sustain*eta*down-energy[:-1],0.)
    return dict(schedule=np.repeat(schedule,4).astype(np.float32),cap_up=up,cap_down=down,
                battery_kw=np.repeat(nominal,4),predicted_objective=predicted,
                mean_up_margin_kw=float(up_margin.mean()),mean_down_margin_kw=float(down_margin.mean()),
                mean_up_energy_kwh=float(e_up.mean()),mean_down_energy_kwh=float(e_dn.mean()))


def counterfactual_budgets(reference_kw,dt,tolerance_kwh,trade=None):
    """Absolute-energy budgets from a no-new-trade reference trajectory."""
    ref=np.asarray(reference_kw,float)
    if (ref.ndim!=1 or not len(ref) or not np.isfinite(ref).all()
        or not np.isfinite([dt,tolerance_kwh]).all() or dt<=0 or tolerance_kwh<0):
        raise ValueError("Invalid reference imbalance")
    energy=dt*np.abs(ref)
    budgets=[(0,len(ref),float(energy.sum())+tolerance_kwh)]
    if trade is not None:
        lo,hi=trade[:2]
        if not 0<=lo<hi<=len(ref):
            raise ValueError("Invalid target block")
        if lo:
            budgets.append((0,lo,float(energy[:lo].sum())+tolerance_kwh))
        budgets.append((lo,hi,float(energy[lo:hi].sum())+tolerance_kwh))
    return budgets


def solve_in_day(bat,grid,dt,pv,price,id_price,e0,target,cu,cd,activation_now,
                 remaining,value,position,risk,trade=None,*,backed_trade=False,
                 terminal_penalty=TERMINAL_PENALTY,midnight_value=None,diagnostics=None,
                 current_tracking_interval=None,imbalance_reward=True,downside_weights=None,
                 minimize_imbalance=False,imbalance_budgets=(),enforce_import_feasibility=False,
                 native_options=None,cycling_penalty_eur_mwh=0.,terminal_curve=None,
                 synthetic_settlement=False):
    """One joint SIDC/dispatch lookahead, or RT-only with fixed position.

    trade=(start,stop,lower,upper), in local horizon coordinates. SIDC writes
    one constant additive adjustment for the eligible future delivery block.
    No second optimization with an incompatible battery plan at that gate.
    """
    n=len(pv); P,E=bat.p_pcs_kw,bat.e_max_kwh
    activation=np.zeros(n); activation[0]=activation_now
    q,e,m,deg,cons=physical_path(bat,grid,dt,pv,e0,cu,cd,activation,
                                enforce_import_feasibility=enforce_import_feasibility,native_options=native_options)
    position=np.asarray(position,float)
    if position.shape!=(n,):
        raise ValueError("Position horizon mismatch")
    if current_tracking_interval is not None:
        qlo,qhi=current_tracking_interval
        if not np.isfinite([qlo,qhi]).all() or qlo>qhi:
            raise ValueError("Invalid current RT tracking interval")
        # Minimum current-slot imbalance is fixed before deciding future trades.
        cons += [q[0]>=qlo,q[0]<=qhi]
    if not imbalance_reward and (not np.isfinite(risk) or risk<=0):
        raise ValueError("No-reward MPC requires positive base penalty")
    if downside_weights is not None:
        w=np.asarray(downside_weights,float)
        if imbalance_reward or w.shape!=(n,2) or not np.isfinite(w).all() or np.any(w<=0):
            raise ValueError("Invalid directional penalties")
    if synthetic_settlement and (imbalance_reward or downside_weights is None):
        raise ValueError('Synthetic settlement requires positive directional premiums')
    y=None; newpos=position; cash=0.
    if trade is not None:
        lo,hi,lower,upper=trade
        if not 0<=lo<hi<=n or lower>upper:
            raise ValueError("Invalid SIDC delivery block")
        mask=np.zeros(n); mask[lo:hi]=1.
        y=cp.Variable()
        cons += [y>=lower,y<=upper]
        newpos=position+mask*y
        trade_price=(np.zeros(n) if synthetic_settlement else
                     id_price-price if imbalance_reward else id_price)
        cash=dt/1000.*float(np.sum(trade_price*mask))*y
        if backed_trade:
            # Back the newly traded NET position, not the adjustment itself.
            # A buyback is valid even if the battery cannot absorb that volume.
            # Future activation in this model is nominally zero.
            cons += [m[lo:hi]-activation[lo:hi] == newpos[lo:hi]]
    # Terms independent of q and y omitted. Actual settlement unchanged.
    residual=m-activation-newpos
    for start,stop,bound in imbalance_budgets:
        if not (0<=start<stop<=n) or not np.isfinite(bound) or bound<0:
            raise ValueError("Invalid imbalance budget")
        cons += [dt*cp.norm1(residual[start:stop])<=bound]
    penalty=(risk*cp.norm1(residual) if downside_weights is None else
             cp.sum(cp.multiply(w[:,0],cp.pos(residual))+cp.multiply(w[:,1],cp.pos(-residual))))
    if not np.isfinite(cycling_penalty_eur_mwh) or cycling_penalty_eur_mwh<0:
        raise ValueError("Invalid additional cycling penalty")
    # Controller regularization only. Native settlement and the battery's
    # actual degradation coefficient must not be modified by this term.
    planned_throughput=dt*cp.norm1(q+activation)
    reference_cash = id_price@m if synthetic_settlement else (price@m if imbalance_reward else 0.)
    obj=dt/1000.*(reference_cash-penalty)+cash-deg
    if cycling_penalty_eur_mwh:
        obj-=cycling_penalty_eur_mwh/1000.*planned_throughput
    emin,emax=bat.soc_min*E,bat.soc_max*E
    eta=float(np.clip(bat.eta_nom,.85,.995)); aux=bat.aux_kw
    sd=1-bat.self_discharge_per_day*dt/24
    if midnight_value is None:
        lower=upper=target
        for _ in range(remaining):
            lower=max(emin,lower/sd-dt*eta*max(P-cd-aux,0.))
            upper=min(emax,upper/sd+dt/eta*(max(P-cu,0.)+aux))
        slack=cp.Variable(2,nonneg=True)
        cons += [e[-1]+slack[0]>=lower,e[-1]-slack[1]<=upper]
        obj-=terminal_penalty*cp.sum(slack)
    if terminal_curve is not None:
        continuation, cc = terminal_pwl(e[-1], *terminal_curve, concave_fast=True)
        obj += continuation; cons += cc
    elif remaining:
        obj+=value*e[-1]
    elif midnight_value is not None:
        obj+=midnight_value*e[-1]
    if minimize_imbalance:
        if trade is not None:
            raise ValueError("Reference minimization must have no SIDC trade")
        obj=-dt*cp.norm1(residual)
    objective=solve_checked(obj,cons)
    if diagnostics is not None:
        diagnostics["objective"]=objective
        diagnostics["planned_ac_throughput_kwh"]=float(planned_throughput.value)
        diagnostics["planned_cycling_penalty_eur"]=float(cycling_penalty_eur_mwh/1000.*planned_throughput.value)
        diagnostics["terminal_energy_kwh"]=float(e.value[-1])
        diagnostics["planned_imbalance_kw"]=np.asarray(m.value)-activation-(np.asarray(newpos.value) if trade is not None else position)
    if diagnostics is not None and trade is not None:
        residual=np.asarray(m.value)[lo:hi]-activation[lo:hi]-np.asarray(newpos.value)[lo:hi]
        diagnostics["planned_sidc_abs_imbalance_kwh"]=float(dt*np.abs(residual).sum())
    return np.asarray(q.value,float),float(y.value) if y is not None else 0.


class PilotAgent(NativeEconomicAgent):
    def __init__(self,env,fs,cache,library,planner,sidc,informed,value,soc,risk,*,
                 backed_trade=False,horizon_steps=H,terminal_penalty=TERMINAL_PENALTY,
                 midnight_value=None,rt_tracking="off",imbalance_reward=True,downside_cache=None,
                 counterfactual=False,imbalance_tolerance_kwh=.01,feasibility_recovery=False,
                 cycling_penalty_eur_mwh=0.,synthetic_policy=None,synthetic_probabilities=None,
                 audit_sidc=False):
        self.synthetic_policy=synthetic_policy
        self.synthetic_probabilities=synthetic_probabilities
        self.audit_sidc=bool(audit_sidc)
        if synthetic_policy is not None and (imbalance_reward or downside_cache is not None
                or counterfactual or synthetic_probabilities is None):
            raise ValueError('Synthetic settlement requires its own causal risk inputs')
        if rt_tracking not in ("off","gate","all"):
            raise ValueError("Invalid RT tracking mode")
        self.cycling_penalty_eur_mwh=float(cycling_penalty_eur_mwh)
        if not np.isfinite(self.cycling_penalty_eur_mwh) or self.cycling_penalty_eur_mwh<0:
            raise ValueError("Invalid additional cycling penalty")
        if self.cycling_penalty_eur_mwh and planner!="original":
            raise ValueError("Additional cycling penalty currently supported with original D1 planner only")
        self.feasibility_recovery=bool(feasibility_recovery)
        if self.feasibility_recovery and rt_tracking!="all":
            raise ValueError("Native transition recovery requires RT-all guard")
        self.rt_tracking=rt_tracking
        self.imbalance_reward=bool(imbalance_reward)
        self.downside_cache=downside_cache
        self.counterfactual=bool(counterfactual)
        self.imbalance_tolerance_kwh=float(imbalance_tolerance_kwh)
        if (self.counterfactual and (self.imbalance_reward or downside_cache is None or rt_tracking!="all")
            or not np.isfinite(self.imbalance_tolerance_kwh) or self.imbalance_tolerance_kwh<0):
            raise ValueError("Invalid counterfactual MPC configuration")
        if (not self.imbalance_reward and risk<=0) or (self.imbalance_reward and downside_cache is not None):
            raise ValueError("Invalid no-reward MPC parameters")
        if (not isinstance(horizon_steps,int) or not 1<=horizon_steps<=H or
            not np.isfinite(risk) or risk<0 or not np.isfinite(terminal_penalty) or terminal_penalty<0 or
            (midnight_value is not None and not np.isfinite(midnight_value))):
            raise ValueError("Invalid MPC parameters")
        self.library,self.planner,self.sidc,self.risk=library,planner,sidc,risk
        self.backed_trade=bool(backed_trade)
        self.horizon_steps=horizon_steps
        self.terminal_penalty=terminal_penalty
        self.midnight_value=midnight_value
        super().__init__(env,fs,cache,"D",informed,value,soc)
        # Match the in-day regularizer in the original D1 planning objective.
        # The runner separately adds the native degradation coefficient to D1.
        self.config.throughput_penalty_eur_mwh+=self.cycling_penalty_eur_mwh

    def reset(self):
        self.sidc_speculation_records=[]
        super().reset()
        self.plan_stats={}; self.d1_solves=0; self.id_solves=0; self.id_failures=0
        self.id_abs_kwh=0.; self.scenario_days=[]
        self.sidc_rejected=0; self.sidc_no_trade_fallback_failures=0
        self.planned_sidc_abs_imbalance_kwh=0.; self.sidc_plans_checked=0
        self.rt_tracking_steps=0; self.rt_tracking_corrections=0; self.rt_priority_conflicts=0
        self.rt_min_abs_imbalance_kwh=0.; self.rt_pre_projection_abs_imbalance_kwh=0.
        self.rt_post_projection_abs_imbalance_kwh=0.; self.rt_projection_kwh=0.
        self.rt_tracking_records=[]
        self.imbalance_risk_records=[]
        self.counterfactual_records=[]
        self.cf_reference_failures=0; self.cf_redistribution_failures=0
        self.cf_solves=0
        self.feasibility_records=[]; self.dispatch_failures=0; self.sidc_dispatch_recovered=0

    def _build_d1_plan(self,obs):
        if self.planner=="original":
            return super()._build_d1_plan(obs)
        pv=self._episode_forecast_pv_kw(obs)
        self._d1_pv_kw=pv.copy()
        dam=self._episode_dam_prices(obs)
        up,dn=self._episode_afrr_cap_prices(obs)
        bat,grid=self.battery_cfg,self.grid_cfg
        # PV upper bound from historical known plant rating; use conservative
        # max observed forecast/actual in train library only, plus current fc.
        pv_max=max(float(np.max(pv)),max(float(np.max(r["pfc"]+r["pv_error"])) for r in self.library))
        paths=scenario_paths(hourly(pv),hourly(dam),self.library,bat.p_pcs_kw,pv_max)
        self.scenario_days=[r["day"] for r in paths]
        if self.planner=="mean":
            paths=[mean_path(paths)]
        plan=solve_d1(bat,grid,hourly(pv),hourly(dam),hourly(up),hourly(dn),
                     float(obs["physical"][1]),self.soc_target*bat.e_max_kwh,
                     paths,self.config,self.risk)
        self.d1_solves+=1
        self.plan_stats={k:float(v) for k,v in plan.items() if k.startswith("mean_") or k=="predicted_objective"}
        return plan

    def _terminal_curve_for_gate(self, obs, end):
        """Optional terminal continuation graph; default preserves old controller."""
        return None

    def act(self,obs):
        mask=np.asarray(obs["action_mask"]); action=self._blank_action()
        if mask[0]>.5:
            plan=self._build_d1_plan(obs)
            self._day_ahead_schedule=self._clip_day_ahead(plan["schedule"])
            self._d1_cap_up_kw=float(plan["cap_up"])
            self._d1_cap_down_kw=float(plan["cap_down"])
            action["day_ahead"]=self._day_ahead_schedule.copy()
            action["day_ahead_afrr"]=np.array([self._d1_cap_up_kw,self._d1_cap_down_kw],np.float32)
        t,L=int(self.env.t),int(self.env.episode_len)
        x=np.asarray(obs["physical"],float); cu,cd=self._d1_cap_up_kw,self._d1_cap_down_kw
        a=observed_activation_kw(self.env,x,cu,cd)
        target=self._target_slice()
        id_due=bool(self.sidc and mask[1]>.5 and target.start<target.stop)
        reopt=(t%2==0 or id_due)
        tracking_due=(self.rt_tracking=="all" or (self.rt_tracking=="gate" and reopt))
        current_interval=None
        if tracking_due:
            # Native instantaneous feasible set (not nominal horizon efficiency).
            dis,ch=self.env.battery.directional_limits_kw()
            if self.env.battery.energy_limited_power:
                ed,ec=self.env.battery.energy_limits_kw(self.dt_hours)
                dis,ch=min(dis,ed),min(ch,ec)
            rating=self.battery_cfg.p_pcs_kw
            alo=float(self.action_space["real_time"].low[0]); ahi=float(self.action_space["real_time"].high[0])
            slo,shi,conflict=reserve_feasible_interval(dis,ch,a,rating,cu,cd,alo,ahi)
            # Avoid requesting battery charging from energy beyond the PCC import cap.
            pv_now=max(float(x[2]),0.)
            import_cap=self.grid_cfg.import_cap_kw if self.grid_cfg.allow_import else 0.
            import_lo=-import_cap-pv_now-a
            if import_lo>shi:
                slo=shi; conflict=True
            else:
                slo=max(slo,import_lo)
            scheduled=float(self._day_ahead_schedule[t]+self.env.id_adjustment_profile_kw[t])
            qlo,qhi,min_imb=minimum_imbalance_interval(pv_now,a,scheduled,slo,shi,self.grid_cfg)
            current_interval=(qlo,qhi)
            self.rt_priority_conflicts+=int(conflict)
        if reopt:
            end=min(L,max(t+self.horizon_steps,target.stop if id_due else t))
            n=end-t; context=self._day_ahead_context_chunks(obs)
            pv=np.maximum(context[t:end,0].copy(),0.); pv[0]=max(x[2],0.)
            # Stage-2 cutoff T-70 retained for imbalance signal. D-1 never sees
            # this cache; at t=0 RT knows cleared DAM by the simulator sequence.
            dam,spread=self.forecast_cache[(int(self.env._i0),t)]
            price=signal(dam[:n],spread[:n],"D",self.informed,self.dt_hours)
            pos=np.asarray(self._day_ahead_schedule[t:end],float)+np.asarray(self.env.id_adjustment_profile_kw[t:end],float)
            trade=None
            if id_due:
                lo,hi=self._position_bounds_kw(target)
                lo=max(lo,float(self.action_space["intraday"].low[0]))
                hi=min(hi,float(self.action_space["intraday"].high[0]))
                # Native target has not been traded before; new y replaces it.
                pos[target.start-t:target.stop-t]=self._day_ahead_schedule[target]
                trade=(target.start-t,target.stop-t,lo,hi)
                self.id_solves+=1
            downside_weights=None
            risk_rows=[]
            tail_risk=None
            if not self.imbalance_reward:
                stats=None
                if self.downside_cache is not None:
                    stats,downside_weights=self.downside_cache[(int(self.env._i0),t)]
                    stats=stats[:n]; downside_weights=downside_weights[:n]
                if self.synthetic_policy is not None:
                    probs=self.synthetic_probabilities[(int(self.env._i0),t)][:n]
                    stats,downside_weights,tail_risk=self.synthetic_policy.evaluate(dam[:n],context[t:end,2],probs)
                for k in range(n):
                    row=dict(gate_t=t,delivery_t=t+k,
                        weight_long_eur_mwh=float(downside_weights[k,0]) if downside_weights is not None else self.risk,
                        weight_short_eur_mwh=float(downside_weights[k,1]) if downside_weights is not None else self.risk,
                        accepted=False)
                    if stats is not None:
                        row.update(zip(("loss_prob_long","loss_prob_short","expected_loss_long_eur_mwh",
                                        "expected_loss_short_eur_mwh"),map(float,stats[k])))
                    if tail_risk is not None:
                        reference=float(context[t+k,2])
                        row.update(id_reference_eur_mwh=reference,
                            synthetic_surplus_eur_mwh=reference-float(downside_weights[k,0]),
                            synthetic_shortfall_eur_mwh=reference+float(downside_weights[k,1]),
                            cvar_long_eur_mwh=float(tail_risk[k,0]),
                            cvar_short_eur_mwh=float(tail_risk[k,1]))
                    risk_rows.append(row)
                self.imbalance_risk_records.extend(risk_rows)
            diagnostics={}
            terminal_curve = self._terminal_curve_for_gate(obs, end)
            native_options=(native_current_options(self.env.battery,self.dt_hours,a,current_interval)
                            if self.feasibility_recovery else None)
            reference_plan=None
            budgets=[]
            cf_row=None
            try:
                if self.counterfactual:
                    ref={}
                    cf_row=dict(gate_t=t,trade_due=id_due,status="reference_pending",horizon_steps=n)
                    self.counterfactual_records.append(cf_row)
                    reference_plan,_=solve_in_day(self.battery_cfg,self.grid_cfg,self.dt_hours,
                        pv,price,context[t:end,2],x[1],self.soc_target*self.battery_cfg.e_max_kwh,
                        cu,cd,a,L-end,self.value,pos,self.risk,None,
                        terminal_penalty=self.terminal_penalty,midnight_value=self.midnight_value,
                        current_tracking_interval=current_interval,imbalance_reward=False,
                        diagnostics=ref,minimize_imbalance=True,enforce_import_feasibility=True,native_options=native_options)
                    ref_abs=self.dt_hours*np.abs(ref["planned_imbalance_kw"])
                    eps=self.imbalance_tolerance_kwh
                    for row,imb in zip(risk_rows,ref["planned_imbalance_kw"]):
                        row["reference_imbalance_kw"]=float(imb)
                    total=float(ref_abs.sum())
                    budgets=counterfactual_budgets(ref["planned_imbalance_kw"],self.dt_hours,eps,trade)
                    cf_row.update(status="redistribution_pending",baseline_abs_imbalance_kwh=total,
                                  reference_terminal_energy_kwh=ref["terminal_energy_kwh"])
                    if id_due:
                        lo,hi=trade[:2]
                        # Existing pre-gate locked deliveries and the new block
                        # each must have no more aggregate nominal deviation.
                        cf_row.update(baseline_locked_kwh=float(ref_abs[:lo].sum()),
                                      baseline_target_kwh=float(ref_abs[lo:hi].sum()))
                self.plan,y=solve_in_day(self.battery_cfg,self.grid_cfg,self.dt_hours,
                    pv,price,context[t:end,2],x[1],self.soc_target*self.battery_cfg.e_max_kwh,
                    cu,cd,a,L-end,self.value,pos,self.risk,trade,
                    backed_trade=self.backed_trade and not self.counterfactual,terminal_penalty=self.terminal_penalty,
                    midnight_value=self.midnight_value,diagnostics=diagnostics,
                    current_tracking_interval=current_interval,imbalance_reward=self.imbalance_reward,
                            downside_weights=downside_weights,imbalance_budgets=budgets,
                            enforce_import_feasibility=self.counterfactual or self.feasibility_recovery,native_options=native_options,
                            cycling_penalty_eur_mwh=self.cycling_penalty_eur_mwh,terminal_curve=terminal_curve,
                            synthetic_settlement=self.synthetic_policy is not None)
                self.plan_gate=t
                if cf_row is not None:
                    abs_imb=self.dt_hours*np.abs(diagnostics["planned_imbalance_kw"])
                    cf_row.update(status="optimized",optimized_abs_imbalance_kwh=float(abs_imb.sum()),
                                  optimized_terminal_energy_kwh=diagnostics["terminal_energy_kwh"],
                                  sidc_adjustment_kw=float(y))
                    if id_due:
                        lo,hi=trade[:2]
                        cf_row.update(optimized_locked_kwh=float(abs_imb[:lo].sum()),
                                      optimized_target_kwh=float(abs_imb[lo:hi].sum()))
                    self.cf_solves+=1
                for row,imb in zip(risk_rows,diagnostics["planned_imbalance_kw"]):
                    row.update(accepted=True,planned_imbalance_kw=float(imb))
                if id_due:
                    self.planned_sidc_abs_imbalance_kwh+=diagnostics["planned_sidc_abs_imbalance_kwh"]
                    self.sidc_plans_checked+=1
                    if self.audit_sidc:
                        lo,hi=trade[:2]
                        res=diagnostics['planned_imbalance_kw']
                        ar=dict(gate_t=t,delivery_start=t+lo,delivery_stop=t+hi,adjustment_kw=float(y),
                            planned_target_imbalance_kwh=float(self.dt_hours*np.abs(res[lo:hi]).sum()),
                            **fixed_delivery_trade_audit(res[lo:hi],y,self.dt_hours,context[t+lo:t+hi,2],price[lo:hi]))
                        self.sidc_speculation_records.append(ar)
                        reference={}
                        try:
                            solve_in_day(self.battery_cfg,self.grid_cfg,self.dt_hours,
                                pv,price,context[t:end,2],x[1],self.soc_target*self.battery_cfg.e_max_kwh,
                                cu,cd,a,L-end,self.value,pos,self.risk,None,
                                terminal_penalty=self.terminal_penalty,midnight_value=self.midnight_value,
                                current_tracking_interval=current_interval,imbalance_reward=self.imbalance_reward,
                                downside_weights=downside_weights,diagnostics=reference,
                                enforce_import_feasibility=self.feasibility_recovery,native_options=native_options,
                                cycling_penalty_eur_mwh=self.cycling_penalty_eur_mwh,terminal_curve=terminal_curve,
                                synthetic_settlement=self.synthetic_policy is not None)
                            ref=reference['planned_imbalance_kw']
                            ar.update(reference_status='ok',
                                reference_target_imbalance_kwh=float(self.dt_hours*np.abs(ref[lo:hi]).sum()),
                                target_delta_kwh=float(self.dt_hours*(np.abs(res[lo:hi]).sum()-np.abs(ref[lo:hi]).sum())),
                                objective_gain_eur=float(diagnostics['objective']-reference['objective']),
                                terminal_energy_delta_kwh=float(diagnostics['terminal_energy_kwh']-reference['terminal_energy_kwh']))
                        except (RuntimeError,cp.error.SolverError) as audit_exc:
                            ar.update(reference_status='failed',reference_error=str(audit_exc))
                if id_due:
                    action["intraday"]=self._clip_intraday(np.array([y],np.float32))
                    self.id_abs_kwh+=abs(float(action["intraday"][0]))*(target.stop-target.start)*self.dt_hours
            except (RuntimeError,cp.error.SolverError) as exc:
                event=dict(t=t,soc=float(x[0]),id_due=id_due,error=str(exc),no_trade_error="",dispatch_recovered=False)
                self.feasibility_records.append(event)
                self.solve_failures+=1; self.id_failures+=int(id_due)
                self.plan=np.empty(0); self.plan_gate=t
                if cf_row is not None:
                    if reference_plan is not None:
                        self.cf_redistribution_failures+=1
                        cf_row["status"]="redistribution_failed_reference_used"
                        self.plan=reference_plan
                    else:
                        self.cf_reference_failures+=1
                        cf_row["status"]="reference_failed"
                if id_due and self.backed_trade:
                    # No unbacked transaction is emitted; re-optimize dispatch
                    # against the existing commercial position instead.
                    self.sidc_rejected+=1
                    action["intraday"]=self._clip_intraday(np.array([0.],np.float32))
                    try:
                        if reference_plan is None:
                            self.plan,_=solve_in_day(self.battery_cfg,self.grid_cfg,self.dt_hours,
                            pv,price,context[t:end,2],x[1],self.soc_target*self.battery_cfg.e_max_kwh,
                            cu,cd,a,L-end,self.value,pos,self.risk,None,
                            terminal_penalty=self.terminal_penalty,midnight_value=self.midnight_value,
                            current_tracking_interval=current_interval,imbalance_reward=self.imbalance_reward,
                            downside_weights=downside_weights,
                            enforce_import_feasibility=self.feasibility_recovery,
                            native_options=native_options,cycling_penalty_eur_mwh=self.cycling_penalty_eur_mwh,terminal_curve=terminal_curve,
                            synthetic_settlement=self.synthetic_policy is not None)
                    except (RuntimeError,cp.error.SolverError) as retry_exc:
                        event["no_trade_error"]=str(retry_exc)
                        self.sidc_no_trade_fallback_failures+=1
                if len(self.plan):
                    event["dispatch_recovered"]=True
                    self.sidc_dispatch_recovered+=int(id_due)
                else:
                    self.dispatch_failures+=1
        idx=t-self.plan_gate
        if not 0<=idx<len(self.plan):
            # Zero base is explicit fallback, not an unreported alternate optimizer.
            q=0.; self.fallback_steps+=1
        else:
            q=float(self.plan[idx])
        # Exact present-state guard as in native MPC.
        dis,ch=self.env.battery.directional_limits_kw()
        if self.env.battery.energy_limited_power:
            ed,ec=self.env.battery.energy_limits_kw(self.dt_hours)
            dis,ch=min(dis,ed),min(ch,ec)
        lo,hi=-self.battery_cfg.p_pcs_kw+cd,self.battery_cfg.p_pcs_kw-cu
        safe_lo,safe_hi=max(lo,-ch-a),min(hi,dis-a)
        if safe_lo<=safe_hi:
            applied=float(np.clip(q,safe_lo,safe_hi))
        else:
            self.guard_infeasible+=1
            applied=float(np.clip(np.clip(q,-ch-a,dis-a),lo,hi))
        self.guard_interventions+=int(abs(applied-q)>1e-5)
        if tracking_due:
            # Apply again using the observed slot, including between MPC solves
            # and after a failed horizon optimization. Keep economic tie-break
            # inside the set of minimum-imbalance commands.
            pre=applied
            applied=float(np.clip(applied,*current_interval))
            pre_imb=abs(meter_kw(pv_now,pre,a,self.grid_cfg)-scheduled-a)
            post_imb=abs(meter_kw(pv_now,applied,a,self.grid_cfg)-scheduled-a)
            dt=self.dt_hours
            self.rt_tracking_steps+=1
            self.rt_tracking_corrections+=int(abs(applied-pre)>1e-5)
            self.rt_min_abs_imbalance_kwh+=dt*min_imb
            self.rt_pre_projection_abs_imbalance_kwh+=dt*pre_imb
            self.rt_post_projection_abs_imbalance_kwh+=dt*post_imb
            self.rt_projection_kwh+=dt*abs(applied-pre)
            self.rt_tracking_records.append(dict(t=t,reopt=reopt,scheduled_kw=scheduled,
                pv_kw=pv_now,activation_kw=a,feasible_lo_kw=slo,feasible_hi_kw=shi,
                optimal_lo_kw=qlo,optimal_hi_kw=qhi,priority_conflict=bool(conflict),
                pre_projection_kw=pre,applied_kw=applied,min_abs_imbalance_kwh=dt*min_imb,
                pre_abs_imbalance_kwh=dt*pre_imb,post_abs_imbalance_kwh=dt*post_imb))
        action["real_time"]=self._clip_low_level(applied)
        return action
