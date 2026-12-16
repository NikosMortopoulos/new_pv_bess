"""Experiment 8: risk-aware joint MPC, future trades, learned continuation and D1 flexibility.

Staged offline training and paired native evaluation. Original files untouched.
"""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import cvxpy as cp
import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from pv_bess_gym import build_registered_algorithm
from pv_bess_gym.benchmark.tasks import make_task_env,load_protocol,split_days
from pv_bess_gym.benchmark.episodes import run_episode
from features_stage2 import VintageFeatureSpace
from run_stage3_skill import eligible_days
from run_mpc_horizons import fit_lookahead_regime,signal,FORECAST_STEPS
from run_approach_a import paired_block_ci
from run_native_mpc import meter_constraints,terminal_pwl,observed_activation_kw,TERMINAL_PENALTY
from run_exp6_native import PilotAgent,physical_path,solve_in_day,historical_library
from run_stage1_value import context_at_gate
from value_estimators import fit_one,value_curve
from run_exp7_hedging import lower_cvar
from mpc_decision_trace import capture_solution, capture_solver

ROOT=Path(__file__).resolve().parents[1]
H=32
S=3
BETA=.25
ALPHA=1/3
EPS_KWH=25.
MISSES=1
FRACTIONS=(.3,.4,.5)
RISK=25.
BASELINES=("da-only","da-opt-rbc","da-opt-rt-mpc","da-opt-id-mpc","da-opt-mpc")
STAGES=("8A_ev","8A_cvar","8B_future","8C_hgb","8D_flex")


def select_days(days,n):
    if n==0: return list(days)
    if n<1 or not days: raise ValueError("Invalid day selection")
    return [days[i] for i in np.linspace(0,len(days)-1,min(n,len(days)),dtype=int)]


def price_pv_library(env,days):
    rows=[]
    for d in days:
        s=env.day_start_index(d); sl=slice(s,s+env.episode_len)
        r=dict(day=d,da=env._wx[env._wx_da][0][sl],
            short=env._wx["short_lead"][0][sl],fallback=env._wx[env._wx_fallback][0][sl],
            pv=env._pv_act[sl],dam=env._dam[sl],spread=env._imb[sl]-env._dam[sl])
        if all(np.isfinite(v).all() for k,v in r.items() if k!="day"): rows.append(r)
    if len(rows)<S: raise ValueError("Insufficient scenario library")
    return rows


def scenario_window(lib,pv,dam,mean_price,t,precommit,visible_steps,P,source_days=None):
    """Historical paired PV/spread paths; center spreads on the regime forecast.

    Select on forecast/visible DAM only. Three equal-weight representatives
    from spread strata of nearby historical days; not calibrated quantiles.
    """
    n=len(pv); sl=slice(t,t+n)
    def historical_fc(r):
        if precommit: return r["da"][sl]
        return np.where(np.arange(n)<=visible_steps,r["short"][sl],r["fallback"][sl])
    close=sorted(lib,key=lambda r:(float(np.mean(((historical_fc(r)-pv)/P)**2)
                +np.mean(((r["dam"][sl]-dam)/100.)**2)),r["day"]))[:24]
    ranked=sorted(close,key=lambda r:(float(np.mean(r["spread"][sl])),r["day"]))
    groups=np.array_split(np.arange(len(ranked)),S)
    picked=[ranked[int(g[len(g)//2])] for g in groups]
    if source_days is not None: source_days.extend(r["day"] for r in picked)
    spreads=np.stack([r["spread"][sl] for r in picked])
    prices=np.asarray(mean_price)+spreads-spreads.mean(axis=0)
    pvs=np.stack([np.maximum(0.,pv+r["pv"][sl]-historical_fc(r)) for r in picked])
    pvs[:,0]=pv[0]
    return pvs,prices


def eligible_blocks(t,end,L,gate,block,current_due,future):
    """All full eligible blocks inside the window; only current trade executes."""
    first=t if current_due else t+((-t)%block or block)
    gates=range(first,end,block) if future else ([t] if current_due else [])
    return [(g,g+gate,g+gate+block) for g in gates if g+gate+block<=min(end,L)]


def solve_risk_window(bat,grid,dt,pvs,prices,id_price,e0,target,cu,cd,activation_now,
                      remaining,value,position,trades,beta,terminal_curve=None,*,enforce_delivery=True,decision=None):
    """Scenario prices/PV, shared open-loop base dispatch and trade proposals.

    A trade is optional; if selected, absolute net block mismatch must be
    <= EPS_KWH in at least S-MISSES scenarios. No guarantee out of sample
    or for each individual MTU. No future activation forecast in this stage.
    """
    pvs,prices=np.asarray(pvs,float),np.asarray(prices,float)
    if pvs.shape!=prices.shape or pvs.ndim!=2 or len(pvs) not in (1,S):
        raise ValueError("Scenario shapes")
    n_scenarios=len(pvs)
    if n_scenarios!=S and (enforce_delivery or beta>0):
        raise ValueError("Point ablation requires no delivery constraint and beta=0")
    n=pvs.shape[1]; P,E=bat.p_pcs_kw,bat.e_max_kwh
    if n<1 or not np.isfinite(pvs).all() or not np.isfinite(prices).all():
        raise ValueError("Nonfinite scenario")
    a=np.zeros(n); a[0]=activation_now
    # All scenarios share q, energy and activation. Only PV and prices differ.
    q,e,m0,deg,cons=physical_path(bat,grid,dt,pvs[0],e0,cu,cd,a)
    meters=[m0]
    for pv in pvs[1:]:
        ex,im,gcons=meter_constraints(pv,q+a,grid.export_cap_kw if grid.allow_export else 0.,
            grid.import_cap_kw if grid.allow_import else 0.,P)
        cons+=gcons
        meters.append((1-grid.loss_frac)*ex-(1+grid.loss_frac)*im)
    pos=np.asarray(position,float)
    if pos.shape!=(n,): raise ValueError("Position shape")
    newpos=pos; ys=[]; active=[]; id_cash=0.
    for lo,hi,lower,upper in trades:
        if not (0<=lo<hi<=n and lower<=0<=upper):
            raise ValueError("Invalid prospective trade bounds")
        mask=np.zeros(n); mask[lo:hi]=1.
        y=cp.Variable()
        if enforce_delivery:
            z=cp.Variable(boolean=True)
            cons += [y>=lower*z,y<=upper*z]
            active.append(z)
        else:
            cons += [y>=lower,y<=upper]
        newpos=newpos+mask*y
        id_cash+=dt/1000.*float(np.asarray(id_price)@mask)*y
        ys.append(y)
    max_grid=max(grid.export_cap_kw,grid.import_cap_kw)*(1+grid.loss_frac)
    bad_flags=[]
    for (lo,hi,_,_),z in zip(trades,active):
        bad=cp.Variable(S,boolean=True)
        bad_flags.append(bad)
        # Safe bound on absolute mismatch from bounded meter, activation, position.
        big=dt*(hi-lo)*(max_grid+max(grid.export_cap_kw,grid.import_cap_kw)+P)+EPS_KWH
        cons += [cp.sum(bad)<=MISSES]
        for j,m in enumerate(meters):
            err=dt*cp.sum(m[lo:hi]-a[lo:hi]-newpos[lo:hi])
            cons += [err<=EPS_KWH+big*(1-z+bad[j]),-err<=EPS_KWH+big*(1-z+bad[j])]
    # Real settlement of forecast mismatch, not a fictional absolute imbalance fee.
    # DAM/capacity and fixed activation revenue omitted (constant in this model).
    ret=cp.hstack([dt/1000.*(p@(m-a-newpos))+id_cash-deg
                   for p,m in zip(prices,meters)])
    obj=cp.sum(ret)/n_scenarios
    threshold=short=None
    if beta>0:
        threshold=cp.Variable(); short=cp.Variable(S,nonneg=True)
        cons += [short>=threshold-ret]
        obj=(1-beta)*obj+beta*(threshold-cp.sum(short)/(ALPHA*S))
    emin,emax=bat.soc_min*E,bat.soc_max*E
    eta=float(np.clip(bat.eta_nom,.85,.995)); aux=bat.aux_kw
    sd=1-bat.self_discharge_per_day*dt/24
    lo=hi=target
    for _ in range(remaining):
        lo=max(emin,lo/sd-dt*eta*max(P-cd-aux,0.))
        hi=min(emax,hi/sd+dt/eta*(max(P-cu,0.)+aux))
    slack=cp.Variable(2,nonneg=True)
    cons += [e[-1]+slack[0]>=lo,e[-1]-slack[1]<=hi]
    obj-=TERMINAL_PENALTY*cp.sum(slack)
    continuation=0.
    if remaining:
        if terminal_curve is None:
            continuation=value*e[-1]; obj+=continuation
        else:
            continuation,cc=terminal_pwl(e[-1],*terminal_curve); cons+=cc
            obj+=continuation
    prob=cp.Problem(cp.Maximize(obj),cons)
    try:
        prob.solve(solver="HIGHS",time_limit=30.,mip_rel_gap=.002)
    finally:
        if decision is not None: capture_solver(decision,prob)
    if prob.status not in {cp.OPTIMAL,cp.OPTIMAL_INACCURATE,cp.USER_LIMIT} or q.value is None:
        raise RuntimeError(f"Risk MPC: {prob.status}")
    if any(c.violation() is None or np.max(np.asarray(c.violation()))>2e-4 for c in cons):
        raise RuntimeError("Risk MPC feasibility check failed")
    if decision is not None:
        capture_solution(decision,prob,q,e,meters,a,newpos,ys,active,bad_flags,
            ret,id_cash,deg,slack,continuation,threshold,short,lo,hi,
            dt,prices,EPS_KWH,beta,ALPHA,TERMINAL_PENALTY,E)
    return np.asarray(q.value,float),[float(y.value) for y in ys],str(prob.status)


def d1_context(agent,obs,plan):
    """D1-only features, no actual PV/activation/cleared DAM from RT cache."""
    ctx=agent._day_ahead_context_chunks(obs)
    P=agent.battery_cfg.p_pcs_kw
    x=np.asarray(plan["schedule"],float)
    z=[float(obs["physical"][0]),float(plan["cap_up"])/P,float(plan["cap_down"])/P]
    for arr,scale in ((ctx[:,0],P),(ctx[:,1],100.),(ctx[:,4],100.),(ctx[:,5],100.),(x,P)):
        a=np.asarray(arr,float)/scale
        z.extend([a.mean(),a.min(),a.max()])
        z.extend([v.mean() for v in np.array_split(a,4)])
    return np.asarray(z,float)


def d1_known_cash(agent,obs,plan):
    ctx=agent._day_ahead_context_chunks(obs); dt=agent.dt_hours
    return float(dt/1000.*(ctx[:,1]@np.asarray(plan["schedule"],float)
        +ctx[:,4].sum()*plan["cap_up"]+ctx[:,5].sum()*plan["cap_down"]))


class RiskAgent(PilotAgent):
    def __init__(self,env,fs,cache,lib,scenario_lib,value,soc,beta,future,
                 terminal_model=None,flex_model=None,fraction=.5,*,scenario_mode="historical",
                 enforce_delivery=True,fallback_risk=RISK):
        if scenario_mode not in ("historical","point"):
            raise ValueError("Unknown scenario mode")
        self.scenario_mode=scenario_mode
        self.enforce_delivery=enforce_delivery
        self.fallback_risk=fallback_risk
        self.scenario_lib=scenario_lib
        self.beta,self.future=beta,future
        self.terminal_model,self.flex_model=terminal_model,flex_model
        self.fraction=fraction
        self.decision_trace=False; self.regime_trace={}
        super().__init__(env,fs,cache,lib,"original",True,True,value,soc,RISK)

    def reset(self):
        super().reset()
        self.contexts={}; self.d1_features=None; self.selected_fraction=self.fraction
        self.predicted_flex_gain=0.; self.prospective_trades=0; self.limited_solves=0
        self.risk_fallbacks=0
        self.decisions=[]

    def _plan_for_fraction(self,obs,fraction):
        self.reserve_power_cap_kw=fraction*self.battery_cfg.p_pcs_kw
        self._d1_cache=None
        return super()._build_d1_plan(obs)

    def _build_d1_plan(self,obs):
        if self.flex_model is None:
            plan=self._plan_for_fraction(obs,self.fraction)
            self.selected_fraction=self.fraction
        else:
            plans=[self._plan_for_fraction(obs,f) for f in FRACTIONS]
            scores=[d1_known_cash(self,obs,p)+float(self.flex_model.predict(d1_context(self,obs,p)[None,:])[0])
                    for p in plans]
            k=int(np.argmax(scores)); plan=plans[k]
            self.selected_fraction=FRACTIONS[k]
            self.predicted_flex_gain=float(scores[k]-scores[-1])
        self.reserve_power_cap_kw=self.selected_fraction*self.battery_cfg.p_pcs_kw
        self._d1_cache=None
        self.d1_features=d1_context(self,obs,plan)
        return plan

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
            source_days=[] if self.decision_trace else None
            if self.scenario_mode=="point":
                pvs,prices=pv[None,:],price[None,:]
            else:
                pvs,prices=scenario_window(self.scenario_lib,pv,dam[:n],price,t,
                    bool(mask[0]>.5),self.env._wx_visible_steps,self.battery_cfg.p_pcs_kw,source_days)
            pos=np.asarray(self._day_ahead_schedule[t:end],float)+np.asarray(self.env.id_adjustment_profile_kw[t:end],float)
            specs=eligible_blocks(t,end,L,self.env.intraday_gate_steps,self.env.intraday_block_steps,due,self.future)
            trades=[]
            for g,lo,hi in specs:
                lb,ub=self._position_bounds_kw(slice(lo,hi))
                lb=max(lb,float(self.action_space["intraday"].low[0])); ub=min(ub,float(self.action_space["intraday"].high[0]))
                pos[lo-t:hi-t]=self._day_ahead_schedule[lo:hi]
                trades.append((lo-t,hi-t,lb,ub))
            curve=None
            if end<L:
                z=context_at_gate(self,obs,end); self.contexts[(t,end)]=z
                if self.terminal_model is not None:
                    b=self.battery_cfg
                    curve=value_curve(self.terminal_model,z,b.soc_min*b.e_max_kwh,b.soc_max*b.e_max_kwh,b.e_max_kwh)
            if self.decision_trace:
                probs=self.regime_trace.get((int(self.env._i0),t))
                decision=dict(gate_t=t,end_t=end,dt_h=self.dt_hours,
                    current_sidc_due=due,scenario_mode=self.scenario_mode,
                    delivery_constraints=self.enforce_delivery,beta=self.beta,
                    initial_energy_kwh=float(x[1]),initial_soc=float(x[0]),
                    cap_up_kw=cu,cap_down_kw=cd,target_energy_kwh=self.soc_target*self.battery_cfg.e_max_kwh,
                    mean_pv_kw=pv.copy(),mean_imb_price_eur_mwh=price.copy(),
                    dam_price_eur_mwh=dam[:n].copy(),regime_spread_eur_mwh=spread[:n].copy(),
                    regime_probabilities=None if probs is None else probs[:n].copy(),
                    scenario_pv_kw=pvs.copy(),scenario_imb_price_eur_mwh=prices.copy(),
                    scenario_source_days=source_days,scenario_count=len(pvs),
                    id_price_eur_mwh=context[t:end,2].copy(),base_position_kw=pos.copy(),
                    dam_position_kw=self._day_ahead_schedule[t:end].copy(),
                    existing_id_position_kw=np.asarray(self.env.id_adjustment_profile_kw[t:end],float).copy(),
                    trade_specs=list(specs),trade_bounds=list(trades),
                    terminal_curve=curve,terminal_value_eur_per_kwh=self.value,
                    terminal_mode="none" if end==L else ("fixed" if curve is None else "hgb"),
                    terminal_context=None if end==L else self.contexts[(t,end)].copy(),
                    observed_activation_kw=a,accepted=False,fallback_status="not_used")
                self.decisions.append(decision)
            try:
                self.plan,ys,status=solve_risk_window(self.battery_cfg,self.grid_cfg,self.dt_hours,
                    pvs,prices,context[t:end,2],x[1],self.soc_target*self.battery_cfg.e_max_kwh,
                    cu,cd,a,L-end,self.value,pos,trades,self.beta,curve,enforce_delivery=self.enforce_delivery,decision=decision)
                self.limited_solves+=int(status==cp.USER_LIMIT)
                self.prospective_trades+=sum(g>t for g,_,_ in specs)
                if due:
                    if not specs or specs[0][0]!=t: raise RuntimeError("Missing current SIDC gate")
                    y=ys[0]; action["intraday"]=self._clip_intraday(np.array([y],np.float32))
                    self.id_abs_kwh+=abs(float(action["intraday"][0]))*(target.stop-target.start)*self.dt_hours
                    self.id_solves+=1
                if decision is not None: decision["accepted"]=True
            except (RuntimeError,cp.error.SolverError) as exc:
                if decision is not None: decision["error"]=str(exc)
                self.solve_failures+=1; self.id_failures+=int(due); self.risk_fallbacks+=1
                # Do not execute a trade from an unconstrained fallback.
                try:
                    self.plan,_=solve_in_day(self.battery_cfg,self.grid_cfg,self.dt_hours,
                        pv,price,context[t:end,2],x[1],self.soc_target*self.battery_cfg.e_max_kwh,
                        cu,cd,a,L-end,self.value,pos,self.fallback_risk,None)
                    if decision is not None: decision["fallback_status"]="solved"
                except (RuntimeError,cp.error.SolverError) as exc:
                    self.plan=np.empty(0)
                    if decision is not None:
                        decision.update(fallback_status="failed",fallback_error=str(exc))
            self.plan_gate=t
        idx=t-self.plan_gate
        if not 0<=idx<len(self.plan):
            q=0.; self.fallback_steps+=1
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
                submitted_rt_kw=float(np.asarray(action["real_time"]).reshape(-1)[0]),
                submitted_sidc_kw=float(np.asarray(action["intraday"]).reshape(-1)[0]) if due else None,
                guard_lower_kw=safe_lo,guard_upper_kw=safe_hi)
        return action


def cache_day(fs,clf,delta,env,day,regime_trace=None):
    s=env.day_start_index(day); cache={}
    for t in range(0,fs.L,2):
        X,_=fs.block_features(s,t,fs.L)
        dam=X[:,fs.feat_names.index("dam_t")]
        probs=clf.predict_proba(X[:FORECAST_STEPS])
        spread=probs@delta
        if regime_trace is not None: regime_trace[(s,t)]=probs.copy()
        if not np.isfinite(dam).all(): raise RuntimeError("Invalid visible DAM")
        cache[(s,t)]=(dam,spread)
    return cache


def collect_value_episode(env,agent,day,soc,branch=None,branch_soc=None):
    """Offline counterfactual SOC intervention; never part of evaluation."""
    agent.reset()
    obs,_=env.reset(options={"day":int(day),"soc_init":soc,"activation_seed":0})
    L=env.episode_len; states=np.empty(L+1); rewards=[]
    for t in range(L):
        if t==branch:
            env.battery.soc=float(branch_soc); obs=env._get_obs()
        states[t]=float(obs["physical"][0])
        obs,r,terminated,truncated,info=env.step(agent.act(obs))
        rewards.append(float(r-info["dam_eur"]-info["afrr_capacity_eur"]))
        if (terminated or truncated)!=(t==L-1): raise RuntimeError("Episode length")
    states[L]=env.battery.soc
    G=np.r_[np.cumsum(np.asarray(rewards)[::-1])[::-1],0.]
    X=[]; y=[]
    for (t,end),z in agent.contexts.items():
        # No return spans a later intervention, and no context before an
        # intervention that falls between gate and terminal.
        if branch is not None and (end<branch or t<branch<end): continue
        X.append(np.r_[states[end],z]); y.append(G[end])
    return np.asarray(X),np.asarray(y),agent.solve_failures


def make_agent(name,env,fs,cache,lib,slib,value,soc,vm=None,fm=None,fraction=.5):
    if name in BASELINES: return build_registered_algorithm(name,env)
    if name=="original_joint": return PilotAgent(env,fs,cache,lib,"original",True,True,value,soc,RISK)
    return RiskAgent(env,fs,cache,lib,slib,value,soc,0. if name=="8A_ev" else BETA,
                     name not in ("8A_ev","8A_cvar"),vm if name in ("8C_hgb","8D_flex") else None,
                     fm if name=="8D_flex" else None,fraction)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--phase",choices=["pilot","train-value","train-flex"],default="pilot")
    p.add_argument("--days",type=int,default=8,help="0=all eligible evaluation days")
    p.add_argument("--seeds",type=int,default=1)
    p.add_argument("--smoke",action="store_true")
    p.add_argument("--split",choices=["validation","test"],default="validation")
    p.add_argument("--train-days",type=int,default=16,help="Number of days per training phase; 0=all")
    p.add_argument("--rollouts",type=int,default=2)
    p.add_argument("--with-learned",action="store_true")
    p.add_argument("--models-dir",type=Path,default=ROOT/"outputs/exp8_models")
    p.add_argument("--xlsx",type=Path,default=ROOT/"data/manakidis/System_Imbalance_Forecasting_Sensitivity_Analysis_Data_2025.xlsx")
    args=p.parse_args()
    if args.days<0 or args.seeds<1 or args.rollouts<1 or args.train_days<0: p.error("Invalid counts")
    proto=load_protocol(ROOT/"configs/journal.yaml"); env=make_task_env("T1-Nominal",protocol=proto)
    if env.episode_len!=96 or not np.isclose(env.market.dt_h,.25) or env.intraday_gate_steps!=4 or env.intraday_block_steps!=4:
        raise RuntimeError("Requires original T1 protocol")
    fs=VintageFeatureSpace(env,env.episode_len,args.xlsx); start=env.day_start_index
    train0=sorted(split_days(env,"train",proto)); dev0=sorted(split_days(env,"validation",proto))
    july=[d for d in train0 if env._ts[start(d)].month==7]
    earlier=[d for d in train0 if env._ts[start(d)].month<7]
    cutoff=pd.Timestamp("2025-10-01",tz=env._ts.tz)-pd.Timedelta(minutes=fs.horizon_min)
    train=eligible_days(fs,earlier,start,fs.decision_time(start(july[0]),0),14*1440)
    cal=eligible_days(fs,july,start,fs.decision_time(start(dev0[0]),0),120)
    dev=eligible_days(fs,dev0,start,cutoff,14*1440)
    clf,delta=fit_lookahead_regime(fs,train,cal,start)
    lib=historical_library(env,train); slib=price_pv_library(env,train)
    ix=np.concatenate([np.arange(start(d),start(d)+fs.L) for d in train])
    bat,grid=env.plant.battery,env.plant.grid
    value=float(np.nanmedian(fs.dam[ix])*bat.eta_nom*(1-grid.loss_frac)/1000)
    soc=float(proto["episode"]["soc_init"])
    args.models_dir.mkdir(parents=True,exist_ok=True)
    vp=args.models_dir/"joint_hgb.joblib"; fp=args.models_dir/"d1_flex_hgb.joblib"
    # Separate historical delivery days for value and flexibility fitting.
    value_days=train[:len(train)//2]; flex_days=train[len(train)//2:]
    if args.phase=="train-value":
        days=select_days(value_days,args.train_days)
        rng=np.random.default_rng(42); X=[]; Y=[]; fails=0
        for day in days:
            cache=cache_day(fs,clf,delta,env,day)
            for k in range(args.rollouts):
                agent=make_agent("8B_future",env,fs,cache,lib,slib,value,soc)
                branch=None if k==0 else int(rng.integers(8,44))*2
                bs=None if k==0 else float(rng.uniform(.10,.40) if k%2 else rng.uniform(.60,.90))
                a,b,n=collect_value_episode(env,agent,day,soc,branch,bs)
                if len(b): X.append(a); Y.append(b)
                fails+=n
            print(f"value training {env.day_date(day)} rows={sum(len(y) for y in Y)} fallback_solves={fails}",flush=True)
        xx,yy=np.vstack(X),np.concatenate(Y)
        if len(yy)<100: raise RuntimeError("Insufficient continuation samples")
        _,model=fit_one("hgb",xx,yy)
        joblib.dump(dict(model=model,days=days,rows=len(yy),teacher="8B_future",failures=fails),vp)
        print(f"Saved {vp}",flush=True); return
    vm=None; fm=None
    if args.phase=="train-flex" or args.with_learned:
        vm=joblib.load(vp)["model"]
    if args.phase=="train-flex":
        days=select_days(flex_days,args.train_days); X=[]; Y=[]; logs=[]
        for day in days:
            cache=cache_day(fs,clf,delta,env,day)
            for f in FRACTIONS:
                agent=make_agent("8C_hgb",env,fs,cache,lib,slib,value,soc,vm,fraction=f)
                r=run_episode(env,agent,day,0,soc)
                adj=r["profit_eur"]+value*bat.e_max_kwh*(r["final_soc"]-soc)
                # Residual return under the actual causal downstream policy.
                X.append(agent.d1_features); Y.append(adj-r["dam_eur"]-r["afrr_capacity_eur"])
                logs.append(dict(day=day,date=env.day_date(day),fraction=f,profit=r["profit_eur"],adjusted=adj,
                    cap_up=agent._d1_cap_up_kw,cap_down=agent._d1_cap_down_kw,failures=agent.solve_failures))
                print(f"flex training {env.day_date(day)} cap={f:.1f} adjusted={adj:.2f}",flush=True)
        if len(Y)<30: raise RuntimeError("Use at least ten training days for flexibility model")
        model=HistGradientBoostingRegressor(max_iter=150,max_depth=3,learning_rate=.05,
            min_samples_leaf=max(5,min(20,len(Y)//10)),l2_regularization=2.,early_stopping=False,random_state=0)
        model.fit(np.asarray(X),np.asarray(Y))
        joblib.dump(dict(model=model,days=days,rows=len(Y),teacher="8C_hgb",fractions=FRACTIONS),fp)
        pd.DataFrame(logs).to_csv(args.models_dir/"flex_training.csv",index=False)
        print(f"Saved {fp}",flush=True); return
    if args.with_learned: fm=joblib.load(fp)["model"]
    days=select_days(dev if args.split=="validation" else split_days(env,"test",proto),args.days)
    if args.smoke: days=days[:1]
    seeds=proto["episode"]["activation_seeds"][:args.seeds]
    if len(seeds)!=args.seeds: p.error("Too many seeds")
    names=BASELINES+("original_joint",)+STAGES[:(5 if args.with_learned else 3)]
    rows=[]
    out=ROOT/"outputs"/f"exp8_{args.split}_d{len(days)}_s{len(seeds)}_{'learned' if args.with_learned else 'risk'}"
    out.parent.mkdir(parents=True,exist_ok=True)
    print(f"Experiment 8 {args.split}: {len(days)} days, {seeds}, {names}",flush=True)
    for day in days:
        cache=cache_day(fs,clf,delta,env,day)
        for seed in seeds:
            for name in names:
                agent=make_agent(name,env,fs,cache,lib,slib,value,soc,vm,fm)
                r=run_episode(env,agent,day,seed,soc)
                r.update(controller=name,split=args.split,
                    inventory_adjusted_eur=float(r["profit_eur"]+value*bat.e_max_kwh*(r["final_soc"]-soc)))
                if isinstance(agent,PilotAgent):
                    r.update(cap_up_kw=agent._d1_cap_up_kw,cap_down_kw=agent._d1_cap_down_kw,
                        id_abs_kwh=agent.id_abs_kwh,solve_failures=agent.solve_failures,
                        guard_interventions=agent.guard_interventions,guard_infeasible=agent.guard_infeasible)
                if isinstance(agent,RiskAgent):
                    r.update(reserve_fraction=agent.selected_fraction,prospective_trades=agent.prospective_trades,
                        limited_solves=agent.limited_solves,risk_fallbacks=agent.risk_fallbacks,
                        predicted_flex_gain=agent.predicted_flex_gain)
                rows.append(r)
                print(f"{env.day_date(day)} seed={seed} {name} EUR={r['profit_eur']:.2f} adj={r['inventory_adjusted_eur']:.2f} failures={r.get('solve_failures',0)}",flush=True)
            pd.DataFrame(rows).to_csv(out.with_suffix(".csv"),index=False)
    df=pd.DataFrame(rows); summary=[]
    metrics=["profit_eur","inventory_adjusted_eur","dam_eur","id_eur","imbalance_eur","afrr_capacity_eur",
             "afrr_activation_eur","penalties_eur","final_soc","throughput_kwh","shortfall_mwh",
             "cap_up_kw","cap_down_kw","id_abs_kwh","solve_failures","limited_solves","risk_fallbacks",
             "reserve_fraction","guard_infeasible","prospective_trades"]
    for name,s in df.groupby("controller",sort=False):
        vals={k:float(s[k].mean()) for k in metrics if k in s and s[k].notna().all()}
        req=s.activation_requested_kwh.sum()
        vals["deliverability"]=float(s.activation_delivered_kwh.sum()/req) if req else None
        vals["cvar5"]=lower_cvar(s.profit_eur.to_numpy(),.05)
        summary.append(dict(controller=name,**vals))
        print(f"{name:20s} EUR/day={vals['profit_eur']:.2f} adjusted={vals['inventory_adjusted_eur']:.2f} CVaR5={vals['cvar5']:.2f}",flush=True)
    comps=[]
    for a,b in [("8A_ev","original_joint"),("8A_cvar","8A_ev"),("8B_future","8A_cvar"),
                ("8C_hgb","8B_future"),("8D_flex","8C_hgb")]+[(n,"da-only") for n in names if n!="da-only"]:
        if a not in names or b not in names: continue
        sa=df[df.controller==a].set_index(["day","activation_seed"]).sort_index()
        sb=df[df.controller==b].set_index(["day","activation_seed"]).sort_index()
        d=(sa.profit_eur-sb.profit_eur).groupby(level="day").mean().to_numpy()
        ad=(sa.inventory_adjusted_eur-sb.inventory_adjusted_eur).groupby(level="day").mean().to_numpy()
        item=dict(a=a,b=b,delta=float(d.mean()),adjusted_delta=float(ad.mean()),positive_days=int(np.sum(d>0)))
        if args.days==0 and len(d)>7: item["ci7"]=paired_block_ci(d,7)
        comps.append(item)
        print(f"{a} minus {b}: {d.mean():+.2f} EUR/day (adj {ad.mean():+.2f})",flush=True)
    out.with_suffix(".json").write_text(json.dumps(dict(split=args.split,days=[env.day_date(d) for d in days],
        seeds=list(map(int,seeds)),scenarios=S,beta=BETA,alpha=ALPHA,epsilon_kwh=EPS_KWH,allowed_misses=MISSES,
        value=value,summary=summary,comparisons=comps),indent=2,allow_nan=False),encoding="utf-8")
    print(f"Saved {out}.csv and .json",flush=True)


if __name__=="__main__":
    main()
