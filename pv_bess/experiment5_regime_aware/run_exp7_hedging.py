"""Experiment 7A/B: backed SIDC correction and downside-aware hedging.

Original D-1 and RT RBC, native settlement. No intentional unsupported
commercial sales. Historical activation replay is a separate opt-in mode.
"""
from __future__ import annotations
import argparse
import copy
import json
from pathlib import Path
import re
import numpy as np
import pandas as pd
from pv_bess_gym import build_registered_algorithm
from pv_bess_gym.agents.day_ahead_baselines import DayAheadOptimizedDAIDMPCAgent
from pv_bess_gym.benchmark.tasks import make_task_env,load_protocol,split_days
from pv_bess_gym.benchmark.episodes import run_episode
from pv_bess_gym.data.builders.ipto_balancing import file_version
from run_approach_a import paired_block_ci

ROOT=Path(__file__).resolve().parent.parent
N_SCENARIOS=5
N_CANDIDATES=7
BETA=.25
ALPHA=.2
VALUE=.10626
BASELINES=("da-only","da-opt-rbc","da-opt-rt-mpc","da-opt-id-mpc","da-opt-mpc")
NEW=("7A_backed","7B_backed_cvar")


def lower_cvar(values,alpha):
    """Equal-weight lower-tail mean, including fractional boundary mass."""
    v=np.sort(np.asarray(values,float))
    if not len(v) or not np.isfinite(v).all() or not 0<alpha<=1:
        raise ValueError("Invalid CVaR input")
    mass=alpha*len(v); w=np.clip(mass-np.arange(len(v)),0.,1.)
    return float(w@v/mass)


def candidates(residual,lo,hi):
    """Only hedge toward the mean no-new-trade forecast delivery.

    Intra-block physical feasibility is scenario dependent. This limits
    block-energy exposure; it does not guarantee per-MTU delivery.
    """
    if lo>0 or hi<0:
        raise ValueError("Zero adjustment must be commercially admissible")
    end=float(np.clip(residual,lo,hi))
    return np.linspace(0.,end,N_CANDIDATES)


def ratios(energy,capacity,dt=.25):
    """No missing values imputed. Zero/zero means no awarded service."""
    e,c=np.abs(np.asarray(energy,float)),np.abs(np.asarray(capacity,float))
    out=np.full(e.shape,np.nan)
    valid=np.isfinite(e)&np.isfinite(c)
    np.divide(e,c*dt,out=out,where=valid&(c>0))
    out[valid&(c==0)&(e==0)]=0.
    return out


def read_product(root,product,patterns,clock):
    """Read latest archive rows with explicitly selected source clock.

    Missing or ambiguous DST rows remain absent, not zero-filled.
    Read all matching files recursively; fail on no usable workbook.
    """
    paths=sorted(p for p in root.rglob("*") if p.is_file()
                 and product.lower() in p.name.lower() and p.suffix.lower() in {".xls",".xlsx"})
    frames=[]; skipped=[]; headers=set(); ambiguous=0
    for p in paths:
        raw=pd.read_excel(p,header=0)
        raw.columns=[str(c).strip() for c in raw.columns]
        start=next((c for c in raw.columns if c.upper()=="STARTDATE"),None)
        chosen={k:next((c for c in raw.columns if re.search(pat,c,re.I)),None) for k,pat in patterns.items()}
        if start is None or any(v is None for v in chosen.values()):
            skipped.append(p.name); continue
        headers.update(chosen.values())
        stamp=pd.to_datetime(raw[start],errors="coerce",dayfirst=True,format="mixed")
        if stamp.dt.tz is None:
            stamp=stamp.dt.tz_localize(clock,ambiguous="NaT",nonexistent="NaT")
        stamp=stamp.dt.tz_convert("UTC")
        ambiguous+=int(stamp.isna().sum())
        f=pd.DataFrame({"timestamp":stamp,**{k:pd.to_numeric(raw[c],errors="coerce") for k,c in chosen.items()}})
        f["version"]=file_version(p)+(.5 if p.suffix.lower()==".xlsx" else 0.)
        frames.append(f.dropna(subset=["timestamp"]))
    if not frames:
        raise ValueError(f"No parseable {product} workbooks under {root}")
    f=pd.concat(frames,ignore_index=True).sort_values(["timestamp","version"],kind="stable")
    f=f.drop_duplicates("timestamp",keep="last").set_index("timestamp").sort_index()
    return f,dict(files=len(paths),parsed=len(frames),skipped=skipped,headers=sorted(headers),
                  invalid_timestamps=ambiguous,spacing_minutes=f.index.to_series().diff().dt.total_seconds().div(60).value_counts().head(5).to_dict())


def audit_activation(env,root,clock):
    if not clock:
        raise ValueError("Specify --activation-clock after inspecting raw STARTDATE timestamps")
    e,em=read_product(root,"BalancingEnergyProduct",{"up":r"total\s+afrr\s+up","down":r"total\s+afrr\s+dn"},clock)
    c,cm=read_product(root,"BalancingCapacityProduct",{"up":r"afrrq_up","down":r"afrrq_dn"},clock)
    idx=pd.DatetimeIndex(env._ts).tz_convert("UTC")
    e,c=e.reindex(idx),c.reindex(idx)
    out=np.column_stack([ratios(e[k],c[k],env.market.dt_h) for k in ("up","down")])
    report={"clock":clock,"energy":em,"capacity":cm,"rows":len(idx),"directions":{}}
    for i,k in enumerate(("up","down")):
        v=out[:,i]; finite=v[np.isfinite(v)]
        report["directions"][k]=dict(missing=int(np.sum(~np.isfinite(v))),
            above_one=int(np.sum(v>1)),zero_capacity_positive_energy=int(np.sum((c[k]==0)&(e[k].abs()>0))),
            maximum=float(np.max(finite)) if len(finite) else None,
            mean=float(np.mean(finite)) if len(finite) else None)
    print(json.dumps(report,indent=2,default=str),flush=True)
    return out,report


def install_historical_activation(env,a,days,allow_clip):
    """Override only episode activation source; do not rebuild market dataset."""
    ix=np.concatenate([np.arange(env.day_start_index(d),env.day_start_index(d)+env.episode_len) for d in days])
    sub=a[ix]
    if not np.isfinite(sub).all():
        raise ValueError(f"Missing/invalid historical ratios on selected days: {int(np.sum(~np.isfinite(sub)))} values")
    if np.any(sub>1) and not allow_clip:
        raise ValueError("Ratios >1 on selected days; inspect audit before explicitly opting into --allow-clip")
    a=np.clip(a,0.,1.)
    def historical(start_idx,activation_seed=None):
        v=a[int(start_idx):int(start_idx)+env.episode_len]
        if len(v)!=env.episode_len or not np.isfinite(v).all():
            raise ValueError("Historical activation unavailable for episode")
        return v[:,0].copy(),v[:,1].copy()
    env.activation_series=historical
    return int(np.sum(sub>1))


def library(env,days):
    """Historical forecast errors and activation paths, paired within day.

    Prior delivery dates only. Short-lead weather assumed visible within
    three hours by original protocol; pre-commit gate uses D-1 error.
    """
    out=[]
    for d in days:
        s=env.day_start_index(d); sl=slice(s,s+env.episode_len)
        up,dn=env.activation_series(s,2026)
        row=dict(day=d,short=env._wx["short_lead"][0][sl],
                 da=env._wx[env._wx_da][0][sl],
                 pv=env._pv_act[sl],dam=env._dam[sl],
                 spread=env._imb[sl]-env._dam[sl],up=up,dn=dn)
        if all(np.isfinite(v).all() for k,v in row.items() if k!="day"):
            out.append(row)
    if len(out)<N_SCENARIOS:
        raise ValueError("Too few complete training paths")
    return out


def select_paths(lib,pv,dam,t,end,precommit,P):
    """Five deterministic nearest-neighbor representatives by mean spread."""
    sl=slice(t,end); key="da" if precommit else "short"
    ranked=sorted(lib,key=lambda r:(float(np.mean(((r[key][sl]-pv)/P)**2)
                        +np.mean(((r["dam"][sl]-dam)/100.)**2)),r["day"]))[:25]
    ranked=sorted(ranked,key=lambda r:(float(np.mean(r["spread"][sl])),r["day"]))
    return [ranked[int(g[len(g)//2])] for g in np.array_split(np.arange(len(ranked)),N_SCENARIOS)]


class HedgeAgent(DayAheadOptimizedDAIDMPCAgent):
    """Only overrides SIDC decision. Original D-1 and original RBC unchanged."""
    def __init__(self,env,lib,beta):
        self.lib,self.beta=lib,beta
        super().__init__(env)

    def reset(self):
        super().reset()
        self.id_abs_kwh=0.; self.id_net_kwh=0.; self.hedge_gates=0
        self.id_zero_gates=0; self.risk_veto_gates=0

    def _roll(self,obs,t,end,target,y,pv,dam,imb,id_price,up,dn):
        """Counterfactual prediction under the exact original RBC and Battery.step.

        Only the current activation and PV are observed. All future values
        in these arguments are forecast/scenario values from the library.
        """
        bat=copy.copy(self.env.battery); grid=self.env.grid
        cu,cd=self._d1_cap_up_kw,self._d1_cap_down_kw
        pos=np.asarray(self._day_ahead_schedule[t:end],float)+np.asarray(self.env.id_adjustment_profile_kw[t:end],float)
        lo,hi=target.start-t,target.stop-t
        pos[lo:hi]=np.asarray(self._day_ahead_schedule[target],float)+y
        net=[]; score=0.; dt=self.dt_hours
        for i,k in enumerate(range(t,end)):
            physical=np.asarray(obs["physical"],float).copy()
            physical[0]=bat.soc; physical[2]=pv[i]; physical[7]=dam[i]; physical[16]=pos[i]
            if k==t:
                # The actual original RBC sees the pre-action observation.
                physical[16]=obs["physical"][16]
            base=self._rbc_realtime_dispatch_kw({"physical":physical})
            au=self.env._activation_from_signal(float(up[i]),cu)
            ad=self.env._activation_from_signal(float(dn[i]),cd)
            a=au-ad; req=base+a
            b=bat.step(req,dt_h=dt); g=grid.apply(pv[i]+b["p_real_kw"])
            meter=g["inj_metered_kw"] if self.env.options.metering_losses else g["inj_capped_kw"]
            delivered=meter-a
            net.append(delivered)
            short=max(0.,abs(req)-abs(b["p_real_kw"]))
            # Activation/capacity/DAM and already committed ID revenue
            # independent of candidate y; omitted from incremental score.
            score+=dt/1000.*(imb[i]*(delivered-pos[i])
                -self.env.market.fallback_shortfall_penalty_eur_per_mwh*short)
            score-=b["deg_cost"]
            if lo<=i<hi:
                score+=dt/1000.*id_price[i]*y
        score+=VALUE*bat.e_kwh
        return float(score),np.asarray(net,float)

    def _solve_intraday_mpc(self,obs):
        target=self._target_slice()
        if target.start>=target.stop:
            return np.zeros(1,np.float32)
        t,end=int(self.env.t),target.stop
        context=self._day_ahead_context_chunks(obs)
        pv=np.maximum(context[t:end,0],0.); dam=context[t:end,1].astype(float)
        idp=context[t:end,2].astype(float); x=np.asarray(obs["physical"],float)
        precommit=bool(obs["action_mask"][0]>.5)
        sl=slice(t,end); key="da" if precommit else "short"
        paths=select_paths(self.lib,pv,dam,t,end,precommit,self.battery_cfg.p_pcs_kw)
        scenarios=[]
        for r in paths:
            p=np.maximum(pv+r["pv"][sl]-r[key][sl],0.)
            p[0]=x[2]
            up=r["up"][sl].copy(); dn=r["dn"][sl].copy()
            up[0]=x[12]; dn[0]=x[13]
            scenarios.append((p,dam,dam+r["spread"][sl],idp,up,dn))
        baseline=[self._roll(obs,t,end,target,0.,*s) for s in scenarios]
        lo,hi=target.start-t,target.stop-t
        residual=float(np.mean([np.mean(m[lo:hi]-self._day_ahead_schedule[target]) for _,m in baseline]))
        lower,upper=self._position_bounds_kw(target)
        lower=min(0.,max(lower,float(self.action_space["intraday"].low[0])))
        upper=max(0.,min(upper,float(self.action_space["intraday"].high[0])))
        grid=candidates(residual,lower,upper)
        scores=[]; means=[]
        for y in grid:
            delta=np.array([self._roll(obs,t,end,target,float(y),*s)[0]-b[0]
                            for s,b in zip(scenarios,baseline)])
            mu=float(delta.mean()); tail=lower_cvar(delta,ALPHA)
            scores.append((1-self.beta)*mu+self.beta*tail); means.append(mu)
        best=int(np.argmax(scores)); y=float(grid[best])
        self.hedge_gates+=1
        self.id_zero_gates+=int(abs(y)<1e-6)
        self.risk_veto_gates+=int(best!=int(np.argmax(means)))
        self.id_abs_kwh+=abs(y)*(hi-lo)*self.dt_hours
        self.id_net_kwh+=y*(hi-lo)*self.dt_hours
        return self._clip_intraday(np.array([y],np.float32))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--split",choices=["validation","test"],default="validation")
    p.add_argument("--days",type=int,default=8,help="0=all, otherwise evenly spaced days")
    p.add_argument("--seeds",type=int,default=1)
    p.add_argument("--smoke",action="store_true")
    p.add_argument("--baseline-only",action="store_true")
    p.add_argument("--raw-activation",type=Path)
    p.add_argument("--activation-clock",choices=["Europe/Brussels","Europe/Athens","UTC"])
    p.add_argument("--audit-activation",action="store_true")
    p.add_argument("--confirm-units",action="store_true",help="Confirm energy MWh, capacity MW, quarter-hour start stamps")
    p.add_argument("--allow-clip",action="store_true",help="Explicitly accept clipped ratios after audit")
    args=p.parse_args()
    if args.days<0 or args.seeds<1:
        p.error("Invalid days/seeds")
    proto=load_protocol(ROOT/"configs/journal.yaml")
    env=make_task_env("T1-Nominal",protocol=proto)
    if env.episode_len!=96 or not np.isclose(env.market.dt_h,.25) or env.intraday_gate_steps!=4 or env.intraday_block_steps!=4:
        raise RuntimeError("Requires original T1 96-slot hourly SIDC protocol")
    dates=split_days(env,args.split,proto)
    days=dates if args.days==0 else [dates[i] for i in np.linspace(0,len(dates)-1,min(args.days,len(dates)),dtype=int)]
    if args.smoke: days=dates[:1]
    # Freeze all training to Jan-Jun, original held-out weeks excluded,
    # 14-day embargo before Aug 1. No test-period fitting.
    cutoff=pd.Timestamp("2025-08-01")-pd.Timedelta(days=14)
    train=[d for d in split_days(env,"train",proto)
           if pd.Timestamp(env.day_date(d)).month<=6 and pd.Timestamp(env.day_date(d))+pd.Timedelta(days=1)<=cutoff]
    seeds=proto["episode"]["activation_seeds"][:args.seeds]
    mode="synthetic"; clipped=0; audit=None
    if args.raw_activation is not None:
        a,audit=audit_activation(env,args.raw_activation,args.activation_clock)
        if args.audit_activation: return
        if not args.confirm_units:
            p.error("Inspect raw units and timestamps, then use --confirm-units")
        if args.seeds!=1:
            p.error("Historical replay has one observed path per day; use --seeds 1")
        clipped=install_historical_activation(env,a,days if args.baseline_only else train+days,args.allow_clip)
        mode="historical_ratio"
    elif args.audit_activation:
        p.error("--audit-activation requires --raw-activation")
    elif len(seeds)!=args.seeds:
        p.error("Too many seeds")
    lib=None if args.baseline_only else library(env,train)
    soc=float(proto["episode"]["soc_init"])
    controllers=BASELINES if args.baseline_only else BASELINES+NEW
    rows=[]
    out=ROOT/"outputs"/f"exp7_{mode}_{args.split}_d{len(days)}_s{len(seeds)}_{'baselines' if args.baseline_only else 'all'}"
    out.parent.mkdir(parents=True,exist_ok=True)
    print(f"{mode}: {len(days)} days, seeds={seeds}, original baselines first",flush=True)
    for name in controllers:
        # Original run_journal creates a new agent every 8 days, preserving
        # its warm-start order across day/seed within each chunk.
        for start in range(0,len(days),8):
            agent=(HedgeAgent(env,lib,0. if name==NEW[0] else BETA)
                   if name in NEW else build_registered_algorithm(name,env))
            for day in days[start:start+8]:
                for seed in seeds:
                    r=run_episode(env,agent,day,seed,soc)
                    r.update(controller=name,split=args.split,activation_mode=mode,
                             inventory_adjusted_eur=float(r["profit_eur"]+VALUE*env.plant.battery.e_max_kwh*(r["final_soc"]-soc)))
                    if name in NEW:
                        r.update(id_abs_kwh=agent.id_abs_kwh,id_net_kwh=agent.id_net_kwh,
                                 hedge_gates=agent.hedge_gates,id_zero_gates=agent.id_zero_gates,risk_veto_gates=agent.risk_veto_gates)
                    rows.append(r)
                print(f"{name} {env.day_date(day)} EUR={np.mean([r['profit_eur'] for r in rows[-len(seeds):]]):.2f}",flush=True)
        pd.DataFrame(rows).to_csv(out.with_suffix(".csv"),index=False)
    df=pd.DataFrame(rows); summary=[]
    metrics=["profit_eur","inventory_adjusted_eur","dam_eur","id_eur","imbalance_eur","afrr_capacity_eur",
             "afrr_activation_eur","penalties_eur","final_soc","throughput_kwh","shortfall_mwh","id_abs_kwh","id_net_kwh","risk_veto_gates"]
    for name,s in df.groupby("controller",sort=False):
        vals={k:float(s[k].mean()) for k in metrics if k in s and s[k].notna().all()}
        req=s.activation_requested_kwh.sum()
        vals["deliverability"]=float(s.activation_delivered_kwh.sum()/req) if req else None
        vals["episode_cvar5"]=lower_cvar(s.profit_eur.to_numpy(),.05)
        summary.append(dict(controller=name,**vals))
        print(f"{name:20s} EUR/day={vals['profit_eur']:.2f} adjusted={vals['inventory_adjusted_eur']:.2f} CVaR5={vals['episode_cvar5']:.2f}",flush=True)
    comparisons=[]
    for name in controllers[1:]:
        for ref in (("da-only","da-opt-id-mpc",NEW[0]) if name==NEW[1] else (("da-only","da-opt-id-mpc") if name==NEW[0] else ("da-only",))):
            a=df[df.controller==name].set_index(["day","activation_seed"]).sort_index()
            b=df[df.controller==ref].set_index(["day","activation_seed"]).sort_index()
            d=(a.profit_eur-b.profit_eur).groupby(level="day").mean().to_numpy()
            ad=(a.inventory_adjusted_eur-b.inventory_adjusted_eur).groupby(level="day").mean().to_numpy()
            item=dict(a=name,b=ref,delta=float(d.mean()),adjusted_delta=float(ad.mean()),positive_days=int(np.sum(d>0)))
            if args.days==0 and len(d)>7:
                item["ci7"]=paired_block_ci(d,7)
            comparisons.append(item)
            print(f"{name} minus {ref}: {d.mean():+.2f} EUR/day (adj {ad.mean():+.2f})",flush=True)
    out.with_suffix(".json").write_text(json.dumps(dict(mode=mode,split=args.split,days=[env.day_date(d) for d in days],
        seeds=list(map(int,seeds)),beta=BETA,alpha=ALPHA,scenarios=N_SCENARIOS,value=VALUE,
        clipped_selected_values=clipped,activation_audit=audit,summary=summary,comparisons=comparisons),
        indent=2,default=str,allow_nan=False),encoding="utf-8")
    print(f"Saved {out}.csv and .json",flush=True)


if __name__=="__main__":
    main()
