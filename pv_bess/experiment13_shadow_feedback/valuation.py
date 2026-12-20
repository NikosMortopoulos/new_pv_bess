"""Stage 1 deterministic forecast-path LP. Not an adaptive recourse or native replay."""
from dataclasses import dataclass
import numpy as np
from scipy.optimize import linprog

@dataclass(frozen=True)
class Plant:
    P: float=373.
    E: float=1075.
    emin: float=53.75
    emax: float=1021.25
    eta: float=.97
    aux: float=2.
    sd: float=1-.001*.25/24
    export: float=373.
    import_: float=373.
    loss: float=.01
    dt: float=.25
    sustain: float=.5
    buffer: float=86.
    taper: float=32.25
    trade: float=373.
    degradation: float=0.

def solve_path(x, e0, pv, id_price, imb_price, p=Plant(), value=.10,
               mismatch_premium=160., block=4, gate=4):
    """x=[DAM kW per slot, daily reserve up/down kW].
    All prices EUR/MWh; LP minimizes negative policy-adjusted EUR.
    Fixed zero activation is a documented Stage-1 assumption.
    Reserve availability constraints use base battery power, conservative
    sustain buffers and directional taper; PCC deficits are diagnostic only.
    Meter and battery complementarity are relaxed and explicitly diagnosed.
    """
    pv, ip, bp = map(lambda z: np.asarray(z,float), (pv,id_price,imb_price))
    n=len(pv); x=np.asarray(x,float)
    if n < 1 or x.shape!=(n+2,) or ip.shape!=(n,) or bp.shape!=(n,) or not np.isfinite(np.r_[x,e0,pv,ip,bp,value]).all():
        raise ValueError("Invalid input shape/value")
    if np.any(pv<0) or np.any(x[-2:]<0) or block<1 or gate<0 or mismatch_premium<=0 or value<0:
        raise ValueError("Invalid physical input")
    # Variables (each group uses contiguous indices)
    ix={}; bounds=[]
    def group(key,k,lo,hi):
        ix[key]=np.arange(len(bounds),len(bounds)+k); bounds.extend([(lo,hi)]*k)
    group('s',n,None,None); group('r',2,0,p.P)
    group('e',n+1,p.emin,p.emax)
    group('d',n,0,p.P+p.aux); group('c',n,0,p.P+p.aux)
    group('ex',n,0,p.export); group('im',n,0,p.import_)
    group('curt',n,0,None); group('pos',n,0,None); group('neg',n,0,None)
    group('y',(n+block-1)//block,-p.trade,p.trade)
    for h in range(len(ix['y'])):
        if h*block<gate: bounds[ix['y'][h]]=(0,0)
    k=len(bounds); obj=np.zeros(k); eq=[]; be=[]; eq_names=[]; ub=[]; bu=[]; ub_names=[]
    def row(terms):
        a=np.zeros(k)
        for i,v in terms: a[i]+=v
        return a
    def equal(name,terms,rhs):
        eq.append(row(terms));be.append(rhs);eq_names.append(name)
    def upper(name,terms,rhs):
        ub.append(row(terms));bu.append(rhs);ub_names.append(name)
    s,r,e,d,c,ex,im,curt,pos,neg,y=(ix[z] for z in ('s','r','e','d','c','ex','im','curt','pos','neg','y'))
    # All commitment dependence is through these equality rows. Their
    # multipliers automatically include every linking constraint contribution.
    for t in range(n): equal(f'fix_dam_{t}',[(s[t],1)],x[t])
    equal('fix_up',[(r[0],1)],x[-2]); equal('fix_down',[(r[1],1)],x[-1])
    equal('fix_initial_energy',[(e[0],1)],e0)
    upper('reserve_sum',[(r[0],1),(r[1],1)],p.P)
    scale=p.dt/1000.
    for t in range(n):
        h=y[t//block]; q=[(d[t],1),(c[t],-1)]
        equal(f'energy_{t}',[(e[t+1],1),(e[t],-p.sd),(d[t],p.sd*p.dt/p.eta),(c[t],-p.sd*p.dt*p.eta)],0)
        equal(f'grid_{t}',[(ex[t],1),(im[t],-1),(curt[t],1),(d[t],-1),(c[t],1)],pv[t]-p.aux)
        upper(f'curtail_{t}',[(curt[t],1)],pv[t])
        equal(f'settlement_{t}',[(ex[t],1-p.loss),(im[t],-1-p.loss),(s[t],-1),(h,-1),(pos[t],-1),(neg[t],1)],0)
        upper(f'commercial_up_{t}',[(s[t],1),(h,1)],p.export)
        upper(f'commercial_down_{t}',[(s[t],-1),(h,-1)],p.import_)
        upper(f'power_up_{t}',q+[(r[0],1)],p.P+p.aux)
        upper(f'power_down_{t}',[(j,-v) for j,v in q]+[(r[1],1)],p.P-p.aux)
        upper(f'sustain_up_{t}',[(e[t],-1),(r[0],p.sustain/p.eta)],-p.emin-p.buffer)
        upper(f'sustain_down_{t}',[(e[t],1),(r[1],p.sustain*p.eta)],p.emax-p.buffer)
        upper(f'taper_up_{t}',q+[(r[0],1),(e[t],-p.P/p.taper)],p.aux-p.P*p.emin/p.taper)
        upper(f'taper_down_{t}',[(j,-v) for j,v in q]+[(r[1],1),(e[t],p.P/p.taper)],p.P*p.emax/p.taper-p.aux)
        # Policy penalty strictly dominates imbalance price; neither sign of
        # mismatch earns positive objective contribution. Actual cash separate.
        pen=abs(bp[t])+mismatch_premium
        obj[pos[t]]=scale*(pen-bp[t]); obj[neg[t]]=scale*(pen+bp[t])
        obj[h]-=scale*ip[t]
        # Small explicit numerical regularizer prevents free simultaneous modes.
        obj[d[t]]=obj[c[t]]=p.dt*(p.degradation+1.e-5)
    obj[e[-1]]=-value
    res=linprog(obj,A_ub=np.asarray(ub),b_ub=bu,A_eq=np.asarray(eq),b_eq=be,
                bounds=bounds,method='highs')
    if not res.success: raise RuntimeError(f"Forecast LP failed: {res.message}")
    z=res.x; q=z[d]-z[c]-p.aux; meter=(1-p.loss)*z[ex]-(1+p.loss)*z[im]
    trade=z[y][np.arange(n)//block]; err=meter-x[:n]-trade
    simultaneous_dc=float(np.max(np.minimum(z[d],z[c])))
    simultaneous_grid=float(np.max(np.minimum(z[ex],z[im])))
    raw=pv+q
    voluntary_curtail=float(np.max(np.maximum(z[curt]-np.maximum(raw-p.export,0),0)))
    return dict(Q=float(-res.fun-value*e0), gradient=-res.eqlin.marginals[:n+2],
                initial_energy_gradient=float(-res.eqlin.marginals[n+2]-value),
                dual_eq=dict(zip(eq_names,-res.eqlin.marginals)),
                dual_ub=dict(zip(ub_names,-res.ineqlin.marginals)),
                slack_ub=dict(zip(ub_names,res.ineqlin.residual)),
                battery=q,energy=z[e],meter=meter,trade=trade,imbalance=err,
                id_cash=float(scale*ip@trade),imbalance_cash=float(scale*bp@err),
                tracking_penalty=float(scale*(np.abs(bp)+mismatch_premium)@np.abs(err)),
                terminal_inventory=float(value*(z[e[-1]]-e0)),
                simultaneous_dc_kw=simultaneous_dc,simultaneous_grid_kw=simultaneous_grid,
                voluntary_curtail_kw=voluntary_curtail,
                pcc_up_deficit_kw=np.maximum(raw+x[-2]-p.export,0),
                pcc_down_deficit_kw=np.maximum(-p.import_-(raw-x[-1]),0))

def validate_gradient(x, evaluator, step=.05, tol=1e-5):
    """A concave LP value has a supergradient: right slope <= g <= left slope.
    Check all commitment dimensions, permitting one-sided feasibility at bounds.
    """
    x=np.asarray(x,float); ref=evaluator(x); g=ref['gradient']; rows=[]
    for j in range(len(x)):
        v=np.zeros_like(x);v[j]=step
        left=right=None
        try: right=(evaluator(x+v)['Q']-ref['Q'])/step
        except (RuntimeError, ValueError): pass
        try: left=(ref['Q']-evaluator(x-v)['Q'])/step
        except (RuntimeError, ValueError): pass
        ok=(left is not None or right is not None) and (right is None or g[j]>=right-tol) and (left is None or g[j]<=left+tol)
        rows.append(dict(index=j,dual=float(g[j]),left=left,right=right,passed=bool(ok)))
    return rows
