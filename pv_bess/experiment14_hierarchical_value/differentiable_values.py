"""Small NumPy MLP and a differentiable, regularized terminal-inventory layer.

This layer is a reduced decision-training surrogate, not the native multi-step
MPC. Its forward optimum is analytic even for a nonconcave label curve.
"""
from __future__ import annotations
import numpy as np


def softplus(x):
    return np.logaddexp(x, 0.)


def sigmoid(x):
    return np.exp(-np.logaddexp(0., -x))


def preprocess(X, model=None):
    X=np.asarray(X,float)
    if model is None:
        med=np.array([np.median(c[np.isfinite(c)]) if np.isfinite(c).any() else 0. for c in X.T])
        A=np.where(np.isfinite(X),X,med)
        mu=A.mean(0);sd=A.std(0);sd[sd<1e-8]=1.
        model=dict(median=med.tolist(),mean=mu.tolist(),scale=sd.tolist())
    med,mu,sd=(np.asarray(model[k]) for k in ("median","mean","scale"))
    return np.clip((np.where(np.isfinite(X),X,med)-mu)/sd,-6.,6.), model


class MLP:
    def __init__(self,nin,nout,rng,hidden=(16,8)):
        sizes=(nin,*hidden,nout)
        self.params=[]
        for a,b in zip(sizes[:-1],sizes[1:]):
            self.params.extend([rng.normal(0.,np.sqrt(2/(a+b)),(a,b)),np.zeros(b)])
    def forward(self,x):
        hs=[x]
        for j in range(0,len(self.params),2):
            z=hs[-1]@self.params[j]+self.params[j+1]
            hs.append(np.tanh(z) if j+2<len(self.params) else z)
        return hs[-1],hs
    def backward(self,g,hs):
        grad=[None]*len(self.params)
        for j in range(len(self.params)//2-1,-1,-1):
            if j<len(self.params)//2-1: g=g*(1-hs[j+1]**2)
            grad[2*j]=hs[j].T@g
            grad[2*j+1]=g.sum(0)
            g=g@self.params[2*j].T
        return grad
    def snapshot(self): return [x.copy() for x in self.params]
    def restore(self,p): self.params=[x.copy() for x in p]


class Adam:
    def __init__(self,model,lr):
        self.model=model;self.lr=lr;self.i=0
        self.m=[np.zeros_like(p) for p in model.params]
        self.v=[np.zeros_like(p) for p in model.params]
    def step(self,grad):
        self.i+=1
        norm=np.sqrt(sum(np.sum(g*g) for g in grad))
        scale=min(1.,10./max(norm,1e-12))
        for j,(p,g) in enumerate(zip(self.model.params,grad)):
            g=g*scale
            self.m[j]=.9*self.m[j]+.1*g
            self.v[j]=.999*self.v[j]+.001*g*g
            p-=self.lr*(self.m[j]/(1-.9**self.i))/(np.sqrt(self.v[j]/(1-.999**self.i))+1e-8)


def decode_curve(raw,energy):
    """Output decreasing marginal slopes; allow a negative high-SOC value."""
    raw=np.asarray(raw,float)
    s=np.empty_like(raw)
    s[:,0]=.2*raw[:,0]
    s[:,1:]=s[:,:1]-np.cumsum(.04*softplus(raw[:,1:]),axis=1)
    bounded=np.clip(s,-.5,.5)
    delta=np.diff(energy)
    v=np.c_[np.zeros(len(s)),np.cumsum(bounded*delta,axis=1)]
    ref=int(np.flatnonzero(np.isclose(energy,(energy[0]+energy[-1])/2))[0])
    return v-v[:,ref,None],bounded,s,ref


def slope_backward(g_s,raw,s):
    g_s=g_s*((s>-.5)&(s<.5))
    g=np.zeros_like(raw)
    g[:,0]=.2*g_s.sum(1)
    g[:,1:]=-.04*sigmoid(raw[:,1:])*np.flip(np.cumsum(np.flip(g_s[:,1:],axis=1),axis=1),axis=1)
    return g


def curve_backward(g_v,raw,s,energy,ref):
    g_v=g_v.copy()
    g_v[:,ref]-=g_v.sum(1)
    g_s=np.flip(np.cumsum(np.flip(g_v[:,1:],axis=1),axis=1),axis=1)*np.diff(energy)
    return slope_backward(g_s,raw,s)


def decision_layer(energy,values,prices,rho=0.00035):
    """Solve max_e V(e)-p(e-e_ref)-rho/2*(e-e_ref)^2 exactly.

    Vectorized enumeration of every segment's constrained stationary point.
    For the differentiable training model, V is concave. The same solver can
    evaluate a nonconcave realized label without relaxation. Derivative wrt
    winning segment slope is 1/rho in its interior, zero at a knot.
    """
    E=np.asarray(energy,float);V=np.asarray(values,float);p=np.asarray(prices,float)
    if V.ndim!=2 or V.shape[1]!=len(E) or rho<=0 or p.ndim!=1: raise ValueError("Invalid decision inputs")
    s=np.diff(V,axis=1)/np.diff(E)
    ref=(E[0]+E[-1])/2
    raw=ref+(s[:,None,:]-p[None,:,None])/rho
    e=np.clip(raw,E[:-1],E[1:])
    obj=V[:,None,:-1]+s[:,None,:]*(e-E[:-1])-p[None,:,None]*(e-ref)-.5*rho*(e-ref)**2
    idx=obj.argmax(2)
    select=lambda a: np.take_along_axis(a,idx[:,:,None],axis=2)[:,:,0]
    chosen=select(e); interior=(chosen>E[idx]+1e-8)&(chosen<E[idx+1]-1e-8)
    return chosen,select(obj),idx,interior


def decision_loss(raw,Y,energy,prices,rho=.00035):
    pred,_,unbounded,_=decode_curve(raw,energy)
    e,_,idx,interior=decision_layer(energy,pred,prices,rho)
    _,best,_,_=decision_layer(energy,Y,prices,rho)
    ref=(energy[0]+energy[-1])/2
    k=np.clip(np.searchsorted(energy,e,side="right")-1,0,len(energy)-2)
    true_s=np.diff(Y,axis=1)/np.diff(energy)
    rr=np.arange(len(Y))[:,None]
    actual=Y[rr,k]+true_s[rr,k]*(e-energy[k])-prices[None,:]*(e-ref)-.5*rho*(e-ref)**2
    regret=best-actual
    # Subgradient away from exact knots and active-set switches.
    deriv=-(true_s[rr,k]-prices[None,:]-rho*(e-ref))*interior/rho/regret.size/100.
    g_s=np.zeros_like(raw)
    np.add.at(g_s,(np.broadcast_to(rr,idx.shape),idx),deriv)
    return float(regret.mean()),slope_backward(g_s,raw,unbounded)


def rank_loss(pred,target,groups,tau=15.):
    """Differentiable expected downstream regret over matched D1 variants."""
    g=np.zeros_like(pred);loss=[]
    for ix in groups:
        a=pred[ix,0]/tau;a-=a.max()
        prob=np.exp(a);prob/=prob.sum()
        y=target[ix,0];ev=prob@y
        loss.append(y.max()-ev)
        g[ix,0]=-prob*(y-ev)/tau/max(len(groups),1)/100.
    return float(np.mean(loss)) if loss else 0.,g
