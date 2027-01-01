"""Small discrete strategic RL policy. NumPy-only fitted Q iteration.

One action chooses a D1 resource allocation and midnight inventory preference;
MPC still decides the physical and market actions. The catalogue contains the
unmodified teacher. This is intentionally a small first RL experiment.
"""
from __future__ import annotations
import numpy as np

# Caps are fractions of the original directional reserve limit, not of PCS.
# DAM budget is a soft nominal D1 battery-discharge budget (usable kWh fraction).
# None means no change to the original objective.
ACTIONS = [
    dict(name="teacher",up=1.,down=1.,dam=None,target=None),
    dict(name="limit_up",up=.5,down=1.,dam=None,target=None),
    dict(name="limit_down",up=1.,down=.5,dam=None,target=None),
    dict(name="limit_both",up=.5,down=.5,dam=None,target=None),
    dict(name="leave_sidc_energy",up=1.,down=1.,dam=.5,target=None),
    dict(name="midnight30",up=1.,down=1.,dam=None,target=.30),
    dict(name="midnight60",up=1.,down=1.,dam=None,target=.60),
    dict(name="flex_midnight30",up=.5,down=.5,dam=.5,target=.30),
    dict(name="flex_midnight60",up=.5,down=.5,dam=.5,target=.60),
]
N_ACTIONS=len(ACTIONS)
TAIL=.10626
TARGET_PENALTY=.18 # EUR/kWh absolute deviation from desired midnight energy
DAM_PENALTY=.08 # EUR/kWh planned discharge above soft D1 budget
GAMMA=.98
REWARD_SCALE=100.


def terminal_curve(bat,target):
    """Same concave PWL soft target at D1 and midnight-ending MPC horizons."""
    e=np.array([bat.soc_min,target,bat.soc_max])*bat.e_max_kwh
    if not np.all(np.diff(e)>0):raise ValueError("Invalid target")
    v=TAIL*e-TARGET_PENALTY*np.abs(e-target*bat.e_max_kwh)
    return e,v


def reward_cash(cash,imbalance_cash,imbalance_kwh,id_price,throughput_kwh,
                failures,shortfall_mwh,violation_kw,terminal_soc=None,capacity=1075.):
    """Non-speculative synthetic-settlement reward in EUR.

    Realized ID proxy is used ONLY to evaluate reward, not as an RL feature.
    Synthetic cash replaces actual imbalance cash; both directions are adverse
    relative to the same ID settlement reference. Native actual cash is retained
    independently. The 25 EUR/MWh margin is a fixed training preference;
    the executing MPC keeps its own Exp19 directional risk premiums.
    """
    d=np.asarray(imbalance_kwh,float);p=np.asarray(id_price,float)
    synthetic=float(np.sum(p*d-25.*np.abs(d)))/1000.
    r=float(cash-imbalance_cash+synthetic-.04*throughput_kwh
            -25.*failures-1000.*shortfall_mwh-10.*violation_kw)
    if terminal_soc is not None:r+=TAIL*capacity*(terminal_soc-.5)
    return r


class FittedQ:
    """Regularized fitted Q over shared state + action-specific residuals.

    Replay includes actual next-day SoC. Withheld data never enters the fit.
    Fixed scaling avoids fitting a scaler on evaluation data. The shared
    state term captures day-to-day exogenous value; residuals rank actions.
    """
    def __init__(self,n_features,seed=0):
        self.n=int(n_features);self.rng=np.random.default_rng(seed)
        self.w=np.zeros((N_ACTIONS+1)*(self.n+1))
        self.count=np.zeros(N_ACTIONS,dtype=int);self.memory=[]
    def phi(self,s,a):
        x=np.r_[1.,np.asarray(s,float)]
        if x.shape!=(self.n+1,) or not np.isfinite(x).all():raise ValueError("Invalid RL state")
        z=np.zeros_like(self.w);z[:len(x)]=x
        z[(a+1)*len(x):(a+2)*len(x)]=x
        return z
    def q(self,s):return np.array([self.phi(s,a)@self.w for a in range(N_ACTIONS)])
    def act(self,s,epsilon=0.):
        if epsilon>0 and (len(self.memory)<2*N_ACTIONS or self.rng.random()<epsilon):
            if len(self.memory)<2*N_ACTIONS:
                least=np.flatnonzero(self.count==self.count.min())
                return int(self.rng.choice(least))
            return int(self.rng.integers(N_ACTIONS))
        q=self.q(s)
        # Do not greedily deploy unobserved actions.
        supported=(self.count>=3);supported[0]=True
        return int(np.argmax(np.where(supported,q,-np.inf)))
    def observe(self,s,a,r,next_s,done):
        self.memory.append((np.asarray(s,float),int(a),float(r),np.asarray(next_s,float),bool(done)))
        self.count[a]+=1
    def fit(self,iterations=6):
        if len(self.memory)<N_ACTIONS:return
        x=np.stack([self.phi(s,a) for s,a,_,_,_ in self.memory])
        r=np.array([r/REWARD_SCALE for _,_,r,_,_ in self.memory])
        nxt=np.stack([[self.phi(ns,a) for a in range(N_ACTIONS)] for _,_,_,ns,_ in self.memory])
        done=np.array([d for *_,d in self.memory],bool)
        # Action interactions receive stronger shrinkage than shared effects.
        reg=np.full(len(self.w),8.);reg[:self.n+1]=1.;reg[0]=.1
        gram=x.T@x+np.diag(reg)
        mask=self.count>=3;mask[0]=True
        for _ in range(iterations):
            q=nxt@self.w
            target=r+GAMMA*np.where(done,0.,np.max(np.where(mask,q,-np.inf),axis=1))
            self.w=np.linalg.solve(gram,x.T@target)
        if not np.isfinite(self.w).all():raise RuntimeError("Nonfinite fitted Q")
    def state(self):
        return dict(n=self.n,w=self.w.tolist(),count=self.count.tolist(),rng=self.rng.bit_generator.state,
            memory=[[s.tolist(),a,r,ns.tolist(),done] for s,a,r,ns,done in self.memory])
    @classmethod
    def restore(cls,data):
        q=cls(data["n"]);q.w=np.asarray(data["w"],float);q.count=np.asarray(data["count"],int)
        q.rng.bit_generator.state=data["rng"]
        q.memory=[(np.asarray(s,float),a,r,np.asarray(ns,float),d) for s,a,r,ns,d in data["memory"]]
        return q
