"""Finite-horizon, action-conditioned fitted Q for Exp23 (NumPy only)."""
from itertools import product, combinations
import numpy as np

TAIL = .10626
LEVELS = ((.5,.75,1.),(.5,.75,1.),(.5,.75,None),(.05,TAIL,.15,.20))
BASE = (1.,1.,None,TAIL)
VECTORS = [BASE] + [v for v in product(*LEVELS) if v != BASE]
ACTIONS = [dict(name="teacher" if i==0 else f"p{i:03d}", up=v[0], down=v[1],
                dam=v[2], midnight=v[3]) for i,v in enumerate(VECTORS)]
PAIRS = list(combinations(range(4),2))
INDEX = np.array([[LEVELS[k].index(v[k]) for k in range(4)] for v in VECTORS])
# Numerical field features, centered at teacher. Unrestricted is the top budget level.
NUM = np.array([[(v[0]-1)*2,(v[1]-1)*2,
                 ((1. if v[2] is None else v[2])-1)*2,(v[3]-TAIL)/.1] for v in VECTORS])
STATIC = np.column_stack([NUM, NUM**2, *[NUM[:,i]*NUM[:,j] for i,j in PAIRS]])
SCALE = 100.

def candidates(count, rng, n):
    """Balanced exploration of non-teacher tuples, independent of realized prices."""
    if not 1 <= n < len(ACTIONS): raise ValueError("Invalid candidate count")
    ids = np.arange(1,len(ACTIONS))
    # Random tie-breaking, preferentially sample underrepresented full tuples.
    return [0]+ids[np.lexsort((rng.random(len(ids)),np.asarray(count)[ids]))[:n]].tolist()

class ParameterQ:
    """Shared action/state interaction model, finite-horizon backward fits.

    Observed rewards are baseline-valued SOC increments plus adverse cash.
    All horizons use pooled stationary transitions; h=1 has no bootstrap.
    Pair-difference observations reduce confounding by common state effects.
    """
    def __init__(self,n,margin_eur=10.,min_pair=2):
        self.n=int(n); self.margin=float(margin_eur); self.min_pair=int(min_pair)
        self.count=np.zeros(len(ACTIONS),int); self.weights=[]
    def features(self,s,ids=None):
        s=np.asarray(s,float)
        if s.shape!=(self.n,) or not np.isfinite(s).all(): raise ValueError("Invalid state")
        ids=np.arange(len(ACTIONS)) if ids is None else np.asarray(ids,int)
        x=np.r_[1.,s]
        return np.column_stack([np.tile(x,(len(ids),1)),STATIC[ids],
            (NUM[ids,:,None]*s[None,None,:]).reshape(len(ids),-1)])
    def supported(self):
        # Generalize to unvisited tuples only when all pairs of their field
        # levels have empirical support. Teacher is always permitted.
        ok=np.ones(len(ACTIONS),bool)
        for i,j in PAIRS:
            visits=np.zeros((len(LEVELS[i]),len(LEVELS[j])),int)
            np.add.at(visits,(INDEX[:,i],INDEX[:,j]),self.count)
            ok &= visits[INDEX[:,i],INDEX[:,j]]>=self.min_pair
        ok[0]=True
        return ok
    def values(self,s,h):
        if not 1<=h<=len(self.weights): raise ValueError("Unsupported horizon")
        return SCALE*(self.features(s)@self.weights[h-1])
    def act(self,s,h):
        q=self.values(s,h); a=int(np.argmax(np.where(self.supported(),q,-np.inf)))
        # A fixed conservative improvement margin, not a calibrated CI.
        return a if q[a]-q[0]>self.margin else 0
    def fit(self,records,max_h):
        if not records or max_h<1: raise ValueError("No learning data")
        self.count=np.bincount([r["action"] for r in records],minlength=len(ACTIONS))
        self.weights=[]
        for h in range(1,max_h+1):
            rows=[r for r in records if h==1 or r["next_state"] is not None]
            if not rows: raise ValueError("No nonterminal transitions")
            X=np.stack([self.features(r["state"],[r["action"]])[0] for r in rows])
            y=np.array([r["reward_eur"] for r in rows],float)
            if h>1:
                for i,r in enumerate(rows):
                    ns=r["next_state"]; y[i]+=self.values(ns,h-1)[self.act(ns,h-1)]
            y/=SCALE
            base={r["pair_id"]:i for i,r in enumerate(rows) if r["action"]==0}
            pairs=[(i,base[r["pair_id"]]) for i,r in enumerate(rows)
                   if r["action"]!=0 and r["pair_id"] in base]
            if pairs:
                a,b=np.array(pairs).T
                X=np.concatenate([X,2**.5*(X[a]-X[b])])
                y=np.r_[y,2**.5*(y[a]-y[b])]
            reg=np.full(X.shape[1],12.);reg[:self.n+1]=2.;reg[0]=.05
            w=np.linalg.solve(X.T@X+np.diag(reg),X.T@y)
            if not np.isfinite(w).all(): raise ValueError("Nonfinite fitted value")
            self.weights.append(w)
    def state(self):
        return dict(n=self.n,margin=self.margin,min_pair=self.min_pair,
                    count=self.count.tolist(),weights=[w.tolist() for w in self.weights])
    @classmethod
    def restore(cls,data):
        o=cls(data["n"],data["margin"],data["min_pair"])
        o.count=np.asarray(data["count"],int)
        o.weights=[np.asarray(w,float) for w in data["weights"]]
        return o
