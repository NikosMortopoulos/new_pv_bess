"""Finite residual actions and offline fitted Q iteration at SIDC gates."""
from __future__ import annotations

import numpy as np
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler

ACTIONS_KW = np.array([0., -60., -30., 30., 60.])
FEATURES = (
    "soc", "day_in_block", "gate_sin", "gate_cos", "remaining_slots",
    "cap_up_kw", "cap_down_kw", "activation_kw", "baseline_y_kw",
    "target_pv_mean_kw", "target_position_mean_kw", "target_id_mean",
    "target_dam_mean", "pv_horizon_kwh", "position_horizon_kwh",
    "id_horizon_mean", "id_horizon_min", "id_horizon_max",
    "id_future_mean", "baseline_terminal_kwh", "baseline_throughput_kwh",
    "baseline_locked_imbalance_kwh", "baseline_future_imbalance_kwh",
    "trade_lower_kw", "trade_upper_kw",
)


def features(params, diagnostics, *, gate, day_in_block, capacity, dam):
    """Only inputs to the existing online solver, no realized future labels.

    ID reference retains the simulator's Combined-60 information assumption.
    In particular, do not add expected imbalance settlement or actual price.
    """
    lo, hi, lower, upper = params["trade"]
    pv, pos, idp = (np.asarray(params[key], float) for key in ("pv", "position", "id_price"))
    r = np.asarray(diagnostics["planned_imbalance_kw"], float)
    dt = float(params["dt"])
    future = idp[hi:]
    z = np.array([
        params["e0"]/capacity, day_in_block, np.sin(2*np.pi*gate/96),
        np.cos(2*np.pi*gate/96), (2-day_in_block)*96-gate,
        params["cu"], params["cd"], params["activation_now"], diagnostics["baseline_y_kw"],
        pv[lo:hi].mean(), pos[lo:hi].mean(), idp[lo:hi].mean(),
        np.asarray(dam)[lo:hi].mean(), dt*pv.sum(), dt*pos.sum(),
        idp.mean(), idp.min(), idp.max(), future.mean() if len(future) else idp[-1],
        diagnostics["terminal_energy_kwh"], diagnostics["planned_ac_throughput_kwh"],
        dt*np.abs(r[:lo]).sum(), dt*np.abs(r[hi:]).sum(), lower, upper,
    ], dtype=float)
    if z.shape != (len(FEATURES),) or not np.isfinite(z).all():
        raise ValueError("Invalid online residual features")
    return z


def select(q, margin):
    """Zero residual unless a supported alternative beats the zero action."""
    q = np.asarray(q, float)
    best = np.argmax(q, axis=-1)
    gain = np.take_along_axis(q, np.expand_dims(best, -1), axis=-1)[..., 0]-q[..., 0]
    return np.where(gain > margin, best, 0)


class FittedQ:
    """Batch RL using bootstrapped gate-to-gate returns; no gradient through MILP."""

    def __init__(self, *, margin=1., gamma=1., rounds=20, min_leaf=8,
                 min_action_samples=20, trees=64, seed=0):
        self.margin, self.gamma, self.rounds = float(margin), float(gamma), int(rounds)
        self.min_leaf, self.min_action_samples = int(min_leaf), int(min_action_samples)
        self.trees, self.seed = int(trees), int(seed)
        if (not np.isfinite([self.gamma,self.margin]).all() or not 0 <= self.gamma <= 1
            or self.margin < 0 or min(self.rounds,self.min_leaf,self.min_action_samples,self.trees)<1):
            raise ValueError("Invalid FQI settings")
        self.models = []
        self.counts = None

    def q(self, x):
        x = np.asarray(x, float)
        single = x.ndim == 1
        x = np.atleast_2d(x)
        if x.shape[1] != len(FEATURES) or not np.isfinite(x).all():
            raise ValueError("Bad FQI state")
        out = np.column_stack([m.predict(x) if m is not None else
                               np.full(len(x), -np.inf) for m in self.models])
        # Do not bootstrap an action far outside its observed state support.
        # Compare its nearest sample with the local pooled five-neighbor radius.
        z=self.scaler.transform(x)
        radius=self.pooled.kneighbors(z,return_distance=True)[0][:,-1]
        for j,nn in enumerate(self.neighbors):
            if j and nn is not None:
                distance=nn.kneighbors(z,return_distance=True)[0][:,0]
                out[distance>3.*radius+1e-8,j]=-np.inf
        return out[0] if single else out

    def act(self, x):
        return int(select(self.q(x), self.margin))

    def fit(self, x, a, r, nx, done):
        x, nx = np.asarray(x,float), np.asarray(nx,float)
        a, r, done = np.asarray(a,int), np.asarray(r,float), np.asarray(done,bool)
        if (x.ndim!=2 or x.shape!=nx.shape or x.shape[1]!=len(FEATURES)
            or len(x)!=len(a) or len(a)!=len(r) or len(r)!=len(done)
            or not np.isfinite(x).all() or not np.isfinite(nx).all() or not np.isfinite(r).all()
            or np.any(a<0) or np.any(a>=len(ACTIONS_KW))):
            raise ValueError("Invalid replay data")
        self.counts = np.bincount(a,minlength=len(ACTIONS_KW))
        if self.counts[0]<self.min_action_samples:
            raise ValueError("Insufficient zero-residual samples")
        self.scaler=StandardScaler().fit(x)
        z=self.scaler.transform(x)
        self.pooled=NearestNeighbors(n_neighbors=min(5,len(x))).fit(z)
        self.neighbors=[NearestNeighbors(n_neighbors=1).fit(z[a==j])
                        if count>=self.min_action_samples else None
                        for j,count in enumerate(self.counts)]
        target = r.copy()
        self.history = []
        for iteration in range(self.rounds):
            models = []
            for j,count in enumerate(self.counts):
                if count<self.min_action_samples:
                    models.append(None)
                    continue
                mask=a==j
                model=ExtraTreesRegressor(n_estimators=self.trees, min_samples_leaf=self.min_leaf,
                    max_features=.8, random_state=self.seed+iteration*101+j, n_jobs=-1)
                model.fit(x[mask],target[mask])
                models.append(model)
            self.models=models
            q_next=self.q(nx)
            action=select(q_next,self.margin)
            next_value=q_next[np.arange(len(nx)),action]
            new_target=r+self.gamma*np.where(done,0.,next_value)
            self.history.append(float(np.mean(np.abs(new_target-target))))
            target=new_target
        return self


def training_arrays(frame):
    x=frame[["s_"+k for k in FEATURES]].to_numpy(float)
    nx=frame[["next_"+k for k in FEATURES]].to_numpy(float)
    return (x,frame.action_index.to_numpy(int),frame.reward_eur.to_numpy(float),
            nx,frame.done.to_numpy(bool))
