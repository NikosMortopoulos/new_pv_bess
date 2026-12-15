"""Stage 1 continuation-value regressors. All consume the same rows.

Column zero is terminal SOC, all remaining columns are causal context.
Linear and spline models use a context-dependent SOC slope. Concave spline
uses globally nonpositive hinge coefficients, so is concave in SOC at
every fixed context. Tree/MLP models need no concavity assumption.
"""
from __future__ import annotations

import numpy as np
from scipy.optimize import lsq_linear
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.neural_network import MLPRegressor
from sklearn.compose import TransformedTargetRegressor
from sklearn.pipeline import make_pipeline

METHODS = ("linear","pwl","concave","hgb","mlp")
HINGES = np.array([.20,.35,.50,.65,.80])


class LinearSpline:
    def __init__(self, kind, alpha=10.):
        if kind not in ("linear","pwl","concave"):
            raise ValueError(kind)
        self.kind, self.alpha = kind,float(alpha)

    def design(self, X):
        X=np.asarray(X,float)
        s=X[:,0:1]
        z=self.scaler.transform(X[:,1:])
        blocks=[np.ones((len(X),1)),z,s,s*z]
        if self.kind!="linear":
            blocks.append(np.maximum(s-HINGES,0.))
        return np.hstack(blocks)

    def fit(self,X,y):
        self.scaler=StandardScaler().fit(X[:,1:])
        A=self.design(X)
        # Ridge regularization without penalizing the intercept.
        penalty=np.sqrt(self.alpha)*np.eye(A.shape[1])
        penalty[0,0]=0.
        if self.kind=="concave":
            upper=np.full(A.shape[1],np.inf)
            upper[-len(HINGES):]=0.
            fit=lsq_linear(np.vstack([A,penalty]),np.r_[y,np.zeros(A.shape[1])],
                           bounds=(-np.inf,upper),lsmr_tol="auto",max_iter=300)
            if not fit.success:
                raise RuntimeError(f"Concave regression: {fit.message}")
            self.coef=fit.x
        else:
            self.coef=np.linalg.lstsq(np.vstack([A,penalty]),
                         np.r_[y,np.zeros(A.shape[1])],rcond=None)[0]
        return self

    def predict(self,X):
        return self.design(X)@self.coef


def fit_one(name,X,y):
    if name in ("linear","pwl","concave"):
        model=LinearSpline(name)
    elif name=="hgb":
        model=HistGradientBoostingRegressor(max_iter=250,max_depth=4,
            learning_rate=.05,min_samples_leaf=40,l2_regularization=2.,
            early_stopping=False,random_state=0)
    elif name=="mlp":
        # No random validation split across temporally overlapping rows.
        model=TransformedTargetRegressor(
            regressor=make_pipeline(StandardScaler(),MLPRegressor(
                hidden_layer_sizes=(64,32),alpha=.01,learning_rate_init=.001,
                max_iter=300,early_stopping=False,random_state=0)),
            transformer=StandardScaler())
    else:
        raise ValueError(name)
    model.fit(X,y)
    return name,model


def value_curve(model,context,emin,emax,E, slope_limit=1.):
    """Sample all regressors on a common SOC grid; limit extreme slopes.

    The slope guard is in EUR/kWh; it is a fixed engineering regularizer,
    not a calibrated physical price bound. All model families get it.
    """
    soc=np.linspace(emin/E,emax/E,19)
    X=np.column_stack([soc,np.tile(context,(len(soc),1))])
    v=np.asarray(model.predict(X),float)
    if v.shape!=soc.shape or not np.isfinite(v).all():
        raise ValueError("Invalid fitted terminal values")
    energy=E*soc
    slopes=np.clip(np.diff(v)/np.diff(energy),-slope_limit,slope_limit)
    v=np.r_[0.,np.cumsum(slopes*np.diff(energy))]
    return energy,v
