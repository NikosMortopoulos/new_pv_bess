"""Pure numpy value-curve calibration."""
from __future__ import annotations
import numpy as np
from decision_calibration import predict

def calibrated_curve(model, context, capacity, base, gain, low_shift=0., high_shift=0.):
    """Adjust two groups of marginal slopes (EUR/kWh), retaining all SOC knots.
    Blend relative values with teacher's linear curve; anchor at .5 SOC.
    Guard extreme extrapolated slopes, without imposing monotonicity/concavity.
    """
    soc=np.asarray(model["soc_knots"],float)
    energy=soc*capacity
    y=predict(model,context)
    if y.shape!=energy.shape or not np.isfinite(y).all() or capacity<=0 or np.any(np.diff(energy)<=0):
        raise ValueError("Invalid learned curve")
    slopes=np.diff(y)/np.diff(energy)
    mid=(soc[:-1]+soc[1:])/2
    slopes=np.clip(base+gain*(slopes-base)+np.where(mid<.5,low_shift,high_shift),-.5,.5)
    v=np.r_[0.,np.cumsum(slopes*np.diff(energy))]
    return energy,v-np.interp(.5*capacity,energy,v)


