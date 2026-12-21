"""Causal directional imbalance downside penalties, EUR/MWh.

Positive imbalance loses money when price is negative; negative imbalance
loses money when price is positive.  This module never credits gains.
"""
import numpy as np


def downside_statistics(dam, probabilities, regime_spreads):
    """Mixture over historical within-regime price spreads, shifted by visible DAM.

    Regime probabilities must be produced only from available forecasts.
    Spread samples must be from the purged training split, not evaluation.
    This is an empirical conditional-price proxy, not a calibrated price CDF.
    """
    dam=np.asarray(dam,float); p=np.asarray(probabilities,float)
    if (dam.ndim!=1 or p.shape!=(len(dam),len(regime_spreads))
        or not np.isfinite(dam).all() or not np.isfinite(p).all()
        or np.any(p<0) or not np.allclose(p.sum(axis=1),1.,atol=1e-6)):
        raise ValueError("Invalid visible price or regime probabilities")
    p=p/p.sum(axis=1,keepdims=True)
    stats=np.zeros((len(dam),4))
    for j,sample in enumerate(regime_spreads):
        x=np.sort(np.asarray(sample,float))
        if x.ndim!=1 or not len(x) or not np.isfinite(x).all():
            raise ValueError("Missing or nonfinite training spread sample")
        # For a price equal to zero there is no settlement loss.
        below=np.searchsorted(x,-dam,side="left")
        above=np.searchsorted(x,-dam,side="right")
        cum=np.r_[0.,np.cumsum(x)]
        n=len(x)
        prob_long=below/n
        prob_short=(n-above)/n
        loss_long=np.maximum(-(cum[below]+below*dam)/n,0.)
        loss_short=np.maximum((cum[-1]-cum[above]+(n-above)*dam)/n,0.)
        stats+=p[:,j,None]*np.column_stack([prob_long,prob_short,loss_long,loss_short])
    return stats


def directional_penalties(stats, base, probability_weight, severity_weight):
    """Return (positive, negative) imbalance penalties, each strictly positive."""
    x=np.asarray(stats,float)
    if (x.ndim!=2 or x.shape[1]!=4 or not np.isfinite(x).all()
        or np.any(x<0) or np.any(x[:,:2]>1.+1e-6)
        or not np.isfinite([base,probability_weight,severity_weight]).all()
        or base<=0 or probability_weight<0 or severity_weight<0):
        raise ValueError("Invalid downside statistics or nonpositive base penalty")
    return base+probability_weight*x[:,:2]+severity_weight*x[:,2:]


def fit_training_spreads(fs, train, start):
    """Reconstruct exactly the classifier's training-only unique-date regimes."""
    from run_mpc_horizons import lookahead_matrix, GATE_STEP
    from run_stage3_skill import label_si
    X,ix=lookahead_matrix(fs,train,start,GATE_STEP)
    unique=np.unique(ix,return_index=True)[1]
    si=np.asarray(fs.SI[ix],float)[unique]
    spread=(np.asarray(fs.imb[ix],float)-X[:,fs.feat_names.index("dam_t")])[unique]
    thresholds=np.quantile(si[np.isfinite(si)],[1/3,2/3])
    labels=label_si(si,thresholds)
    samples=[spread[(labels==r)&np.isfinite(spread)] for r in range(3)]
    if not all(len(s) for s in samples):
        raise ValueError("Missing training spread regime")
    return samples
