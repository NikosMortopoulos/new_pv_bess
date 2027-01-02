"""RT feasibility projection, synthetic settlement and risk statistics.
Original functions extracted from rt_tracking, synthetic_settlement, imbalance_downside.
"""
from __future__ import annotations
from math import isfinite
from dataclasses import dataclass
import numpy as np

def clip(x, lo, hi):
    return min(max(float(x), float(lo)), float(hi))


def meter_kw(pv, base, activation, grid):
    export = grid.export_cap_kw if grid.allow_export else 0.
    imp = grid.import_cap_kw if grid.allow_import else 0.
    net = clip(pv + base + activation, -imp, export)
    return net * (1.-grid.loss_frac if net >= 0. else 1.+grid.loss_frac)


def reserve_feasible_interval(dis, ch, activation, rating, cu, cd, action_lo, action_hi):
    """Physical interval first, then committed reserve headroom.

    If headroom and physical restrictions conflict, choose the physical
    endpoint with minimum headroom violation and explicitly flag the conflict.
    This does not claim that both obligations can be satisfied.
    """
    physical_lo = max(-ch-activation, -rating, action_lo)
    physical_hi = min(dis-activation, rating, action_hi)
    if physical_lo > physical_hi:
        raise RuntimeError("No physically feasible real-time action")
    reserve_lo, reserve_hi = -rating+cd, rating-cu
    lo, hi = max(physical_lo,reserve_lo), min(physical_hi,reserve_hi)
    if lo <= hi:
        return lo, hi, False
    q = physical_hi if physical_hi < reserve_lo else physical_lo
    return q, q, True


def minimum_imbalance_interval(pv, activation, scheduled, safe_lo, safe_hi, grid):
    """All base powers minimizing absolute current-slot imbalance.

    The native meter is monotone, piecewise linear and clipped at the PCC.
    Its reachable interval is therefore exactly the meter at both endpoints.
    Clip the settlement target to that interval and invert the meter. At a
    saturated endpoint there can be multiple optimal actions; retain that
    interval rather than overriding the economic tie-break unnecessarily.
    """
    if not all(isfinite(x) for x in (pv,activation,scheduled,safe_lo,safe_hi,grid.loss_frac)):
        raise ValueError("Nonfinite tracking inputs")
    if safe_lo > safe_hi or not 0 <= grid.loss_frac < 1:
        raise ValueError("Invalid tracking interval or loss")
    target=scheduled+activation
    mlo=meter_kw(pv,safe_lo,activation,grid)
    mhi=meter_kw(pv,safe_hi,activation,grid)
    closest=clip(target,mlo,mhi)
    # A fully saturated interval has constant settled power.
    if abs(mhi-mlo)<1e-10:
        return safe_lo,safe_hi,abs(closest-target)
    export=grid.export_cap_kw if grid.allow_export else 0.
    imp=grid.import_cap_kw if grid.allow_import else 0.
    inverse=closest/(1.-grid.loss_frac if closest>=0 else 1.+grid.loss_frac)-pv-activation
    q=clip(inverse,safe_lo,safe_hi)
    export_meter=export*(1.-grid.loss_frac)
    import_meter=-imp*(1.+grid.loss_frac)
    if abs(closest-export_meter)<1e-8:
        lo,hi=q,safe_hi
    elif abs(closest-import_meter)<1e-8:
        lo,hi=safe_lo,q
    else:
        lo=hi=q
    return lo,hi,abs(closest-target)

@dataclass(frozen=True)
class SyntheticPolicy:
    spreads: tuple
    epsilon: float = 5.
    alpha: float = 0.
    beta: float = 0.
    confidence: float = .95

    def __post_init__(self):
        if (not np.isfinite([self.epsilon, self.alpha, self.beta, self.confidence]).all()
                or self.epsilon <= 0 or min(self.alpha, self.beta) < 0
                or not 0 < self.confidence < 1):
            raise ValueError("Invalid synthetic settlement policy")
        samples = [np.asarray(s, float) for s in self.spreads]
        if not samples or any(s.ndim != 1 or len(s) == 0 or not np.isfinite(s).all() for s in samples):
            raise ValueError("Invalid training spread samples")
        values = np.concatenate(samples)
        ids = np.repeat(np.arange(len(samples)), [len(s) for s in samples])
        order = np.argsort(values)
        object.__setattr__(self, "_values", values[order])
        object.__setattr__(self, "_ids", ids[order])
        object.__setattr__(self, "_counts", np.array([len(s) for s in samples]))

    def evaluate(self, dam, id_price, probabilities):
        dam = np.asarray(dam, float)
        id_price = np.asarray(id_price, float)
        p = np.asarray(probabilities, float)
        n = len(dam)
        if (dam.shape != (n,) or id_price.shape != (n,)
                or p.shape != (n, len(self._counts))
                or not all(np.isfinite(v).all() for v in (dam, id_price, p))
                or np.any(p < 0) or not np.allclose(p.sum(axis=1), 1., atol=1e-6)):
            raise ValueError("Invalid causal price inputs")
        p = p / p.sum(axis=1, keepdims=True)
        weights = (p / self._counts)[:, self._ids]
        signed = dam[:, None] + self._values - id_price[:, None]
        long_loss = np.maximum(-signed, 0.)
        short_loss = np.maximum(signed, 0.)
        prob = np.column_stack(((weights * (long_loss > 0)).sum(1),
                                (weights * (short_loss > 0)).sum(1)))
        mean = np.column_stack(((weights * long_loss).sum(1),
                                (weights * short_loss).sum(1)))
        mass = 1. - self.confidence

        def tail(loss, w):
            prior = np.cumsum(w, axis=1) - w
            take = np.minimum(w, np.maximum(mass - prior, 0.))
            return (take * loss).sum(1) / mass

        cvar = np.column_stack((tail(long_loss, weights),
                                tail(short_loss[:, ::-1], weights[:, ::-1])))
        premium = self.epsilon + self.alpha * mean + self.beta * cvar
        # Columns: surplus credit discount, shortfall charge premium.
        if not np.isfinite(premium).all() or np.any(premium < self.epsilon):
            raise RuntimeError("Synthetic price dominance failed")
        return np.column_stack((prob, mean)), premium, cvar


def fixed_delivery_trade_audit(residual_kw, adjustment_kw, dt_h, id_price, forecast_price):
    """Compare with/without trade at identical optimized physical delivery.

    Positive extra absolute imbalance is a diagnostic of unsupported volume,
    not proof of intent. Forecast settlement delta ignores transaction costs
    and is based on the controller's single expected price, not realized P&L.
    """
    r = np.asarray(residual_kw, float)
    no_trade = r + adjustment_kw
    extra = np.maximum(np.abs(r) - np.abs(no_trade), 0.)
    return dict(fixed_delivery_added_imbalance_kwh=float(dt_h * extra.sum()),
                fixed_delivery_no_trade_imbalance_kwh=float(dt_h * np.abs(no_trade).sum()),
                forecast_settlement_trade_delta_eur=float(dt_h / 1000. * adjustment_kw *
                    np.sum(np.asarray(id_price) - np.asarray(forecast_price))))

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
    # Lazy import: forecasting imports this module during initialization.
    from .forecasting import lookahead_matrix, GATE_STEP, label_si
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
