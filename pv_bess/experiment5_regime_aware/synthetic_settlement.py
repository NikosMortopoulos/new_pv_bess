"""Strictly adverse synthetic settlement (EUR/MWh), not native cash.

The empirical conditional imbalance-price distribution is DAM plus historical
training-only spreads mixed using causal regime probabilities. CVaR is the
weighted upper-tail mean of nonnegative adverse spreads, including atoms.
"""
from dataclasses import dataclass
import numpy as np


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
