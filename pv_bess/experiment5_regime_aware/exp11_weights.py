"""Price-sensitive tracking costs. All prices EUR/MWh; errors kWh."""
from dataclasses import dataclass
import numpy as np


@dataclass(frozen=True)
class TrackingWeights:
    mode: str = "scenario"
    rho0: float = 10.
    gamma: float = 1.

    def __post_init__(self):
        if self.mode not in ("symmetric", "mean", "scenario"):
            raise ValueError("Invalid weight mode")
        if not np.isfinite(self.rho0) or self.rho0 <= 0:
            raise ValueError("rho0 must be finite and positive")
        if not np.isfinite(self.gamma) or self.gamma < 0:
            raise ValueError("gamma must be finite and nonnegative")

    def weights(self, prices, id_price):
        prices, id_price = np.asarray(prices, float), np.asarray(id_price, float)
        if prices.ndim != 2 or not prices.size or id_price.shape != (prices.shape[1],):
            raise ValueError("Invalid price shapes")
        if not np.isfinite(prices).all() or not np.isfinite(id_price).all():
            raise ValueError("Nonfinite prices")
        spread = prices - id_price
        if self.mode == "mean":
            spread = np.broadcast_to(spread.mean(axis=0), prices.shape).copy()
        if self.mode == "symmetric":
            spread = np.zeros_like(spread)
        positive = self.rho0 + self.gamma * np.maximum(-spread, 0)
        negative = self.rho0 + self.gamma * np.maximum(spread, 0)
        if not np.isfinite(positive).all() or not np.isfinite(negative).all():
            raise ValueError("Nonfinite weights")
        return positive, negative, spread


def excess_kwh(errors, band):
    return np.maximum(np.abs(errors) - band, 0.)


def tracking_cost_eur(errors, positive, negative):
    errors = np.asarray(errors, float)
    return (positive * np.maximum(errors, 0.) +
            negative * np.maximum(-errors, 0.)) / 1000.
