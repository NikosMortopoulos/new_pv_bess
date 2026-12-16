"""Experiment 11: price-sensitive but bounded delivery tracking."""
from exp10_delivery import DeliveryAgent, solve_delivery_window
from exp11_weights import TrackingWeights


class AdaptiveDeliveryAgent(DeliveryAgent):
    def __init__(self,*args,tracking: TrackingWeights,**kwargs):
        self.tracking=tracking
        super().__init__(*args,**kwargs)

    def solve_window(self,*args,**kwargs):
        decision=kwargs.get("decision")
        if decision is not None:
            decision.update(tracking_mode=self.tracking.mode,rho0_eur_mwh=self.tracking.rho0,
                            tracking_gamma=self.tracking.gamma)
        return solve_delivery_window(*args,regularization=self.tracking,**kwargs)
