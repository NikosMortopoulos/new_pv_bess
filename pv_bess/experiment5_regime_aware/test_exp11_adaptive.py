"""Solver regressions for bounded asymmetric delivery tracking."""
import unittest
import numpy as np
from exp11_weights import TrackingWeights, excess_kwh
from test_exp10_delivery import cp, DeliveryTests as _DeliveryTests
if cp is not None:
    from exp10_delivery import solve_delivery_window,SLOT_EPS_KWH


@unittest.skipIf(cp is None or "HIGHS" not in cp.installed_solvers(),
                 "Requires original simulator and CVXPY/HiGHS")
class AdaptiveTests(unittest.TestCase):
    plant=_DeliveryTests.plant
    def solve(self,pvs,prices,id_price,position,trades,locked,tracking=TrackingWeights(),P=373.):
        bat,grid=self.plant(P)
        d={}
        q,y,status,economic=solve_delivery_window(bat,grid,.25,pvs,prices,id_price,500.,537.5,
            0.,0.,0.,30,.01,position,trades,locked_steps=locked,decision=d,
            regularization=tracking)
        self.assertTrue(d["delivery_stage_certified"],d)
        self.assertTrue(economic,d)
        self.assertLessEqual(d["delivery_extra_kwh"],3e-4)
        final=.25*d["imbalance_kw"]
        initial=d["delivery_phase1_error_kwh"]
        if locked:
            self.assertLessEqual(np.max(excess_kwh(final[:,:locked],SLOT_EPS_KWH)-
                                       excess_kwh(initial[:,:locked],SLOT_EPS_KWH)),3e-4)
        self.assertAlmostEqual(d["objective_residual_eur"],0.,places=6)
        self.assertGreaterEqual(d["tracking_cost_eur"],0.)
        self.assertAlmostEqual(d["tracking_cost_eur"],
                               d["tracking_cost_slot_eur"].sum()/len(pvs))
        return q,y,d

    def test_attractive_surplus_stays_inside_band(self):
        n=8
        _,_,d=self.solve(np.full((3,n),100.),np.full((3,n),300.),np.full(n,90.),
                         np.full(n,100.),[],n)
        err=.25*d["imbalance_kw"]
        self.assertGreater(err.sum(),0.1)
        self.assertLessEqual(np.abs(err).max(),SLOT_EPS_KWH+3e-4)
        self.assertLessEqual(d["delivery_final_kwh"],3e-4)

    def test_cannot_force_new_trade_through_inconsistent_scenarios(self):
        n=8
        pvs=np.repeat(np.array([[0.],[100.],[200.]]),n,axis=1)
        _,y,d=self.solve(pvs,np.full((3,n),-50.),np.full(n,150.),
                         np.full(n,100.),[(4,8,-373.,273.)],4,P=40.)
        self.assertAlmostEqual(y[0],0.,places=4)
        self.assertGreater(d["delivery_min_kwh"],0.)

    def test_gamma_zero_matches_symmetric_objective(self):
        n=4
        args=(np.full((3,n),100.),np.full((3,n),300.),np.full(n,90.),
              np.full(n,100.),[],n)
        _,_,d1=self.solve(*args,tracking=TrackingWeights("symmetric"))
        _,_,d2=self.solve(*args,tracking=TrackingWeights("scenario",10.,0.))
        self.assertAlmostEqual(d1["objective_eur"],d2["objective_eur"],places=5)


# Keep imported simulator test class from being discovered twice.
del _DeliveryTests
