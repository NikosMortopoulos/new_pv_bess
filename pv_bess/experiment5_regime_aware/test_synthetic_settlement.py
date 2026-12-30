"""Unit and actual optimizer tests for the Experiment 19 settlement."""
import importlib.util
import unittest
import numpy as np
from synthetic_settlement import SyntheticPolicy, fixed_delivery_trade_audit


class SyntheticTests(unittest.TestCase):
    def test_exact_weighted_tail_with_atom(self):
        policy=SyntheticPolicy((np.array([-100.,100.]),np.array([0.])),5.,1.,.5,.75)
        stats,penalty,tail=policy.evaluate([10.],[10.],[[.4,.6]])
        # 20% each extreme, 80% of 25% tail at loss 100.
        np.testing.assert_allclose(stats,[[.2,.2,20.,20.]])
        np.testing.assert_allclose(tail,[[80.,80.]])
        np.testing.assert_allclose(penalty,[[65.,65.]])

    def test_strict_at_negative_and_positive_prices(self):
        id_price=np.array([-100.,0.,100.])
        policy=SyntheticPolicy((np.array([-200.,400.]),),5.)
        _,p,_=policy.evaluate([0.,0.,0.],id_price,np.ones((3,1)))
        np.testing.assert_allclose(p,5.)
        for k,price in enumerate(id_price):
            for d in (-100.,-10.,10.,100.):
                residual=-d
                imbalance=price*residual-p[k,0]*max(residual,0)-p[k,1]*max(-residual,0)
                self.assertLess(price*d+imbalance,0.)

    def test_reference_spread_not_absolute_price(self):
        policy=SyntheticPolicy((np.array([0.]),),5.,1.,0.)
        stats,p,_=policy.evaluate([100.],[150.],[[1.]])
        np.testing.assert_allclose(stats,[[1.,0.,50.,0.]])
        np.testing.assert_allclose(p,[[55.,5.]])

    def test_fixed_delivery_audit(self):
        audit=fixed_delivery_trade_audit([-20.,-20.],20.,.25,[100.,100.],[20.,20.])
        self.assertAlmostEqual(audit["fixed_delivery_added_imbalance_kwh"],10.)
        self.assertAlmostEqual(audit["forecast_settlement_trade_delta_eur"],.8)
        correction=fixed_delivery_trade_audit([0.],20.,.25,[100.],[20.])
        self.assertEqual(correction["fixed_delivery_added_imbalance_kwh"],0.)

    @unittest.skipUnless(importlib.util.find_spec("cvxpy"),"Requires project CVXPY/HiGHS")
    def test_native_mpc_rejects_virtual_short_and_long(self):
        from test_exp6_native import plant
        from run_exp6_native import solve_in_day
        b,g=plant()
        for id_price,forecast,expected in [(100.,20.,20.),(-100.,-20.,-20.)]:
            def run(synthetic,position=49.5):
                return solve_in_day(b,g,.25,np.array([50.]),np.array([forecast]),
                    np.array([id_price]),100.,100.,0.,0.,0.,0,.1,np.array([position]),25.,
                    trade=(0,1,-50.,50.),midnight_value=0.,current_tracking_interval=(0.,0.),
                    imbalance_reward=not synthetic,
                    downside_weights=np.array([[5.,5.]]) if synthetic else None,
                    synthetic_settlement=synthetic)[1]
            self.assertGreater(run(False)*expected,0.)
            self.assertAlmostEqual(run(True),0.,places=3)
            self.assertAlmostEqual(run(True,position=20.),29.5,places=3)


if __name__=="__main__":
    unittest.main()
