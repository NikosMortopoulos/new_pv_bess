"""Pure NumPy checks, runnable without simulator or optimizer."""
import unittest
import numpy as np
from exp11_weights import TrackingWeights, excess_kwh, tracking_cost_eur


class WeightsTests(unittest.TestCase):
    def setUp(self):
        self.prices=np.array([[150.,-20.],[30.,60.],[90.,20.]])
        self.reference=np.array([90.,20.])

    def test_scenario_direction_and_units(self):
        rp,rn,s=TrackingWeights().weights(self.prices,self.reference)
        np.testing.assert_array_equal(s,[[60.,-40.],[-60.,40.],[0.,0.]])
        np.testing.assert_array_equal(rp,[[10.,50.],[70.,10.],[10.,10.]])
        np.testing.assert_array_equal(rn,[[70.,10.],[10.,50.],[10.,10.]])
        np.testing.assert_allclose(tracking_cost_eur([[5.,-5.],[-5.,5.],[0.,0.]],rp,rn),
                                   [[.05,.05],[.05,.05],[0.,0.]])
        np.testing.assert_allclose(tracking_cost_eur([[-5.,5.],[5.,-5.],[0.,0.]],rp,rn),
                                   [[.35,.25],[.35,.25],[0.,0.]])

    def test_mean_and_symmetric_ablations(self):
        p,n,s=TrackingWeights("mean",10.,2.).weights(self.prices+20.,self.reference)
        np.testing.assert_array_equal(s,np.full((3,2),20.))
        np.testing.assert_array_equal(p,np.full((3,2),10.))
        np.testing.assert_array_equal(n,np.full((3,2),50.))
        for mode,gamma in [("symmetric",1.),("scenario",0.),("mean",0.)]:
            a,b,_=TrackingWeights(mode,10.,gamma).weights(self.prices,self.reference)
            np.testing.assert_array_equal(a,np.full((3,2),10.))
            np.testing.assert_array_equal(b,a)

    def test_excess_and_invalid_inputs(self):
        np.testing.assert_array_equal(excess_kwh([-10.,-6.25,0.,6.25,12.25],6.25),
                                      [3.75,0.,0.,0.,6.])
        for arg in [("invalid",10.,1.),("mean",0.,1.),("scenario",10.,-1.),("mean",np.nan,1.)]:
            with self.assertRaises(ValueError): TrackingWeights(*arg)
        with self.assertRaises(ValueError): TrackingWeights().weights(self.prices,[np.nan,1.])
        with self.assertRaises(ValueError): TrackingWeights().weights(self.prices,[1.])


if __name__=="__main__":
    unittest.main()
