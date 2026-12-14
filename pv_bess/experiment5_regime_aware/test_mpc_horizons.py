import unittest
import numpy as np
from run_mpc_horizons import reachable_bands, dispatch_window, signal

class HorizonTests(unittest.TestCase):
    def setUp(self):
        self.p=dict(dt=.25,eta=1.,sd=1.,P=100.,cap_exp=100.,cap_imp=100.,
                    loss=0.,e_min=0.,e_max=100.,buffer=0.,sustain_h=.5)
    def test_backward_reachability(self):
        b=reachable_bands(self.p,4,50.,0.,0.)
        np.testing.assert_allclose(b,[[0,100],[0,100],[0,100],[25,75],[50,50]])
    def test_reserve_limits_reachability(self):
        b=reachable_bands(self.p,4,50.,20.,20.)
        np.testing.assert_allclose(b[-2],[30.,70.])
    def test_terminal_value_changes_dispatch(self):
        low=dispatch_window(self.p,[0.],[40.],50.,(0.,100.),0.,0.,0.)
        high=dispatch_window(self.p,[0.],[40.],50.,(0.,100.),.10,0.,0.)
        self.assertAlmostEqual(low[1][-1],25.)
        self.assertAlmostEqual(high[1][-1],75.)
    def test_terminal_band_and_replay(self):
        m,e,throughput,q=dispatch_window(self.p,[0.,0.],[100.,100.],50.,(40.,60.),0.,0.,0.)
        self.assertAlmostEqual(e[-1],40.)
        self.assertAlmostEqual(e[-1],50.-.25*q.sum())
    def test_decay_and_DAM_fallback(self):
        dam=np.full(40,100.)
        spread=np.full(32,40.)
        flat=signal(dam,spread,"D",True)
        decay=signal(dam,spread,"E",True)
        np.testing.assert_allclose(flat[:32],130.)
        np.testing.assert_allclose(decay[32:],100.)
        self.assertAlmostEqual(decay[0],130.)
        self.assertLess(decay[31],decay[1])
        np.testing.assert_allclose(signal(dam,spread,"E",False),dam)

if __name__=="__main__":
    unittest.main()
