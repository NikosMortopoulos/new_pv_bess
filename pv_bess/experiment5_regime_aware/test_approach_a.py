import unittest
import numpy as np
from run_approach_a import blend, interval_average, dispatch

class BlendTests(unittest.TestCase):
    def test_blend_endpoints(self):
        d=np.array([40.,100.]); f=np.array([20.,160.])
        np.testing.assert_allclose(blend(d,f,0),d)
        np.testing.assert_allclose(blend(d,f,1),f)
        np.testing.assert_allclose(blend(d,f,.5),[30.,130.])

    def test_settlement_clock(self):
        np.testing.assert_allclose(interval_average([10.,30.,50.,90.],[2,2,2,2]),[20.,20.,70.,70.])
        with self.assertRaises(ValueError):
            interval_average([10.],[2])

    def setUp(self):
        self.p=dict(dt=.25,eta=.97,sd=1.,P=100.,cap_exp=100.,cap_imp=100.,
                    loss=.01,e_min=0.,e_max=100.,buffer=0.,sustain_h=.5)

    def test_no_fake_negative_price_cycle(self):
        meter,e,throughput,q=dispatch(self.p,[0.],[-100.],100.,100.,0.,0.)
        np.testing.assert_allclose(meter,0.,atol=1e-5)
        np.testing.assert_allclose(e,100.,atol=1e-5)
        self.assertAlmostEqual(throughput,0.,places=5)

    def test_arbitrage_equal_terminal_energy(self):
        meter,e,throughput,q=dispatch(self.p,[0.,0.],[-100.,200.],0.,0.,0.,0.)
        self.assertLess(q[0],0.)
        self.assertGreater(q[1],0.)
        self.assertAlmostEqual(e[-1],0.,places=5)
        self.assertGreater(throughput,0.)

    def test_reserve_pcc_headroom(self):
        meter,e,throughput,q=dispatch(self.p,[100.],[100.],50.,50.,20.,0.)
        self.assertLessEqual(meter[0],.99*80.+1e-5)

if __name__=="__main__":
    unittest.main()
