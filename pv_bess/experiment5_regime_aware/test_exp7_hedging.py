import unittest
import numpy as np
from run_exp7_hedging import lower_cvar,candidates,ratios

class HedgeTests(unittest.TestCase):
    def test_tail(self):
        self.assertAlmostEqual(lower_cvar([-30,10,10,10,10],.2),-30)
        self.assertAlmostEqual(lower_cvar([-30,10,10,10,10],.3),-50/3)
    def test_backed_direction(self):
        np.testing.assert_allclose(candidates(100,-30,20),np.linspace(0,20,7))
        np.testing.assert_allclose(candidates(-100,-30,20),np.linspace(0,-30,7))
        np.testing.assert_allclose(candidates(0,-30,20),np.zeros(7))
    def test_no_silent_missing_or_clipping(self):
        r=ratios([50,0,10,110,np.nan],[400,0,0,400,400])
        self.assertAlmostEqual(r[0],.5)
        self.assertEqual(r[1],0.)
        self.assertTrue(np.isnan(r[2]))
        self.assertAlmostEqual(r[3],1.1)
        self.assertTrue(np.isnan(r[4]))

if __name__=="__main__":
    unittest.main()
