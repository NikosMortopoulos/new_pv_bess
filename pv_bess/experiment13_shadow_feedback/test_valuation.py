import unittest
import numpy as np
from valuation import Plant, solve_path, validate_gradient

class ValuationTest(unittest.TestCase):
    def setUp(self):
        self.p=Plant()
        self.x=np.r_[np.full(8,50.),80.,80.]
        self.pv=np.full(8,60.)
        self.price=np.r_[np.full(4,50.),np.full(4,150.)]
    def solve(self,x):
        return solve_path(x,537.5,self.pv,self.price,self.price,self.p)
    def test_sensitivities(self):
        rows=validate_gradient(self.x,self.solve)
        self.assertTrue(all(r['passed'] for r in rows),rows)
    def test_gate_and_balance(self):
        v=self.solve(self.x)
        np.testing.assert_allclose(v['trade'][:4],0,atol=1e-7)
        np.testing.assert_allclose(v['trade'][4:],v['trade'][4],atol=1e-7)
        np.testing.assert_allclose(v['meter']-self.x[:8]-v['trade'],v['imbalance'])
        self.assertLessEqual(v['imbalance_cash']-v['tracking_penalty'],1e-7)
    def test_reserve_monotone(self):
        a=self.solve(self.x)
        b=self.solve(self.x+np.r_[np.zeros(8),10.,0.])
        self.assertLessEqual(b['Q'],a['Q']+1e-7)
    def test_initial_energy(self):
        a=self.solve(self.x)
        b=solve_path(self.x,537.55,self.pv,self.price,self.price,self.p)
        c=solve_path(self.x,537.45,self.pv,self.price,self.price,self.p)
        self.assertLessEqual((b['Q']-a['Q'])/.05,a['initial_energy_gradient']+1e-5)
        self.assertGreaterEqual((a['Q']-c['Q'])/.05,a['initial_energy_gradient']-1e-5)

if __name__=='__main__': unittest.main()
