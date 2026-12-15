import unittest
import numpy as np
from run_exp8_joint import eligible_blocks,scenario_window,solve_risk_window,S
from pv_bess_gym.models.battery import BatteryConfig
from pv_bess_gym.models.grid import GridConfig

class JointTests(unittest.TestCase):
    def test_gate_and_future(self):
        self.assertEqual(eligible_blocks(0,16,96,4,4,True,False),[(0,4,8)])
        self.assertEqual(eligible_blocks(0,16,96,4,4,True,True),[(0,4,8),(4,8,12),(8,12,16)])
        self.assertEqual(eligible_blocks(2,16,96,4,4,False,True),[(4,8,12),(8,12,16)])
        self.assertEqual(eligible_blocks(92,96,96,4,4,True,True),[])
    def test_price_center_and_current_pv(self):
        lib=[]
        for k in range(9):
            r={x:np.ones(8)*10 for x in ("da","short","fallback","pv","dam")}
            r.update(day=k,spread=np.ones(8)*k)
            lib.append(r)
        p,s=scenario_window(lib,np.ones(4)*10,np.ones(4)*10,np.ones(4)*80,0,False,2,373)
        np.testing.assert_allclose(s.mean(axis=0),80)
        np.testing.assert_allclose(p[:,0],10)
    def test_optional_trade_with_no_supported_delivery(self):
        # No PV, empty battery, no base discharge. A positive trade is
        # attractive but the chance constraint limits it to tolerance.
        b=BatteryConfig(e_max_kwh=100,p_pcs_kw=100,aux_kw=0,self_discharge_per_day=0)
        g=GridConfig(export_cap_kw=100,import_cap_kw=100,loss_frac=0)
        p=np.zeros((S,4)); prices=np.ones((S,4))*100
        q,ys,_=solve_risk_window(b,g,.25,p,prices,np.ones(4)*500,
            5.,5.,0.,0.,0.,0,0.,np.zeros(4),[(0,4,0.,100.)],.25)
        self.assertLessEqual(ys[0],25.001)
        self.assertTrue(np.isfinite(q).all())

if __name__=="__main__":
    unittest.main()
