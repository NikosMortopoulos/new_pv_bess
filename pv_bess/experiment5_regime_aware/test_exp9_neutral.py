import unittest
import numpy as np
from run_exp8_joint import solve_risk_window,S
from run_exp9_neutral import settlement_terms,CONFIGS,TEACHER
from pv_bess_gym.models.battery import BatteryConfig
from pv_bess_gym.models.grid import GridConfig

class NeutralTests(unittest.TestCase):
    def test_isolated_stages(self):
        self.assertEqual(CONFIGS["9A_point"],("point",False,False,False))
        self.assertEqual(CONFIGS["9B_scenario"],("historical",False,False,False))
        self.assertEqual(CONFIGS["9C_backed"],("historical",True,False,False))
        self.assertEqual(CONFIGS[TEACHER],("historical",True,True,False))
        self.assertEqual(CONFIGS["9E_hgb"],("historical",True,True,True))
    def test_chance_switch_and_point_equivalence(self):
        bat=BatteryConfig(e_max_kwh=100,p_pcs_kw=100,aux_kw=0,self_discharge_per_day=0)
        grid=GridConfig(export_cap_kw=100,import_cap_kw=100,loss_frac=0)
        def solve(n,backed):
            q,ys,_=solve_risk_window(bat,grid,.25,np.zeros((n,4)),np.ones((n,4))*100,
                np.ones(4)*500,5.,5.,0.,0.,0.,0,0.,np.zeros(4),[(0,4,0.,100.)],
                0.,enforce_delivery=backed)
            return ys[0]
        self.assertAlmostEqual(solve(1,False),100.,places=3)
        self.assertAlmostEqual(solve(S,False),100.,places=3)
        self.assertLessEqual(solve(S,True),25.001)
    def test_point_cannot_claim_chance_constraint(self):
        with self.assertRaises(ValueError):
            solve_risk_window(BatteryConfig(),GridConfig(),.25,np.zeros((1,4)),np.ones((1,4)),
                np.ones(4),500.,500.,0.,0.,0.,0,0.,np.zeros(4),[],0.)
    def test_exact_signed_settlement(self):
        info=dict(price_dam_eur_mwh=100,price_id_eur_mwh=140,price_imb_eur_mwh=300,
                  dam_position_kw=200,id_adjustment_kw=-80,act_up_kw=30,act_down_kw=10,metered_kw=140)
        r=settlement_terms(info,1.)
        self.assertAlmostEqual(r["physical_energy_eur"],36.)
        self.assertAlmostEqual(r["da_spread_eur"],-40.)
        self.assertAlmostEqual(r["id_spread_eur"],12.8)
        self.assertAlmostEqual(sum(r[k] for k in ("physical_energy_eur","da_spread_eur","id_spread_eur")),8.8)
        self.assertEqual(r["id_buy_kwh"],80.)
        self.assertEqual(r["absolute_imbalance_kwh"],0.)

if __name__=="__main__":
    unittest.main()
