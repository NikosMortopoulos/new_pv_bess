import unittest
from types import SimpleNamespace
import numpy as np
from run_exp6_native import counterfactual_budgets, solve_in_day


class TestCounterfactual(unittest.TestCase):
    def test_energy_budgets(self):
        ref=[0,-40,20,-60,80,0]
        self.assertEqual(counterfactual_budgets(ref,.25,.01,(2,4,-100,100)),
                         [(0,6,50.01),(0,2,10.01),(2,4,20.01)])

    def test_partial_buyback(self):
        # Empty battery, no PV: 100 kW commitment in last two slots.
        # Only half can be bought back; partial correction must be accepted.
        bat=SimpleNamespace(p_pcs_kw=100.,e_max_kwh=100.,soc_min=.05,soc_max=.95,
            eta_nom=.97,aux_kw=0.,self_discharge_per_day=0.,taper_margin_soc=.03,
            deg_eur_per_kwh_throughput=.02)
        grid=SimpleNamespace(allow_export=True,allow_import=False,export_cap_kw=100.,
            import_cap_kw=0.,loss_frac=0.)
        args=(bat,grid,.25,np.zeros(4),np.zeros(4),np.full(4,10.),
              5.,5.,0.,0.,0.,0,0.,np.array([0.,0.,100.,100.]),25.)
        ref={}
        solve_in_day(*args,imbalance_reward=False,minimize_imbalance=True,
                     midnight_value=0.,diagnostics=ref,enforce_import_feasibility=True)
        np.testing.assert_allclose(ref["planned_imbalance_kw"],[0,0,-100,-100],atol=1e-4)
        trade=(2,4,-50.,100.)
        budgets=counterfactual_budgets(ref["planned_imbalance_kw"],.25,.01,trade)
        out={}
        _,y=solve_in_day(*args,trade,imbalance_reward=False,
                         downside_weights=np.full((4,2),100.),
                         midnight_value=0.,imbalance_budgets=budgets,diagnostics=out,
                         enforce_import_feasibility=True)
        self.assertAlmostEqual(y,-50.,places=3)
        self.assertAlmostEqual(.25*np.abs(out["planned_imbalance_kw"]).sum(),25.,places=3)

if __name__=="__main__":
    unittest.main()
