"""Small deterministic solver regressions; requires original simulator + HiGHS."""
import unittest
from types import SimpleNamespace
import numpy as np

try:
    import cvxpy as cp
    from exp10_delivery import solve_delivery_window,SLOT_EPS_KWH
except ModuleNotFoundError as exc:
    # Do not silently skip a broken production import; only missing external
    # dependencies in an environment without the simulator/solver.
    if exc.name not in ("cvxpy","pv_bess_gym","highspy","gymnasium"):
        raise
    cp=None


@unittest.skipIf(cp is None or "HIGHS" not in cp.installed_solvers(),"Requires original simulator and CVXPY/HiGHS")
class DeliveryTests(unittest.TestCase):
    def plant(self,P=373.):
        bat=SimpleNamespace(p_pcs_kw=P,e_max_kwh=1075.,soc_min=.05,soc_max=.95,
            eta_nom=.97,aux_kw=2.,self_discharge_per_day=.001,taper_margin_soc=.03,
            deg_eur_per_kwh_throughput=0.)
        grid=SimpleNamespace(export_cap_kw=373.,import_cap_kw=373.,
                             allow_export=True,allow_import=True,loss_frac=.01)
        return bat,grid

    def solve(self,pvs,prices,id_price,position,trades,locked,e0=500.,P=373.,cu=0.,cd=0.):
        bat,grid=self.plant(P)
        d={}
        q,y,status,economic=solve_delivery_window(bat,grid,.25,pvs,prices,id_price,e0,537.5,
            cu,cd,0.,30,.01,position,trades,locked_steps=locked,decision=d)
        self.assertTrue(d["delivery_stage_certified"],d)
        self.assertTrue(economic,d)
        self.assertLessEqual(d["delivery_extra_kwh"],3e-4)
        self.assertLessEqual(d["delivery_locked_final_kwh"],d["delivery_locked_initial_kwh"]+locked*3e-4)
        return q,y,d

    def test_committed_161_kwh_sale_cannot_be_abandoned(self):
        # Regression inspired by the uploaded 01:30 gate: previously accepted
        # sale, zero PV, economically attractive shortfall, feasible energy.
        n=8
        pos=np.r_[np.zeros(2),np.full(4,161.353882),np.zeros(2)]
        _,_,d=self.solve(np.zeros((3,n)),np.full((3,n),-50.),np.full(n,95.84),pos,
                         [],locked=6,e0=438.25,cu=186.5,cd=186.5)
        self.assertLess(np.abs(d["imbalance_kw"][:,2:6]).max(),.01)
        self.assertLess(d["delivery_final_kwh"],.001)

    def test_no_unbacked_sell_at_empty_soc(self):
        n=8
        _,y,d=self.solve(np.zeros((1,n)),np.full((1,n),-50.),np.full(n,150.),
                          np.zeros(n),[(4,8,-373.,373.)],locked=4,e0=53.75)
        self.assertLessEqual(y[0],.01)

    def test_real_flexibility_can_sell(self):
        n=8
        _,y,d=self.solve(np.full((1,n),200.),np.full((1,n),50.),np.full(n,150.),
                          np.zeros(n),[(4,8,-373.,373.)],locked=4,e0=500.)
        self.assertGreater(y[0],100.)
        self.assertLessEqual((.25*np.abs(d["imbalance_kw"][:,4:8])).max(),SLOT_EPS_KWH+1e-4)

    def test_strict_new_trade_all_scenarios(self):
        # PV spread exceeds both allowed delivery tolerances. The shared
        # dispatch cannot physically back a trade in every scenario.
        n=8
        pvs=np.repeat(np.array([[0.],[100.],[200.]]),n,axis=1)
        _,y,d=self.solve(pvs,np.full((3,n),-50.),np.full(n,150.),
                          np.full(n,100.),[(4,8,-373.,273.)],locked=4,P=40.)
        self.assertAlmostEqual(y[0],0.,places=4)


if __name__=="__main__":
    unittest.main()
