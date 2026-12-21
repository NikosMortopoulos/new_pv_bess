"""Structural ablations: run from pv_bess using the project venv."""
from pathlib import Path
import sys
import unittest
from types import SimpleNamespace as NS
import numpy as np
import cvxpy as cp

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"experiment5_regime_aware"))
from run_exp6_native import solve_in_day
from pv_bess_gym.agents.day_ahead_baselines import DayAheadMPCConfig, DayAheadOptimizedDARBCAgent


def plant():
    bat=NS(p_pcs_kw=373.,aux_kw=2.,eta_nom=.97,self_discharge_per_day=.001,
           soc_min=.05,soc_max=.95,e_max_kwh=1075.,deg_eur_per_kwh_throughput=0.,
           taper_margin_soc=.03)
    grid=NS(loss_frac=.01,export_cap_kw=373.,import_cap_kw=373.,allow_export=True,allow_import=True)
    return bat,grid


class StructuralTests(unittest.TestCase):
    def test_strict_gate_allows_deliverable_buyback(self):
        bat,grid=plant()
        d={}
        q,y=solve_in_day(bat,grid,.25,np.zeros(4),np.full(4,100.),
                         np.full(4,100.),100.,537.5,0.,0.,0.,0,.1,
                         np.full(4,300.),25.,(0,4,-300.,0.),
                         backed_trade=True,diagnostics=d)
        self.assertLess(y,-1.)
        self.assertLess(d["planned_sidc_abs_imbalance_kwh"],1e-3)

    def test_strict_gate_rejects_impossible_position(self):
        bat,grid=plant()
        with self.assertRaises(RuntimeError):
            solve_in_day(bat,grid,.25,np.zeros(4),np.full(4,100.),
                         np.full(4,100.),100.,537.5,0.,0.,0.,0,.1,
                         np.full(4,300.),25.,(0,4,0.,0.),backed_trade=True)

    def test_current_tracking_overrides_high_price_incentive(self):
        bat,grid=plant()
        q,_=solve_in_day(bat,grid,.25,np.zeros(4),np.full(4,500.),
                         np.full(4,100.),537.5,537.5,0.,0.,0.,0,.1,
                         np.zeros(4),25.,current_tracking_interval=(0.,0.))
        self.assertAlmostEqual(float(q[0]),0.,places=4)

    def test_directional_buffer_does_not_require_up_buffer_at_zero_offer(self):
        bat,grid=plant()
        a=DayAheadOptimizedDARBCAgent.__new__(DayAheadOptimizedDARBCAgent)
        a.env=NS(da_plant_consistent=False)
        a.battery_cfg,a.grid_cfg=bat,grid
        a.dt_hours=.25; a.eta=.97
        a.self_discharge_factor=1-bat.self_discharge_per_day*.25/24
        a.config=DayAheadMPCConfig()
        a.reserve_power_cap_kw=.5*bat.p_pcs_kw
        a.reserve_soc_buffer_kwh=.08*bat.e_max_kwh
        def solve(mode):
            a.config.reserve_buffer_mode=mode
            problem,h=a._d1_problem(4)
            h["pv"].value=np.full(4,200.)
            h["dam"].value=np.full(4,100.)
            h["up_sum"].value=400.; h["down_sum"].value=400.
            h["e_init"].value=bat.soc_min*bat.e_max_kwh
            problem.solve(solver="CLARABEL")
            return problem,h
        p,_=solve("fixed")
        self.assertIn(p.status,(cp.INFEASIBLE,cp.INFEASIBLE_INACCURATE))
        p,h=solve("proportional")
        self.assertIn(p.status,(cp.OPTIMAL,cp.OPTIMAL_INACCURATE))
        self.assertLess(float(h["cap_up"].value),1e-3)


if __name__=="__main__":
    unittest.main()
