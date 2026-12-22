"""Focused solver regressions; run with the benchmark's CVXPY/HiGHS environment."""
import sys
import unittest
from pathlib import Path
import numpy as np
import cvxpy as cp

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT),str(ROOT/"experiment5_regime_aware")]
from pv_bess_gym.models.battery import Battery,BatteryConfig
from pv_bess_gym.models.grid import GridConfig
from run_exp6_native import native_current_options,physical_path,solve_checked,solve_in_day

class FeasibilityTests(unittest.TestCase):
    def setUp(self):
        self.bat=BatteryConfig()
        self.grid=GridConfig()
        self.dt=.25
        self.n=4

    def options(self,soc,interval,activation=0.):
        b=Battery(self.bat,soc)
        opts=native_current_options(b,self.dt,activation,interval)
        self.assertEqual(b.soc,soc)
        return opts

    def test_exact_native_boundaries(self):
        for soc in (.05,.95):
            opts=self.options(soc,(0.,0.))
            b=Battery(self.bat,soc)
            expected=b.step(0.,self.dt)["e1_kwh"]
            self.assertAlmostEqual(opts[0,1],expected)

    def test_idle_empty_path(self):
        e0=self.bat.e_max_kwh*self.bat.soc_min
        pv=np.zeros(self.n)
        q,e,m,deg,cons=physical_path(self.bat,self.grid,self.dt,pv,e0,0.,0.,pv)
        with self.assertRaises(RuntimeError):
            solve_checked(-deg,cons+[q==0])
        q,e,m,deg,cons=physical_path(self.bat,self.grid,self.dt,pv,e0,0.,0.,pv,
            native_options=self.options(.05,(0.,0.)),enforce_import_feasibility=True)
        solve_checked(-deg,cons+[q==0])
        np.testing.assert_allclose(e.value,e0,atol=2e-4)
        np.testing.assert_allclose(m.value,0.,atol=2e-4)

    def test_cycling_penalty_is_objective_only(self):
        # One native step with forced 100 kW discharge and no decision margin.
        # Economic objective must decrease exactly by 40 EUR/MWh * .025 MWh.
        diag0,diag40={},{}
        e0=self.bat.e_max_kwh*.5
        a=np.zeros(1)
        self.bat.deg_eur_per_kwh_throughput=.02
        def solve(penalty,diag):
            return solve_in_day(self.bat,self.grid,self.dt,a,a,a,e0,e0,0.,0.,0.,
                0,.1,np.array([99.]),25.,None,midnight_value=.1,
                current_tracking_interval=(100.,100.),imbalance_reward=False,
                native_options=self.options(.5,(100.,100.)),enforce_import_feasibility=True,
                cycling_penalty_eur_mwh=penalty,diagnostics=diag)
        q0,_=solve(0.,diag0)
        q40,_=solve(40.,diag40)
        np.testing.assert_allclose(q0,q40,atol=2e-4)
        self.assertAlmostEqual(diag0["objective"]-diag40["objective"],1.,places=4)
        self.assertAlmostEqual(diag40["planned_ac_throughput_kwh"],25.,places=4)
        self.assertAlmostEqual(self.bat.deg_eur_per_kwh_throughput,.02)

    def test_backing_not_relaxed(self):
        e0=self.bat.e_max_kwh*.5
        a=np.zeros(self.n)
        pos=np.full(self.n,self.grid.export_cap_kw+10.)
        def solve(trade):
            return solve_in_day(self.bat,self.grid,self.dt,a,a,a,e0,e0,0.,0.,0,
                0,.1,pos,25.,trade,backed_trade=True,midnight_value=.1,
                current_tracking_interval=(0.,0.),imbalance_reward=False,
                native_options=self.options(.5,(0.,0.)),enforce_import_feasibility=True)
        with self.assertRaises(RuntimeError):
            solve((1,4,0.,0.))
        q,y=solve(None)
        self.assertAlmostEqual(q[0],0.,places=4)
        self.assertEqual(y,0.)

if __name__=="__main__":
    unittest.main()
