"""Pure plumbing tests plus a solver test when CVXPY/HiGHS are installed."""
import unittest
from types import SimpleNamespace
import numpy as np
import pandas as pd
from .__main__ import block_matrix, eligible_blocks, observe_d1, nominal_flex, summarize_trades

try:
    import cvxpy as cp
except ImportError:
    cp = None


class AuditTests(unittest.TestCase):
    def test_calendar_and_mask(self):
        trace = pd.DataFrame(dict(intraday_due=[True, False, True, True],
                                  intraday_target_start=[1, 0, 3, 5],
                                  intraday_target_stop=[3, 0, 5, 5]))
        self.assertEqual(eligible_blocks(trace, 6), [(1, 3), (3, 5)])
        np.testing.assert_array_equal(block_matrix(6, [(1, 3), (3, 5)]),
                                      [[0,0],[1,0],[1,0],[0,1],[0,1],[0,0]])
        with self.assertRaises(ValueError):
            block_matrix(6, [(1, 4), (3, 5)])

    def test_observer_returns_exact_original_plan(self):
        plan = dict(schedule=np.array([1.,2.]), cap_up=0., cap_down=0.)
        agent = SimpleNamespace(_build_d1_plan=lambda obs: plan, d1_fallback=1,
                                _d1_pv_kw=np.array([2.,3.]))
        rec = observe_d1(agent)
        self.assertIs(agent._build_d1_plan({}), plan)
        np.testing.assert_array_equal(rec[0]["schedule"], plan["schedule"])
        plan["schedule"][0]=99.
        self.assertEqual(rec[0]["schedule"][0], 1.)

    def test_actual_transaction_aggregation(self):
        trace = pd.DataFrame(dict(t=[0,1,2,3], intraday_due=[True,False,False,False],
            intraday_target_start=[2,0,0,0], intraday_target_stop=[4,0,0,0],
            id_adjustment_kw=[0,0,20,20], absolute_imbalance_kwh=[0,0,1,2],
            id_eur=[0,0,1,1]))
        a = pd.DataFrame(dict(delivery_start=[2],delivery_stop=[4],
                              planned_target_imbalance_kwh=[0.]))
        g = summarize_trades(trace,a,.25).iloc[0]
        self.assertEqual(g.actual_id_sell_kwh,10.)
        self.assertEqual(g.actual_target_imbalance_kwh,3.)
        self.assertTrue(g.audit_available)

    @unittest.skipUnless(cp is not None and "HIGHS" in cp.installed_solvers(),
                         "CVXPY and HiGHS needed")
    def test_joint_export_does_not_count_energy_twice(self):
        # One inventory of 100 kWh can be sold in either hour, not both.
        schedule = cp.Variable(2)
        energy = cp.Variable(3)
        cap_up,cap_down = cp.Variable(),cp.Variable()
        cons = [schedule>=0,schedule<=100,energy[0]==100,
                energy[1:]==energy[:-1]-schedule,energy>=0,
                cap_up==0,cap_down==0]
        problem = cp.Problem(cp.Maximize(0),cons)
        snap = dict(handles=dict(schedule=schedule,energy=energy,
                                 cap_up=cap_up,cap_down=cap_down),
                    raw_schedule=np.zeros(2),energy=np.array([100.,100.,0.]),
                    cap_up=0.,cap_down=0.,problem=problem)
        data,summary=nominal_flex(snap,[(0,1),(1,2)],1.,-100.,100.)
        self.assertEqual(summary["flex_joint_export_status"],"optimal")
        np.testing.assert_allclose(data.isolated_export_kwh,[100,100],atol=1e-3)
        self.assertAlmostEqual(summary["flex_joint_export_kwh"],100.,places=3)


if __name__=="__main__":
    unittest.main()
