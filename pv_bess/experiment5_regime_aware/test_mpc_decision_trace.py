import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import pandas as pd
from mpc_decision_trace import capture_solver, capture_solution, tables, write_episode

class TraceTest(unittest.TestCase):
    def fixture(self):
        return dict(gate_t=0,end_t=2,dt_h=.25,current_sidc_due=True,
            delivery_constraints=True,accepted=True,observed_activation_kw=0.,
            mean_pv_kw=np.array([100.,100.]),mean_imb_price_eur_mwh=np.array([50.,50.]),
            dam_price_eur_mwh=np.array([40.,40.]),regime_spread_eur_mwh=np.array([10.,10.]),
            regime_probabilities=np.array([[.2,.3,.5],[.4,.4,.2]]),
            scenario_pv_kw=np.array([[100.,110.],[100.,100.],[100.,90.]]),
            scenario_imb_price_eur_mwh=np.array([[40.,40.],[50.,50.],[60.,60.]]),
            id_price_eur_mwh=np.array([60.,60.]),base_position_kw=np.array([90.,90.]),
            dam_position_kw=np.array([90.,90.]),existing_id_position_kw=np.zeros(2),
            trade_specs=[(0,1,2)],trade_bounds=[(1,2,-100.,100.)],
            terminal_curve=(np.array([100.,200.,300.]),np.array([0.,10.,20.])),
            selected_plan_kw=np.zeros(2),submitted_sidc_kw=10.)
    def test_success_and_failure(self):
        d=self.fixture()
        m=d["scenario_pv_kw"]; p=d["scenario_imb_price_eur_mwh"]; pos=np.array([90.,100.])
        cash=.15; deg=.02; imbalance=.25/1000*(p*(m-pos)).sum(axis=1)
        ret=imbalance+cash-deg
        problem=SimpleNamespace(value=ret.mean()+2.-.1,
            variables=lambda:[],constraints=[SimpleNamespace(violation=lambda:0.)],
            status="optimal",solver_stats=SimpleNamespace(solver_name="HIGHS",solve_time=.5,
                extra_stats={"mip_gap":.001}))
        capture_solver(d,problem)
        capture_solution(d,problem,np.zeros(2),np.array([200.,200.,200.]),m,np.zeros(2),pos,
            [10.],[1.],[np.array([0.,0.,1.])],ret,cash,deg,np.array([.01,0.]),2.,
            None,None,100.,300.,.25,p,25.,0.,1/3,10.,400.)
        stamps=pd.date_range("2025-08-01",periods=2,freq="15min")
        key=dict(controller="9D_future",date="2025-08-01",day=0,activation_seed=0)
        rows=tables([d],key,stamps)
        self.assertEqual(len(rows["horizon"]),6)
        self.assertEqual(len(rows["trades"]),3)
        self.assertEqual(len(rows["terminal_curve"]),3)
        self.assertAlmostEqual(rows["gates"][0]["objective_residual_eur"],0.)
        self.assertEqual(rows["trades"][0]["delivery_margin_kwh"],22.5)
        self.assertFalse(rows["trades"][2]["delivery_constraint_enforced"])
        self.assertEqual(rows["horizon"][0]["predicted_soc_end"],.5)
        self.assertEqual(rows["gates"][0]["mip_gap"],.001)
        self.assertEqual(rows["horizon"][0]["regime_2_prob"],.5)
        failed=self.fixture(); failed.update(accepted=False,fallback_status="solved")
        f=tables([failed],key,stamps)
        self.assertIsNone(f["horizon"][0]["predicted_soc_end"])
        self.assertEqual(f["horizon"][0]["selected_plan_kw"],0.)
        self.assertIsNone(f["trades"][0]["proposed_trade_kw"])
        with tempfile.TemporaryDirectory() as tmp:
            write_episode(tmp,[d],key,stamps)
            self.assertEqual(len(pd.read_csv(Path(tmp)/"horizon.csv")),6)
            self.assertEqual(len(pd.read_csv(Path(tmp)/"gates.csv")),1)
    def test_realized_join_and_flat_variables(self):
        d=self.fixture()
        d["primal_variables"]=[dict(name="scalar",shape=[],value=np.array(3.)),
                               dict(name="vector",shape=[2],value=np.array([4.,5.]))]
        d["terminal_context"]=np.array([.3,.7])
        stamps=pd.date_range("2025-08-01",periods=2,freq="15min")
        key=dict(controller="9D_future",date="2025-08-01",day=0,activation_seed=0)
        actual=[dict(pv_kw=80.,soc=.4,imbalance_kwh=1.),
                dict(pv_kw=90.,soc=.5,imbalance_kwh=-2.,id_adjustment_kw=10.)]
        r=tables([d],key,stamps,actual)
        self.assertEqual(len(r["variables"]),3)
        self.assertEqual([x["value"] for x in r["variables"]],[3.,4.,5.])
        self.assertEqual(len(r["terminal_context"]),2)
        self.assertEqual(r["horizon"][1]["actual_pv_kw"],90.)
        self.assertEqual(r["trades"][0]["realized_block_imbalance_kwh"],-2.)
        with self.assertRaises(ValueError):
            tables([d],key,stamps,actual[:1])

    def test_missing_gap(self):
        d={}
        capture_solver(d,SimpleNamespace(status="user_limit",solver_stats=None))
        self.assertIsNone(d["mip_gap"])

if __name__=="__main__":
    unittest.main()
