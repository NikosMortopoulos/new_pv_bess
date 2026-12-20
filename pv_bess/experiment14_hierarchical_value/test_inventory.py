"""Synthetic mathematical tests; native simulation/data required separately."""
from types import SimpleNamespace as NS
import unittest
import numpy as np
from run_14a import select_window, curve_tables, causal_terminal_target, native_rollout
from oracle_teacher import solve_inventory_oracle
from pv_bess_gym.oracle import solve_oracle


def fake_env(n=4, day_count=2, price=100.):
    total=n*day_count
    z=np.zeros(total)
    prices=np.full(total,price)
    bat=NS(p_pcs_kw=373.,aux_kw=2.,eta_nom=.97,self_discharge_per_day=.001,
           soc_min=.05,soc_max=.95,e_max_kwh=1075.,deg_eur_per_kwh_throughput=0.)
    grid=NS(loss_frac=.01,export_cap_kw=373.,import_cap_kw=373.,allow_export=True,allow_import=True)
    market=NS(dt_h=.25,violation_penalty_eur_per_kw=10.,
              fallback_unavailable_penalty_eur_per_mw=1000.,fallback_shortfall_penalty_eur_per_mwh=1000.)
    return NS(options=NS(settlement="v2",battery_aux_drains=True,metering_losses=True,
                         degradation_on_ac_power=True,id_position_limit="clip"),
              episode_len=n,market=market,plant=NS(battery=bat,grid=grid),soc_init=.5,
              intraday_gate_steps=4,intraday_block_steps=4,_pen_short=None,_pen_unav=None,
              _pv_act=z,_dam=prices,_idp=prices,_imb=prices,_cup=z,_cdn=z,
              _en_up=None,_en_dn=None,day_start_index=lambda day:day*n,
              activation_series=lambda start,seed:(np.zeros(n),np.zeros(n)),
              num_days=day_count,day_date=lambda d:f"2025-08-{d+1:02d}")


class InventoryTests(unittest.TestCase):
    def test_zero_salvage_oracle_parity(self):
        env=fake_env()
        a=solve_oracle(env,[0,1],soc_init=.5,activation_seed=0,allow_imbalance=False)
        b=solve_inventory_oracle(env,[0,1],soc_init=.5,activation_seed=0,allow_imbalance=False)
        self.assertAlmostEqual(a.objective_eur,b.objective_eur,places=5)
        self.assertAlmostEqual(a.upper_bound_eur,b.upper_bound_eur,places=5)

    def test_salvage_reconciliation_and_sensitivity(self):
        env=fake_env()
        low=solve_inventory_oracle(env,0,soc_init=.5,activation_seed=0,allow_imbalance=False,
                                   backed_proxy=True,terminal_value=0.)
        high=solve_inventory_oracle(env,0,soc_init=.5,activation_seed=0,allow_imbalance=False,
                                    backed_proxy=True,terminal_value=.25)
        self.assertGreater(high.plan["soc"][-1],low.plan["soc"][-1])
        b=high.breakdown
        self.assertAlmostEqual(high.objective_eur,
            b["dam_eur"]+b["id_eur"]+b["imbalance_eur"]+b["afrr_capacity_eur"]+
            b["afrr_activation_eur"]-b["degradation_eur"]-b["penalties_eur"]+b["terminal_salvage_eur"],places=5)
        self.assertAlmostEqual(b["terminal_salvage_eur"],high.plan["soc"][-1]*1075*.25,places=5)
        for k in ("disposal_kwh","simultaneous_dc_kw","simultaneous_grid_kw","shortfall_kw","violation_kw","imbalance_kw"):
            self.assertLess(float(np.max(np.abs(high.plan[k]))),1e-5)

    def test_negative_price_can_value_empty_capacity(self):
        env=fake_env(price=-100.)
        low=solve_inventory_oracle(env,0,soc_init=.5,activation_seed=0,allow_imbalance=False,backed_proxy=True)
        high=solve_inventory_oracle(env,0,soc_init=.95,activation_seed=0,allow_imbalance=False,backed_proxy=True)
        self.assertGreater(low.objective_eur,high.objective_eur)

    def test_causal_target_alignment_and_rollover(self):
        import sys
        import tempfile
        from pathlib import Path
        from unittest.mock import patch
        components=["dam_eur","id_eur","imbalance_eur","afrr_capacity_eur",
                    "afrr_activation_eur","degradation_eur","penalties_eur"]
        env=fake_env()
        target_calls=[]
        class Meter:
            def __init__(self,env,trace):
                self.records=[{} for _ in range(env.episode_len)]
                self.totals={}
        def fake_run(monitored,agent,day,seed,soc):
            target_calls.append((day,soc,agent.soc_target))
            return dict(profit_eur=0.,final_soc=soc+.01,absolute_imbalance_kwh=0.,
                        shortfall_mwh=0.,throughput_kwh=0.,curtailed_kwh=0.,
                        violation_kw_sum=0.,activation_requested_kwh=0.,
                        activation_delivered_kwh=0.,**{k:0. for k in components})
        mocks={"pv_bess_gym.benchmark.episodes":NS(run_episode=fake_run,COMPONENTS=components),
               "run_exp9_neutral":NS(MeteredEpisode=Meter)}
        with tempfile.TemporaryDirectory() as folder, patch.dict(sys.modules,mocks):
            for teacher, expected in (("causal-joint-aligned",[.2,.21]),
                                      ("causal-joint",[.5,.5])):
                target_calls.clear()
                native_rollout(env,[0,1],0,.2,
                    lambda day,soc:NS(soc_target=causal_terminal_target(teacher,soc,.5)),
                    Path(folder))
                np.testing.assert_allclose([r[1] for r in target_calls],[.2,.21])
                np.testing.assert_allclose([r[2] for r in target_calls],expected)
                import pandas as pd
                rows=pd.read_csv(Path(folder)/"native_daily.csv")
                np.testing.assert_allclose(rows.mpc_terminal_soc_target,expected)

    def test_window_guard(self):
        env=fake_env()
        self.assertEqual(select_window(env,"2025-08-01",2),[0,1])
        with self.assertRaises(ValueError): select_window(env,"2025-08-01",3)
        with self.assertRaises(ValueError): select_window(env,"2025-10-01",1)

    def test_curve_total_not_inventory_adjusted_and_gap(self):
        base=dict(season="summer",origin="2025-08-01",horizon_days=1,activation_seed=0,
                  teacher="oracle-deliver",salvage_eur_kwh=.1)
        rows=[dict(base, initial_soc=.5,initial_energy_kwh=537.5,value_eur=100.,
                   native_value_eur=90.,solver_upper_eur=102.),
              dict(base, initial_soc=.6,initial_energy_kwh=645.,value_eur=110.,
                   native_value_eur=97.,solver_upper_eur=111.)]
        c,m=curve_tables(rows)
        self.assertAlmostEqual(c.relative_value_eur.iloc[1],10.)
        self.assertAlmostEqual(m.marginal_eur_kwh.iloc[0],10/107.5)
        self.assertAlmostEqual(m.solver_lower_eur_kwh.iloc[0],8/107.5)
        self.assertAlmostEqual(m.solver_upper_eur_kwh.iloc[0],11/107.5)
        self.assertTrue(m.sign_certified.iloc[0])
        for r in rows: r.update(teacher="causal-joint",solver_upper_eur=None)
        _,m=curve_tables(rows)
        self.assertTrue(np.isnan(m.solver_lower_eur_kwh.iloc[0]))
        self.assertFalse(m.sign_certified.iloc[0])


if __name__=="__main__":
    unittest.main()
