import sys
import types
import unittest
from unittest.mock import patch
import numpy as np
import pandas as pd
import combined60
from .learning import ACTIONS_KW, FEATURES, FittedQ, select, features
from .residual import correction_bounds, outside_budgets, attach
from .__main__ import reward_steps, transitions


class Tests(unittest.TestCase):
    def test_bounds_and_budgets(self):
        trade=(2,4,-40.,80.)
        self.assertEqual(correction_bounds(trade,60.,4),(2,4,80.,80.))
        self.assertEqual(correction_bounds(trade,0.,1),(2,4,-40.,-40.))
        np.testing.assert_allclose(outside_budgets(trade,[4,-4,0,0,8],.25),
                                  [(0,2,2.01),(4,5,2.01)])

    def test_reward_removes_signed_imbalance_cash(self):
        t=pd.DataFrame(dict(soc=[.5,.6],reward=[10.,4.],imbalance_eur=[3.,-2.],
                            absolute_imbalance_kwh=[10.,20.]))
        expected=np.array([6.5,5.+.10626*107.5])
        np.testing.assert_allclose(reward_steps(t,.5,1075),expected)
        t["reward"]+=90
        t["imbalance_eur"]+=90
        np.testing.assert_allclose(reward_steps(t,.5,1075),expected)

    def test_transitions_across_skipped_gates(self):
        s={"s_"+k:0. for k in FEATURES}
        g=[dict(s,episode_t=0,action_index=0),dict(s,episode_t=3,action_index=2)]
        df=transitions(g,[1,2,3,4,5])
        self.assertEqual(df.reward_eur.tolist(),[6,9])
        self.assertEqual(df.done.tolist(),[False,True])
        self.assertEqual(df.duration_slots.tolist(),[3,2])

    def test_fitted_q(self):
        # A two-step MDP: action 2 opens a later reward despite zero immediate
        # reward. Zero action is an explicit baseline; unsupported acts masked.
        rng=np.random.default_rng(42)
        rows=[]
        for _ in range(60):
            for a in (0,2):
                start=np.zeros(len(FEATURES))
                nxt=start.copy()
                nxt[0]=1 if a==2 else .5
                rows.append((start,a,0.,nxt,False))
                rows.append((nxt,0,10. if a==2 else 0.,np.zeros(len(FEATURES)),True))
        x,a,r,nx,d=map(np.asarray,zip(*rows))
        q=FittedQ(rounds=5,min_leaf=2,min_action_samples=5,trees=16,margin=1.)
        q.fit(x,a,r,nx,d)
        self.assertEqual(q.act(np.zeros(len(FEATURES))),2)
        self.assertEqual(int(select([5,5.2,-np.inf,5.1,4],1.)),0)

    def test_residual_path_and_rejection(self):
        # A fake solver exercises the exact wrapper API without native simulator.
        fake=types.ModuleType("combined60.mpc")
        fake.cp=types.SimpleNamespace(error=types.SimpleNamespace(SolverError=RuntimeError))
        calls=[]
        reject=[False]

        def solve(pv,position,id_price,trade,e0,cu,cd,activation_now,dt,
                  *,backed_trade,diagnostics,imbalance_budgets=()):
            calls.append((trade,imbalance_budgets))
            if trade[2]==trade[3] and reject[0]:
                raise RuntimeError("infeasible candidate")
            y=20. if trade[2]!=trade[3] else trade[2]
            diagnostics.update(planned_imbalance_kw=np.zeros(len(pv)),objective=1.,
                terminal_energy_kwh=500.,planned_ac_throughput_kwh=100.,
                planned_sidc_abs_imbalance_kwh=0.)
            return np.zeros(len(pv)),y

        fake.solve_in_day=solve
        agent=types.SimpleNamespace(backed_trade=True,env=types.SimpleNamespace(t=0),
            battery_cfg=types.SimpleNamespace(e_max_kwh=1075),
            _day_ahead_context_chunks=lambda obs:np.ones((96,8)))
        def base_act(obs):
            diag={}
            _,y=fake.solve_in_day(np.ones(6),np.zeros(6),np.ones(6),(2,4,-100.,100.),
                    500.,150.,150.,0.,.25,backed_trade=True,diagnostics=diag)
            return {"intraday":np.array([y])}
        agent.act=base_act
        with patch.dict(sys.modules,{"combined60.mpc":fake}),patch.object(combined60,"mpc",fake,create=True):
            decision=[0]
            rec=attach(agent,lambda x:decision[0],0)
            self.assertEqual(agent.act({})["intraday"][0],20.)
            self.assertEqual(len(calls),1)
            self.assertEqual(rec[-1]["status"],"zero")
            decision[0]=3
            agent.env.t=1
            self.assertEqual(agent.act({})["intraday"][0],50.)
            self.assertEqual(rec[-1]["status"],"accepted")
            self.assertEqual(calls[-1][0],(2,4,50.,50.))
            self.assertEqual(len(calls[-1][1]),2)
            self.assertIs(fake.solve_in_day,solve)
            reject[0]=True
            agent.env.t=4
            self.assertEqual(agent.act({})["intraday"][0],20.)
            self.assertEqual(rec[-1]["status"],"rejected")
            self.assertEqual(rec[-1]["executed_delta_kw"],0.)
            self.assertIs(fake.solve_in_day,solve)

if __name__=="__main__":
    unittest.main()
