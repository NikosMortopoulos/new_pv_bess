"""Run: python -m unittest discover -s experiment5_regime_aware -p test_baseline_seasonal_audit.py"""
import gzip
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import cvxpy as cp
import numpy as np
import pandas as pd

from baseline_trace import Trace
from run_baseline_seasonal_audit import STARTS, select_blocks, same_actions


class FakeDates:
    def __init__(self):
        self.dates=pd.date_range("2025-01-01","2025-12-31").strftime("%Y-%m-%d").tolist()
        self.num_days=len(self.dates)
    def day_date(self,i): return self.dates[i]
    def day_start_index(self,i): return 96*i


class FakeBattery:
    soc=.5
    def directional_limits_kw(self): return (373.,373.)
    def energy_limits_kw(self,dt): return (373.,373.)


class FakeAgent:
    def _solve_realtime_mpc(self,obs):
        x=cp.Variable(name="dispatch_kw")
        problem=cp.Problem(cp.Minimize(cp.square(x-3)),[x>=0,x<=2])
        problem.solve(solver="CLARABEL")
        return float(x.value)
    def act(self,obs):
        return {"real_time":np.array([self._solve_realtime_mpc(obs)])}


class AuditTests(unittest.TestCase):
    def test_calendar(self):
        blocks=select_blocks(FakeDates(),STARTS)
        self.assertEqual(sum(map(len,blocks.values())),12)
        for days in blocks.values():
            self.assertEqual(np.diff(days).tolist(),[1,1])

    def test_locked_test(self):
        with self.assertRaises(ValueError):
            select_blocks(FakeDates(),dict(STARTS,autumn="2025-10-01"))

    def test_trace_parity_and_restoration(self):
        agent=FakeAgent()
        env=SimpleNamespace(t=0,battery=FakeBattery(),market=SimpleNamespace(dt_h=.25))
        original=cp.Problem.solve
        obs={"physical":np.zeros(24)}
        with tempfile.TemporaryDirectory() as root:
            with Trace(root,agent,env) as trace:
                traced=trace.act(obs)
                self.assertEqual(trace.solves,1)
            self.assertIs(cp.Problem.solve,original)
            same_actions([traced],[agent.act(obs)])
            with gzip.open(Path(root)/"solves.jsonl.gz","rt") as f:
                rec=json.loads(f.readline())
            self.assertEqual(rec["phase"],"_solve_realtime_mpc")
            self.assertEqual(rec["status"],"optimal")
            self.assertAlmostEqual(rec["variables"][0]["value"],2.,places=5)
            self.assertAlmostEqual(rec["constraints"][1]["slack"],0.,places=5)
            self.assertIsNotNone(rec["constraints"][1]["dual"])


if __name__=="__main__":
    unittest.main()
