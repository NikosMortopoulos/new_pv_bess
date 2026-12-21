"""Unit tests for the analytic current-slot delivery priority; no simulator required."""
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
import random

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"experiment5_regime_aware"))
from rt_tracking import meter_kw, minimum_imbalance_interval, reserve_feasible_interval


def grid(**kwargs):
    return SimpleNamespace(**dict(dict(export_cap_kw=373.,import_cap_kw=373.,
                    allow_export=True,allow_import=True,loss_frac=.01),**kwargs))


class TrackingTests(unittest.TestCase):
    def test_spring_excess_export(self):
        lo,hi,error=minimum_imbalance_interval(0.,.32,-340.06,-373.,294.7,grid())
        self.assertAlmostEqual(lo,(-340.06+.32)/1.01-.32)
        self.assertAlmostEqual(hi,lo)
        self.assertAlmostEqual(error,0.)

    def test_unavoidable_residual(self):
        lo,hi,error=minimum_imbalance_interval(0.,0.,300.,-186.5,50.,grid())
        self.assertEqual((lo,hi),(50.,50.))
        self.assertAlmostEqual(error,250.5)

    def test_grid_clipping_ties(self):
        lo,hi,error=minimum_imbalance_interval(350.,0.,400.,-186.5,186.5,grid())
        self.assertAlmostEqual(lo,23.)
        self.assertEqual(hi,186.5)
        self.assertAlmostEqual(error,30.73)

    def test_no_import(self):
        lo,hi,error=minimum_imbalance_interval(0.,0.,-50.,-100.,100.,grid(allow_import=False))
        self.assertEqual((lo,hi),(-100.,0.))
        self.assertAlmostEqual(error,50.)

    def test_reserve_conflict(self):
        lo,hi,conflict=reserve_feasible_interval(0.,0.,100.,373.,0.,350.,-373.,373.)
        self.assertEqual((lo,hi),(-100.,-100.))
        self.assertTrue(conflict)

    def test_random_projection_minimum(self):
        rng=random.Random(42)
        for _ in range(500):
            g=grid(loss_frac=rng.uniform(0.,.1),allow_import=rng.choice([True,False]),
                   allow_export=rng.choice([True,False]))
            pv=rng.uniform(0.,500.); a=rng.uniform(-150.,150.)
            schedule=rng.uniform(-450.,450.)
            q0,q1=sorted([rng.uniform(-373.,373.),rng.uniform(-373.,373.)])
            lo,hi,err=minimum_imbalance_interval(pv,a,schedule,q0,q1,g)
            self.assertTrue(q0-1e-8<=lo<=hi<=q1+1e-8)
            for q in (lo,hi,(lo+hi)/2):
                self.assertAlmostEqual(abs(meter_kw(pv,q,a,g)-schedule-a),err,places=7)
            for j in range(51):
                q=q0+(q1-q0)*j/50
                self.assertGreaterEqual(abs(meter_kw(pv,q,a,g)-schedule-a)+1e-7,err)


if __name__=="__main__":
    unittest.main()
