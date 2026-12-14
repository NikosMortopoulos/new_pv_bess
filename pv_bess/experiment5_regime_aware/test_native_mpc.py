import unittest
import numpy as np
from pv_bess_gym.models.battery import BatteryConfig
from pv_bess_gym.models.grid import GridConfig
from pv_bess_gym.envs.pv_bess_greece_env import UnifiedPVBESSGreeceEnv
from run_native_mpc import solve_native_window, observed_activation_kw

class NativeTests(unittest.TestCase):
    def setUp(self):
        self.b=BatteryConfig(e_max_kwh=100,p_pcs_kw=100,soc_min=.05,soc_max=.95,
            aux_kw=0,self_discharge_per_day=0,eta_nom=1.,eta_slope=0,taper_margin_soc=.01)
        self.g=GridConfig(export_cap_kw=100,import_cap_kw=100,loss_frac=0)
    def test_no_voluntary_curtailment(self):
        # At full battery and negative price, automatic clipping cannot
        # turn positive PV into a controllable zero export.
        q=solve_native_window(self.b,self.g,.25,[150.],[-100.],95.,95.,0.,0.,0.,0,0.)
        self.assertAlmostEqual(q[0],0.,places=4)
    def test_activation_matches_original_conversion(self):
        # The static original method is usable without constructing the dataset.
        obs=np.zeros(24)
        for up,down,expected in [(0.5,0.25,30.),(20.,50.,-30.),(-12.,0.,12.),(150.,0.,100.)]:
            obs[12],obs[13]=up,down
            self.assertAlmostEqual(observed_activation_kw(UnifiedPVBESSGreeceEnv,obs,100.,80.),expected)
    def test_positive_price(self):
        q=solve_native_window(self.b,self.g,.25,[0.],[200.],50.,50.,0.,0.,0.,4,0.)
        self.assertGreater(q[0],0.)
    def test_activation_and_power_headroom(self):
        q=solve_native_window(self.b,self.g,.25,[0.],[200.],50.,50.,20.,10.,20.,4,0.)
        self.assertLessEqual(q[0],80.+1e-5)
        self.assertGreaterEqual(q[0],-90.-1e-5)
if __name__=="__main__":
    unittest.main()
