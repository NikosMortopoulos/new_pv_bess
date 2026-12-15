import unittest
from types import SimpleNamespace
import numpy as np
from run_exp6_native import hourly,scenario_paths,mean_path,solve_in_day,solve_d1

def plant():
    bat=SimpleNamespace(p_pcs_kw=100.,e_max_kwh=200.,soc_min=.05,soc_max=.95,
        eta_nom=.97,aux_kw=0.,self_discharge_per_day=0.,taper_margin_soc=.03,
        deg_eur_per_kwh_throughput=0.)
    grid=SimpleNamespace(export_cap_kw=100.,import_cap_kw=100.,allow_export=True,
        allow_import=True,loss_frac=.01)
    return bat,grid

class PilotTests(unittest.TestCase):
    def test_hourly(self):
        np.testing.assert_allclose(hourly(np.arange(8.)),[1.5,5.5])
    def test_scenario_mean_and_pairing(self):
        library=[dict(day=i,pfc=np.ones(4)*10,dfc=np.ones(4)*50,
          pv_error=np.ones(4)*i,dam_error=np.zeros(4),imb_error=np.ones(4)*i,
          id_error=np.ones(4)*2*i,up=np.ones(4)*.1,dn=np.zeros(4)) for i in range(9)]
        paths=scenario_paths(np.ones(4)*10,np.ones(4)*50,library,100,100)
        self.assertEqual(len(paths),3)
        self.assertAlmostEqual(sum(p["weight"] for p in paths),1.)
        for p in paths:
            np.testing.assert_allclose(p["id"]-50,2*(p["imb"]-50))
        np.testing.assert_allclose(mean_path(paths)["imb"],54.)
    def test_sidc_gate_and_risk(self):
        b,g=plant()
        q,y=solve_in_day(b,g,.25,np.ones(8)*50,np.ones(8)*60,np.ones(8)*100,
                           100.,100.,0.,0.,0.,0,.1,np.ones(8)*40,25.,
                           trade=(4,8,-20.,20.))
        self.assertEqual(q.shape,(8,))
        self.assertTrue(-20.001<=y<=20.001)
        self.assertGreater(y,0.)
    def test_no_trade(self):
        b,g=plant()
        q,y=solve_in_day(b,g,.25,np.ones(4)*50,np.ones(4)*60,np.ones(4)*100,
                           100.,100.,0.,0.,0.,0,.1,np.ones(4)*40,25.)
        self.assertEqual(y,0.)
    def test_d1_shared_schedule(self):
        b,g=plant(); n=4
        cfg=SimpleNamespace(reserve_soc_buffer_fraction=.08,reserve_sustain_hours=.5,
                            reserve_max_fraction=.5)
        paths=[dict(pv=np.ones(n)*p,dam=np.ones(n)*50,imb=np.ones(n)*75,
                    id=np.ones(n)*65,up=np.zeros(n),dn=np.zeros(n),weight=.5) for p in (25.,45.)]
        plan=solve_d1(b,g,np.ones(n)*35,np.ones(n)*50,np.ones(n)*10,np.ones(n)*10,
                      100.,100.,paths,cfg,25.)
        self.assertEqual(plan["schedule"].shape,(n*4,))
        np.testing.assert_allclose(plan["schedule"].reshape(-1,4),np.repeat(plan["schedule"][::4,None],4,axis=1))
        self.assertLessEqual(plan["cap_up"],50.0001)
        self.assertLessEqual(plan["cap_down"],50.0001)

if __name__=="__main__":
    unittest.main()
