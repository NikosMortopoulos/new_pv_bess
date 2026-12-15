import unittest
import numpy as np
import cvxpy as cp
from value_estimators import fit_one,value_curve,StableContextScaler
from run_native_mpc import terminal_pwl
from types import SimpleNamespace
from run_stage1_value import continuation_targets, context_at_gate

class ValueTests(unittest.TestCase):
    def test_context_aligns_gate_relative_price(self):
        env=SimpleNamespace(t=80,episode_len=96,_i0=100,
                            id_adjustment_profile_kw=np.zeros(96))
        agent=SimpleNamespace(env=env,battery_cfg=SimpleNamespace(p_pcs_kw=100.),
            forecast_cache={(100,80):(np.arange(80.,96.),np.zeros(16))},
            _day_ahead_schedule=np.zeros(96),_d1_cap_up_kw=0.,_d1_cap_down_kw=0.,
            _day_ahead_context_chunks=lambda obs: np.zeros((96,8)))
        z=context_at_gate(agent,{"physical":np.zeros(24)},88)
        self.assertAlmostEqual(z[8],np.mean(np.arange(88.,96.))/100.)
        self.assertAlmostEqual(z[9],.88)
        self.assertAlmostEqual(z[10],.95)
    def test_near_constant_scaling(self):
        X=np.array([[.5,0.,.1],[.5+1e-10,.002,.2],[.5-1e-10,.001,.3]])
        scaler=StableContextScaler().fit(X)
        Z=scaler.transform(np.array([[.8,100.,100.]]))
        self.assertEqual(Z[0,0],0.)
        self.assertTrue(np.all(np.abs(Z)<=5.))
    def test_small_variance_shift_is_finite(self):
        rng=np.random.default_rng(42)
        X=np.column_stack([rng.uniform(.1,.9,200),.5+rng.normal(0,1e-10,200),rng.uniform(size=200)])
        y=30*X[:,0]+4*X[:,2]
        V=X[:10].copy(); V[:,1]=.9
        for name in ("linear","pwl","concave","mlp"):
            _,model=fit_one(name,X,y)
            pred=model.predict(V)
            self.assertTrue(np.isfinite(pred).all())
            self.assertLess(float(np.max(np.abs(pred))),300.)
    def test_return_indexing(self):
        np.testing.assert_allclose(continuation_targets([1,2,3],49,50),[5.5,4.5,2.5,-.5])
    def test_concavity(self):
        rng=np.random.default_rng(7)
        X=rng.uniform(size=(200,4)); y=10*X[:,0]-6*X[:,0]**2+X[:,1]
        _,model=fit_one("concave",X,y)
        k,v=value_curve(model,np.array([.1,.2,.3]),5,95,100)
        self.assertTrue(np.all(np.diff(np.diff(v)/np.diff(k))<=1e-8))
    def test_linear_in_soc(self):
        rng=np.random.default_rng(7)
        X=rng.uniform(size=(200,4)); y=10*X[:,0]+X[:,1]
        _,model=fit_one("linear",X,y)
        k,v=value_curve(model,np.array([.1,.2,.3]),5,95,100)
        self.assertTrue(np.allclose(np.diff(v)/np.diff(k),np.diff(v)[0]/np.diff(k)[0]))
    def test_pwl_exact_nonconcave(self):
        e=cp.Variable()
        obj,con=terminal_pwl(e,[0.,1.,2.],[10.,0.,10.])
        problem=cp.Problem(cp.Maximize(obj),con+[e==1.])
        problem.solve(solver="HIGHS")
        self.assertEqual(problem.status,cp.OPTIMAL)
        self.assertAlmostEqual(problem.value,0.,places=5)
    def test_pwl_interpolation(self):
        e=cp.Variable()
        obj,con=terminal_pwl(e,[0.,1.,2.],[10.,0.,10.])
        problem=cp.Problem(cp.Maximize(obj),con+[e==.5])
        problem.solve(solver="HIGHS")
        self.assertAlmostEqual(problem.value,5.,places=5)

if __name__=="__main__":
    unittest.main()
