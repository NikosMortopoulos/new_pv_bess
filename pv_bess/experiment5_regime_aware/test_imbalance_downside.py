import unittest
import numpy as np
from imbalance_downside import downside_statistics, directional_penalties


class TestDownside(unittest.TestCase):
    def test_asymmetric(self):
        s=downside_statistics([0.],[[.8,.2]],[[-100.],[50.]])
        np.testing.assert_allclose(s,[[.8,.2,80.,10.]])
        np.testing.assert_allclose(directional_penalties(s,25.,25.,1.),[[125.,40.]])

    def test_no_reward_or_loss_at_zero(self):
        s=downside_statistics([50.],[[1.]],[[-50.]])
        np.testing.assert_allclose(s,[[0.,0.,0.,0.]])
        np.testing.assert_allclose(directional_penalties(s,25.,25.,1.),[[25.,25.]])

    def test_brute_force_mixture(self):
        rng=np.random.default_rng(42)
        samples=[rng.normal(i*80,50,100) for i in [-1,0,1]]
        dam=rng.normal(50,90,20)
        p=rng.dirichlet([1,1,1],size=len(dam))
        ref=[]
        for d,pr in zip(dam,p):
            row=np.zeros(4)
            for x,w in zip(samples,pr):
                x=x+d
                row+=w*np.array([(x<0).mean(),(x>0).mean(),
                                 np.maximum(-x,0).mean(),np.maximum(x,0).mean()])
            ref.append(row)
        np.testing.assert_allclose(downside_statistics(dam,p,samples),ref,atol=1e-10)

    def test_invalid_penalty(self):
        with self.assertRaises(ValueError):
            directional_penalties([[0.,0.,0.,0.]],0.,25.,1.)
        with self.assertRaises(ValueError):
            downside_statistics([0.],[[.1]],[[-20.]])


if __name__=="__main__":
    unittest.main()
