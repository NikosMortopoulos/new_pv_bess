import unittest
import numpy as np
from parameter_rl import ACTIONS,BASE,VECTORS,TAIL,ParameterQ,candidates

class TestParameterRL(unittest.TestCase):
    def test_grid(self):
        self.assertEqual(len(VECTORS),108)
        self.assertEqual(len(set(VECTORS)),108)
        self.assertEqual(VECTORS[0],BASE)
        self.assertEqual(ACTIONS[0]["midnight"],TAIL)
    def test_balanced_sampling(self):
        count=np.zeros(108,int);rng=np.random.default_rng(42)
        for _ in range(54):
            ids=candidates(count,rng,2)
            self.assertEqual(ids[0],0);self.assertEqual(len(set(ids)),3)
            count[ids]+=1
        self.assertTrue((count[1:]>=1).all())
        self.assertLessEqual(count[1:].max()-count[1:].min(),1)
    def test_finite_horizon_and_restore(self):
        # Constant reward: no exploding recursive target. Horizon 1 sees only r.
        rows=[]
        for i in range(4):
            for a in range(108):
                rows.append(dict(action=a,state=[0.,0.],next_state=[0.,0.],
                                 reward_eur=100.,pair_id=str(i)))
        q=ParameterQ(2);q.fit(rows,3)
        for h in range(1,4):
            self.assertAlmostEqual(q.values([0.,0.],h)[0],100*h,delta=2.)
            self.assertEqual(q.act([0.,0.],h),0)
        restored=ParameterQ.restore(q.state())
        np.testing.assert_allclose(restored.values([0.,0.],3),q.values([0.,0.],3))
    def test_terminal_rows_and_support(self):
        q=ParameterQ(1)
        rows=[dict(action=0,state=[0.],next_state=None,reward_eur=100.,pair_id="a"),
              dict(action=1,state=[0.],next_state=[0.],reward_eur=200.,pair_id="a")]
        q.fit(rows,2)
        self.assertEqual(q.act([0.],1),0) # pair support threshold
        self.assertEqual(sum(q.supported()),1)
        self.assertTrue(np.isfinite(q.values([0.],2)).all())

if __name__=="__main__":unittest.main()
