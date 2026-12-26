import unittest
import numpy as np
from differentiable_values import decision_layer,decision_loss,rank_loss,decode_curve

class GradientTests(unittest.TestCase):
    def test_inventory_gradient(self):
        energy=np.array([53.75,295.625,537.5,779.375,1021.25])
        raw=np.array([[.9,-1.,-.7,-.5]])
        target=np.array([[-85.,-24.,0.,12.,-5.]])
        prices=np.array([.03,.10,.15,.20])
        _,g=decision_loss(raw,target,energy,prices)
        for i in range(raw.shape[1]):
            x=raw.copy();x[0,i]+=1e-5
            plus=decision_loss(x,target,energy,prices)[0]
            x[0,i]-=2e-5
            minus=decision_loss(x,target,energy,prices)[0]
            self.assertAlmostEqual((plus-minus)/2e-5/100,g[0,i],places=6)
        pred=decode_curve(raw,energy)[0]
        self.assertTrue(np.all(np.diff(np.diff(pred[0])/np.diff(energy))<=1e-12))
        e,obj,_,_=decision_layer(energy,pred,prices)
        grid=np.linspace(energy[0],energy[-1],50001)
        ref=(energy[0]+energy[-1])/2
        for i,p in enumerate(prices):
            brute=np.interp(grid,energy,pred[0])-p*(grid-ref)-.5*.00035*(grid-ref)**2
            self.assertAlmostEqual(obj[0,i],brute.max(),places=5)

    def test_ranking_gradient(self):
        pred=np.array([[3.],[9.],[-5.]])
        target=np.array([[5.],[-3.],[10.]])
        _,g=rank_loss(pred,target,[np.arange(3)])
        for i in range(3):
            x=pred.copy();x[i,0]+=1e-5
            plus=rank_loss(x,target,[np.arange(3)])[0]
            x[i,0]-=2e-5
            minus=rank_loss(x,target,[np.arange(3)])[0]
            self.assertAlmostEqual((plus-minus)/2e-5/100,g[i,0],places=8)
if __name__=="__main__":unittest.main()
