import unittest
import numpy as np
from temporal_replay import group_shapley,quantile
class TestV3(unittest.TestCase):
    def test_group_interaction(self):
        class Model:
            def predict(self,X): return X[:,0]*X[:,1]+2*X[:,2]
        X=np.array([[.4,.5,.1],[4.,3.,5.],[-3.,2.,-4.]])
        base,phi,total=group_shapley(Model(),X,{'a':[0],'b':[1],'c':[2]},np.zeros(3))
        np.testing.assert_allclose(base+phi.sum(1),total,atol=1e-14)
        np.testing.assert_allclose(phi[0],[.1,.1,.2],atol=1e-14)
        np.testing.assert_allclose(total,[.4,1.2,-1.2])
    def test_quantile(self):
        self.assertEqual(quantile(np.arange(19)),17)
        self.assertTrue(np.isinf(quantile([1,2,3])))
    def test_anchor(self):
        base,phi,total=group_shapley(None,np.empty((5,0)),{},np.empty(0))
        self.assertEqual(phi.shape,(5,0)); np.testing.assert_equal(total,0)
