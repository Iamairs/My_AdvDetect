import unittest
import numpy as np
import torch
from scipy.optimize import minimize
from research.r010_conditional_innovation.geometry import minimum_wrong_output_scores


class OutputGeometryTests(unittest.TestCase):
    def test_minimum_whitened_error_matches_independent_constrained_optimization(self):
        center=np.array([3.,1.,-2.]);cov=np.array([[2.,.3,.1],[.3,1.,.2],[.1,.2,1.5]])
        values=minimum_wrong_output_scores(torch.tensor(center[None]),torch.tensor(cov),torch.tensor([0]))
        precision=np.linalg.inv(cov);solutions=[]
        for target in [1,2]:
            def objective(v):r=v-center;return r@precision@r/3
            constraint={'type':'ineq','fun':lambda v,c=target:v[c]-v[0]}
            result=minimize(objective,center,method='SLSQP',constraints=[constraint],options={'ftol':1e-12,'maxiter':200})
            self.assertTrue(result.success);solutions.append(result.fun)
        self.assertAlmostEqual(float(values['residual_white'][0]),min(solutions),places=8)
        already_wrong=minimum_wrong_output_scores(torch.tensor([[1.,3.,-2.]]),torch.eye(3),torch.tensor([0]))
        self.assertEqual(float(already_wrong['residual_mse'][0]),0.)
        self.assertEqual(float(already_wrong['residual_white'][0]),0.)


if __name__=='__main__':unittest.main()
