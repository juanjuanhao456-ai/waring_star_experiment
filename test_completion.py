"""Independent invariants and known-answer recovery checks."""
import unittest
import numpy as np
import sympy as sp
from completion import (indices, moments, HankelLayout, recover,
                        alternating_completion, catalecticant_diagnostics)


class CompletionTests(unittest.TestCase):
    def test_hankel_factorization_and_multiplicity(self):
        nodes=np.array([[-.7,.2],[.6,-.8],[.2,.7]])
        weights=np.array([1.,-1.4,.9])
        layout=HankelLayout(3,3)
        h=moments(nodes,weights,6)
        V=np.array([nodes[:,0]**j*nodes[:,1]**k for j,k in layout.basis])
        np.testing.assert_allclose(layout.matrix(h),(V*weights)@V.T,atol=1e-14)
        np.testing.assert_allclose(layout.project_hankel(layout.matrix(h),h[:10]),h,atol=1e-14)

    def test_observed_entries_are_exactly_fixed(self):
        layout=HankelLayout(3,2)
        target=moments([(-.7,.2),(.6,-.8)],[1,1.4],3)
        candidate=np.random.default_rng(8).normal(size=(6,6))
        h=layout.project_hankel(candidate,target)
        np.testing.assert_array_equal(h[:len(target)],target)

    def test_oracle_recovery_real_signed_complex_shared(self):
        for nodes,weights in [
            ([(-.7,.2),(.6,-.8),(.2,.7)],[1,-1.4,.9]),
            ([(-.7,.2),(.6,-.8)],[1+.3j,1.4-.2j]),
            ([(.25,-.8),(.25,.1),(.25,.7)],[1,.7,1.3])]:
            with self.subTest(nodes=nodes):
                layout=HankelLayout(4,3)
                result=recover(layout,moments(nodes,weights,6),len(weights),moments(nodes,weights,4))
                self.assertTrue(result['success'],result['reason'])

    def test_linear_reduction_without_planted_start(self):
        layout=HankelLayout(1,1)
        target=np.array([1,0,0],dtype=complex)
        result=alternating_completion(layout,target,1,np.zeros(6))
        self.assertTrue(result['success'])
        self.assertEqual(result['recovery']['effective_terms'],1)

    def test_rank_below_known_lower_bound_not_accepted(self):
        nodes=[(-.7,.2),(.6,-.8)]
        target=moments(nodes,[1,1.4],3)
        lb,_=catalecticant_diagnostics(target,3)
        self.assertEqual(lb,2)
        layout=HankelLayout(3,2)
        result=alternating_completion(layout,target,1,np.zeros(15),max_iterations=100)
        self.assertFalse(result['success'])

    def test_coefficients_against_symbolic_expansion(self):
        x,y,z=sp.symbols('x y z')
        nodes=[(-sp.Rational(7,10),sp.Rational(1,5)),(sp.Rational(3,5),-sp.Rational(4,5))]
        weights=[sp.Rational(1),-sp.Rational(7,5)]
        polynomial=sp.Poly(sp.expand(sum(w*(x+b*y+c*z)**4 for (b,c),w in zip(nodes,weights))),x,y,z)
        actual=moments(np.array(nodes,dtype=float),np.array(weights,dtype=float),4)
        expected=[]
        for j,k in indices(4):
            multiplier=sp.factorial(4)/(sp.factorial(4-j-k)*sp.factorial(j)*sp.factorial(k))
            expected.append(complex(polynomial.coeff_monomial(x**(4-j-k)*y**j*z**k)/multiplier))
        np.testing.assert_allclose(actual,expected,atol=1e-14)

    def test_flat_matrix_not_automatically_accepted_with_wrong_data(self):
        layout=HankelLayout(3,2)
        h=moments([(-.7,.2),(.6,-.8)],[1,1.4],4)
        target=h[:10].copy();target[3]+=.1
        result=recover(layout,h,2,target)
        self.assertFalse(result['success'])


if __name__=='__main__':
    unittest.main(verbosity=2)
