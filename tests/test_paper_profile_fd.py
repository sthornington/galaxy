"""Independent manufactured-field checks; not paper/PDE acceptance."""

import importlib.util
import json
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest

import numpy as np

_SPEC = importlib.util.spec_from_file_location(
    "paper_profile_fd", Path(__file__).resolve().parents[1] / "scripts/paper_profile_fd.py")
fd = importlib.util.module_from_spec(_SPEC)
sys.modules[_SPEC.name] = fd
_SPEC.loader.exec_module(fd)
Q = np.longdouble
HAS_QUAD = np.finfo(Q).nmant >= 112 and np.finfo(Q).maxexp >= 16384


class Manufactured:
    def __init__(self, mode="polynomial", dtype=Q):
        self.parameters = SimpleNamespace(h=Q('.005'), j0=Q('.05'), sigma=Q('.004'), Lambda=Q(3))
        self.y_max, self.mode, self.dtype = Q('4.1'), mode, dtype
        self.calls = 0

    def evaluate(self, Y, eta):
        self.calls += 1
        if np.asarray(Y).dtype != np.dtype(Q) or np.asarray(eta).dtype != np.dtype(Q):
            raise AssertionError("Sampler downcast query coordinates")
        y, e = np.asarray(Y)[:,None], np.asarray(eta)[None,:]
        if self.mode == "constant":
            Phi = np.ones((len(Y),len(eta)), dtype=Q)
            U, Pi = np.zeros_like(Phi), np.full_like(Phi, Q(2))
        else:
            Phi = 1+y/10+y*y/20+e*e/30+y*e/40
            U = Q('.2')+e/3+y/5+y*y/7+y*e/11+e*e/13
            Pi = 2+y/3+y*y/5+e/7+e*e/11+y*e/13
        values = {name: np.asarray(value, dtype=self.dtype)
                  for name,value in (("Phi",Phi),("U",U),("Pi",Pi))}
        # Poison all solver derivative/average data; the checker must ignore it.
        for name in ("Phi_Y","Phi_YY","Phi_eta","U_Y","U_YY","U_eta","Pi_Y","Pi_eta","avg_U","avg_U_eta"):
            values[name] = np.full_like(values["Phi"], Q('nan'))
        values["F"] = np.zeros_like(values["Phi"])
        return values


class StencilTests(unittest.TestCase):
    def test_polynomials_through_degree_eight_and_dtype_preservation(self):
        x, step = Q('.3'), Q('.01')
        nodes = x+step*np.arange(-4,5,dtype=Q)
        tolerance = Q('1e-26') if HAS_QUAD else Q('1e-12')
        for degree in range(9):
            values = nodes**degree
            for order in (1,2):
                result = fd.derivative8(values, step, order)
                self.assertEqual(np.asarray(result).dtype, np.dtype(Q))
                exact = (Q(0) if degree<order else Q(degree)*x**(degree-1) if order==1
                         else Q(degree*(degree-1))*x**(degree-2))
                self.assertLess(abs(result-exact), tolerance)
        constant = np.full((9,3), Q('1e30'), dtype=Q)
        self.assertTrue(np.all(fd.derivative8(constant, step, 2)==0))

    @unittest.skipUnless(HAS_QUAD, "Genuine binary128 required")
    def test_eighth_order_refinement_for_nonpolynomial(self):
        errors = {1:[],2:[]}
        for step in (Q('.2'),Q('.1')):
            samples = np.exp(Q('.3')+step*np.arange(-4,5,dtype=Q))
            for order in (1,2):
                errors[order].append(abs(fd.derivative8(samples,step,order)-np.exp(Q('.3'))))
        for values in errors.values():
            self.assertGreater(values[0]/values[1], Q(240))
            self.assertLess(values[0]/values[1], Q(275))

    def test_stencil_rejects_bad_inputs(self):
        for samples, step, order in (([1]*8,1,1), (np.ones(9),0,1),
                                     (np.ones(9),1,3), (np.full(9,np.nan),1,1)):
            with self.assertRaises(ValueError):
                fd.derivative8(samples,step,order)


@unittest.skipUnless(HAS_QUAD, "Genuine binary128 required")
class ValueDiagnosticsTests(unittest.TestCase):
    def test_independent_radial_quadrature_moments_binary128(self):
        nodes, weights = fd.gauss_nodes(16)
        self.assertEqual(nodes.dtype, np.dtype(Q))
        for degree in range(25):
            actual = fd._sum(weights*nodes**degree)
            self.assertLess(abs(actual-1/Q(degree+1)), Q('5e-32'))

    def test_polynomial_original_equation_terms_and_radial_averages(self):
        solution = Manufactured()
        result = fd.diagnose_values(solution,[Q('.5'),Q('1.2')],[Q('-.2'),Q('.3')],
                                    Q('.02'),Q('1e-4'),16)
        self.assertEqual(solution.calls,3)
        p=solution.parameters
        A,D=Q('.5')+p.h,Q('.5')-p.h
        for point in result["per_point"]:
            y,e=point["Y"],point["eta"]
            Phi=1+y/10+y*y/20+e*e/30+y*e/40
            Py=Q(1)/10+y/10+e/40; Pyy=Q(1)/10; Pe=e/15+y/40
            U=Q('.2')+e/3+y/5+y*y/7+y*e/11+e*e/13
            Uy=Q(1)/5+2*y/7+e/11; Uyy=Q(2)/7; Ue=Q(1)/3+y/11+2*e/13
            Pi=2+y/3+y*y/5+e/7+e*e/11+y*e/13
            Piy=Q(1)/3+2*y/5+e/13; Pie=Q(1)/7+2*e/11+y/13
            avg=Q('.2')+e/3+y/10+y*y/21+y*e/22+e*e/13
            avge=Q(1)/3+y/22+2*e/13
            d,L=1-e*e,1-2*p.h*e*e
            W=1-2*D*e*avg-d*avge;Hc=D*e+d*U
            Hstar=D*e+d*(4*e+p.j0)
            zeta=-L*Hstar/(Hstar*Hstar+p.sigma*p.sigma)
            expected_a=[-2*L*p.Lambda*(y*Pyy+2*Py)/Phi,W*(1+y*Py/Phi),
                        p.h*(1-2*e*U),Hc*(p.Lambda*zeta+Pe/Phi)]
            expected_n=[-2*L*p.Lambda*(y*Uyy+Uy),W*y*Uy,A*(1-2*e*U)*U,
                        Hc*Ue,d*Pie,-4*A*e*Pi,-2*e*y*Piy]
            self.assertLess(abs(point["avg_U"]-avg),Q('1e-30'))
            self.assertLess(abs(point["avg_U_eta"]-avge),Q('1e-28'))
            for name,expected in (("angular",expected_a),("axial",expected_n)):
                actual=list(point[name]["terms"].values())
                self.assertTrue(all(np.asarray(v).dtype==np.dtype(Q) for v in actual))
                self.assertLess(max(abs(a-b) for a,b in zip(actual,expected)),Q('2e-25'))
                self.assertLess(abs(point[name]["residual"]-sum(expected)),Q('2e-25'))
        self.assertFalse(result["full_ns_evaluated"])
        self.assertFalse(result["solution_derivative_arrays_used"])

    def test_underflowed_F_does_not_zero_angular_residual(self):
        solution=Manufactured("constant")
        result=fd.diagnose_values(solution,[Q('.5')],[Q(0),Q('.2')])
        center=result["per_point"][0]
        self.assertEqual(center["angular"]["residual"],1+solution.parameters.h)
        self.assertGreater(result["angular_max_relative"],Q('.5'))
        self.assertFalse(result["physical_F_used"])
        other=result["per_point"][1]
        expected=-4*(Q('.5')+solution.parameters.h)*Q('.2')*2
        self.assertEqual(other["axial"]["residual"],expected)

    def test_rejects_fp64_source_not_merely_promotes_it(self):
        with self.assertRaises(ValueError):
            fd.diagnose_values(Manufactured(dtype=np.float64),[Q('.5')],[Q(0)])

    def test_all_stencils_checked_before_call_and_shape_finite_positive_checks(self):
        for Y,e in (([Q('.01')],[0]),([4.09],[0]),([1],[1]),([1],[-1]),([1],[Q('nan')])):
            solution=Manufactured()
            with self.assertRaises(ValueError):
                fd.diagnose_values(solution,Y,e)
            self.assertEqual(solution.calls,0)
        class Broken(Manufactured):
            def evaluate(self,Y,eta):
                result=super().evaluate(Y,eta)
                result["Phi"][0,0]=0
                return result
        with self.assertRaises(ValueError):
            fd.diagnose_values(Broken(),[1],[0])
        class BadShape(Manufactured):
            def evaluate(self,Y,eta):
                result=super().evaluate(Y,eta)
                result["Pi"]=result["Pi"].ravel()
                return result
        with self.assertRaises(ValueError):
            fd.diagnose_values(BadShape(),[1],[0])

    def test_refinement_report_and_json_do_not_downcast(self):
        report=fd.diagnose_refinements(Manufactured(),[Q('.5')],[Q('.1')],16)
        self.assertEqual(report["coarse"]["step_Y"],Q('.02'))
        self.assertEqual(report["fine"]["step_Y"],Q('.01'))
        self.assertFalse(report["acceptance_claim"])
        encoded=fd.json_safe(report)
        self.assertIsInstance(encoded["fine"]["angular_max_abs"],str)
        self.assertEqual(Q(encoded["fine"]["angular_max_abs"]),report["fine"]["angular_max_abs"])
        json.dumps(encoded,allow_nan=False)
        tiny=Q('1e-1000')
        self.assertEqual(Q(fd.json_safe(tiny)),tiny)


if __name__=="__main__":
    unittest.main()
