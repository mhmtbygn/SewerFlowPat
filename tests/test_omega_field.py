import unittest
import numpy as np
import pandas as pd
from src import connectome as cn
from src import omega_field as o
from src.data import circle


class TestOmegaXAI(unittest.TestCase):
    def test_area_width_identity(self):
        """Lemma 1: dA/dh = T for the circular section."""
        h = np.linspace(0.01, 0.99, 200)
        dA = (circle(h + 1e-7)[0] - circle(h - 1e-7)[0]) / 2e-7
        np.testing.assert_allclose(dA, circle(h)[2], rtol=1e-6)

    def test_memberships_bounded(self):
        """Proposition S8: every operator membership lies in [0, 1] and at most one codon per field."""
        rng = np.random.default_rng(1)
        x = np.cumsum(rng.normal(size=5000))
        mu = cn.operators(x, 2, 1.0)
        self.assertTrue(np.all((mu >= 0) & (mu <= 1)))
        st = cn.codon_states({"H": x}, 2, {"H": 1.0})
        self.assertTrue(set(np.unique(st[:, 0])) <= set(range(6)))
        self.assertTrue(np.all(st[:, 2] == -1))  # unobserved field is masked

    def test_codon_operators(self):
        """A clean rise gives UP, a clean fall gives DOWN, a reversal gives PEAK one lag later."""
        up = np.arange(30.0) * 10
        self.assertEqual(cn.codon_states({"H": up}, 1, {"H": 1.0})[10, 0], 1)
        self.assertEqual(cn.codon_states({"H": -up}, 1, {"H": 1.0})[10, 0], 2)
        tri = np.r_[np.arange(10.0), 8 - np.arange(9.0)] * 4
        st = cn.codon_states({"H": tri}, 1, {"H": 1.0})[:, 0]
        self.assertIn(3, st[9:12])

    def test_bounded_correction(self):
        """Theorem 3 (i): the estimate stays within exp(+-1.2) of the scaled anchor."""
        rng = np.random.default_rng(2)
        n = 3000
        h = rng.uniform(0.1, 0.8, n)
        F = pd.DataFrame({"h_D": h, "R_D": circle(h)[1], "T_D": circle(h)[2],
                          "break_max_15": rng.uniform(0, 0.05, n), "break_std_60": rng.uniform(0, 0.02, n)})
        fam = {"geometry": ["h_D", "R_D", "T_D"], "break": ["break_max_15", "break_std_60"]}
        m_ = o.manning(h, "E")[3]
        v = m_ * np.exp(rng.normal(0, 2.0, n))  # extreme departures force clipping
        mdl = o.OmegaXAI("E", ["geometry", "break"], max_iter=50).fit(F, v, fam)
        r = mdl.predict(F) / (mdl.scale * m_)
        self.assertTrue(np.all(r <= np.exp(1.2) + 1e-9) and np.all(r >= np.exp(-1.2) - 1e-9))

    def test_shape_beyond_training(self):
        """Theorem 3 (ii): beyond all depth thresholds the ratio to the anchor is constant."""
        rng = np.random.default_rng(3)
        h = rng.uniform(0.1, 0.4, 2000)
        F = pd.DataFrame({"h_D": h, "R_D": circle(h)[1], "T_D": circle(h)[2]})
        fam = {"geometry": ["h_D", "R_D", "T_D"]}
        v = o.manning(h, "E")[3] * (1 + 0.3 * np.sin(20 * h))
        mdl = o.OmegaXAI("E", ["geometry"], max_iter=100).fit(F, v, fam)
        hx = np.linspace(0.42, 0.48, 20)  # above training, below half-full (all geometry inputs monotone)
        Fx = pd.DataFrame({"h_D": hx, "R_D": circle(hx)[1], "T_D": circle(hx)[2]})
        r = mdl.predict(Fx) / o.manning(hx, "E")[3]
        self.assertLess(np.ptp(r), 1e-12)

    def test_conformal_coverage(self):
        """Proposition 2: exchangeable synthetic residuals give at least nominal coverage on average."""
        rng = np.random.default_rng(4)
        n = 20000
        F = pd.DataFrame({"edge_15": rng.normal(size=n)})
        p = np.exp(rng.normal(size=n))
        v = p * np.exp(rng.normal(0, 0.2, n))
        lo, hi, _ = o.conformal(F.iloc[:10000], v[:10000], p[:10000], F.iloc[10000:], p[10000:], "E", 1.0)
        cov = np.mean((v[10000:] >= lo) & (v[10000:] <= hi))
        self.assertGreater(cov, 0.88)


if __name__ == "__main__":
    unittest.main()
