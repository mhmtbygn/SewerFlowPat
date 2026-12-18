import unittest
import numpy as np, pandas as pd
from src.data import circle
from src.inverse import mass, roots, inverse
from src.atlas import balance, dna
from src.models import features, calibrate, omega
from src.field import windows


class Tests(unittest.TestCase):
    def test_area(self):
        x = np.linspace(0.002, 0.998, 100)
        a, r, T, *_ = circle(x)
        np.testing.assert_allclose(
            (circle(x + 1e-6)[0] - circle(x - 1e-6)[0]) / 2e-6, T, rtol=1e-6
        )
        np.testing.assert_allclose(a + circle(1 - x)[0], np.pi / 4)

    def test_limits(self):
        self.assertEqual(circle(0)[0], 0)
        self.assertAlmostEqual(circle(1)[0], np.pi / 4)
        self.assertAlmostEqual(circle(1e-12)[0] / 1e-18, 4 / 3, places=8)
        with self.assertRaises(ValueError):
            circle(-0.01)

    def test_mass(self):
        B = np.array([[1.0, -1], [-1, 1]])
        p, Z, e = mass(B, np.array([1.0, -1]))
        self.assertLess(e, 1e-12)
        self.assertLess(np.linalg.norm(B @ Z), 1e-12)
        self.assertGreater(mass(B, np.array([1, 1]))[2], 1)

    def test_class(self):
        for c, k in [
            ((1, -3, 2), "pair"),
            ((1, 2, 1), "double"),
            ((1, 0, 1), "complex"),
            ((0, 0, 0), "any"),
            ((0, 1, 1), "linear"),
            ((0, 0, 1), "none"),
        ]:
            self.assertEqual(roots(*c)[0], k)

    def test_split_merge(self):
        self.assertAlmostEqual(balance([1, 2], [2], 1), 0)
        self.assertAlmostEqual(balance([3], [1, 2], 0), 0)

    def test_motifs(self):
        X = np.zeros((24, 2, 5))
        self.assertFalse(dna(X)[0].any())
        X[12:] = 1
        u = dna(X)[0]
        self.assertEqual(u[12, 0, 0, 4], 1)
        self.assertTrue((u <= 1).all() and (u >= 0).all())

    def test_projection(self):
        r = np.array([1, 5, 7])
        self.assertAlmostEqual((r @ r), 3 * r.mean() ** 2 + sum((r - r.mean()) ** 2))

    def test_causality(self):
        df = pd.DataFrame(dict(h=np.arange(40) * 0.001 + 0.1, v=1, q=1))
        H = windows(df)[1]
        df.loc[30:, "h"] = 0.3
        df.loc[:, "v"] = 5
        np.testing.assert_array_equal(H[:14], windows(df)[1][:14])

    def test_distill(self):
        f = features(np.ones((20, 17)) * 0.3, "E")
        b = calibrate(f, f["m"] * 1.1, 0)
        np.testing.assert_allclose(omega(f, 0, b), 1.1 * f["m"])

    def test_inverse(self):
        a = inverse(17, 41)
        self.assertTrue(a["success"])
        self.assertLess(a["mass"], 1e-12)
        self.assertLess(a["rmse"], 0.003)
