"""Checks of the state-gated configuration."""
import math
import unittest

import numpy as np
import pandas as pd

from src import adaptive as ad


class AdaptiveTests(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(2026)

    def test_simplex_weights_recover_convex_mixture(self):
        G = self.rng.normal(size=(4000, 4)) * 0.2
        w_true = np.array([0.55, 0.0, 0.30, 0.15])
        y = G @ w_true
        w = ad.simplex_weights(G, y, self.rng.uniform(0.5, 2, 4000))
        np.testing.assert_allclose(w, w_true, atol=1e-6)
        self.assertAlmostEqual(w.sum(), 1.0, places=12)

    def test_simplex_weights_match_grid_search(self):
        G = self.rng.normal(size=(500, 2))
        y = 1.7 * G[:, 0] - 0.4 * G[:, 1] + self.rng.normal(size=500)
        wt = self.rng.uniform(0.1, 3, 500)
        w = ad.simplex_weights(G, y, wt)
        grid = np.linspace(0, 1, 100001)
        loss = [(wt * (y - a * G[:, 0] - (1 - a) * G[:, 1]) ** 2).sum() for a in grid[::100]]
        self.assertTrue(np.all(w >= 0))
        self.assertAlmostEqual(w[0], grid[::100][int(np.argmin(loss))], delta=2e-3)

    def test_gate_stays_inside_expert_envelope_and_bound(self):
        n = 3000
        G = np.clip(self.rng.normal(size=(n, 3)), -ad.CLIP, ad.CLIP)
        y = self.rng.normal(size=n)
        reg = self.rng.integers(0, 6, n)
        h = self.rng.uniform(0.1, 1.0, n)
        gate = ad.StateGate(["a", "b", "c"], min_cell=100, offset=False).fit(G, y, np.ones(n), reg, h)
        g = gate.log_correction(G, reg, h)
        self.assertTrue(np.all(np.abs(g) <= ad.CLIP))
        self.assertTrue(np.all(g <= G.max(1) + 1e-12) and np.all(g >= G.min(1) - 1e-12))
        shifted = ad.StateGate(["a", "b", "c"], min_cell=100).fit(G, y + 5.0, np.ones(n), reg, h)
        self.assertAlmostEqual(shifted.b, shifted.max_offset)
        self.assertTrue(np.all(np.abs(shifted.log_correction(3 * G, reg, h)) <= ad.CLIP))
        W = gate.weights(reg, h)
        np.testing.assert_allclose(W.sum(1), 1.0, atol=1e-12)
        self.assertTrue(np.all(W >= 0))

    def test_gate_selects_expert_by_state(self):
        n = 4000
        reg = self.rng.integers(0, 3, n)
        h = self.rng.uniform(0.1, 1.0, n)
        G = self.rng.normal(size=(n, 2)) * 0.3
        y = np.where(reg == 2, G[:, 1], G[:, 0])
        gate = ad.StateGate(["geometry", "motif"], min_cell=100, n0=0.0, offset=False).fit(G, y, np.ones(n), reg, h)
        for cell, rec in gate.table.items():
            expected = [0.0, 1.0] if cell // 2 == 2 else [1.0, 0.0]
            np.testing.assert_allclose(rec["w"], expected, atol=1e-6)

    def test_small_cells_use_pooled_weights(self):
        n = 600
        reg = np.r_[np.zeros(590, int), np.ones(10, int)]
        h = np.full(n, 0.5)
        G = self.rng.normal(size=(n, 2))
        y = G[:, 0]
        gate = ad.StateGate(["a", "b"], min_cell=200).fit(G, y, np.ones(n), reg, h)
        self.assertFalse(gate.table[2]["own"])
        np.testing.assert_allclose(gate.table[2]["w"], gate.pooled)

    def test_area_factor_recovers_depth_dependence(self):
        h = self.rng.uniform(0.1, 0.9, 20000)
        A = 0.8 * h ** 1.4
        v = self.rng.uniform(0.3, 1.5, 20000)
        kappa = 0.95 + 0.3 * h
        q = 1000 * kappa * A * v
        m = ad.area_factor_fit(h, q, v, A)
        np.testing.assert_allclose(ad.area_factor(np.array([0.3, 0.5, 0.7]), m), [1.04, 1.10, 1.16], atol=5e-3)
        self.assertAlmostEqual(float(ad.area_factor(5.0, m)), m["kappa"][-1])
        self.assertAlmostEqual(float(ad.area_factor(0.0, m)), m["kappa"][0])

    def test_discharge_range_limit(self):
        q = ad.discharge(np.array([1.0, 3.0]), np.array([0.5, 1.2]), np.array([1.0, 1.5]),
                         dict(h=[0.5], kappa=[1.2]), 2500.0)
        np.testing.assert_allclose(q, [1200.0, 2500.0])

    def test_local_offset_recovers_scale_change(self):
        n = 5000
        G = self.rng.normal(size=(n, 2)) * 0.1
        y = 0.08 + 0.7 * G[:, 0] + 0.3 * G[:, 1]
        gate = ad.StateGate(["a", "b"], min_cell=10 ** 9).fit(G, y, np.ones(n), np.zeros(n, int), np.ones(n))
        self.assertAlmostEqual(gate.b, 0.08, places=6)
        np.testing.assert_allclose(gate.pooled, [0.7, 0.3], atol=1e-6)

    def test_cell_weights_shrink_towards_pooled(self):
        n = 2000
        reg = np.r_[np.zeros(1500, int), np.ones(500, int)]
        G = self.rng.normal(size=(n, 2))
        y = np.where(reg == 1, G[:, 1], G[:, 0])
        gate = ad.StateGate(["a", "b"], min_cell=100, n0=500.0, offset=False).fit(G, y, np.ones(n), reg, np.ones(n))
        lam = 500 / (500 + 500.0)
        np.testing.assert_allclose(gate.table[2]["w"], lam * np.array([0.0, 1.0]) + (1 - lam) * gate.pooled, atol=1e-6)

    def test_range_guard(self):
        g = ad.range_guard(np.array([0.3, 0.3, 0.3]), np.array([0.1, 0.1, 0.1]), np.array([0.05, 0.5, 1.5]), 0.1, 1.0)
        np.testing.assert_allclose(g, [0.1, 0.3, 0.1])

    def test_acceptance_rule(self):
        self.assertTrue(ad.accept([0.098, 0.097], [0.10, 0.10]))
        self.assertFalse(ad.accept([0.098, 0.0995], [0.10, 0.10]))
        self.assertFalse(ad.accept(0.2, 0.1))
        self.assertTrue(ad.accept(0.099, 0.1))

    def test_conformal_rank_is_exact(self):
        s = np.arange(1, 100)
        self.assertEqual(ad.conformal_rank(s, 0.1), 90)
        self.assertTrue(math.isinf(ad.conformal_rank(np.arange(5), 0.1)))

    def test_block_width_rank_and_fallback(self):
        t = pd.date_range("2020-01-01", periods=40 * 60, freq="3min")     # 40 blocks of 3 h
        scores = np.repeat(np.arange(1, 41), 60).astype(float)
        out = ad.block_width(scores, t)
        self.assertEqual((out["blocks"], out["rank"], out["finite_rank"]), (40, 37, True))
        self.assertEqual(out["width"], 37.0)
        few = ad.block_width(scores[:300], t[:300])
        self.assertFalse(few["finite_rank"])
        self.assertEqual(few["width"], 5.0)
        self.assertAlmostEqual(few["attained_level"], 5 / 6)

    def test_block_width_covers_each_calibration_block(self):
        t = pd.date_range("2020-01-01", periods=2000, freq="3min")
        s = np.abs(self.rng.normal(size=2000))
        blocks = pd.Series(s, index=t).groupby(t.floor("3h"))
        per = [np.sort(x.values)[int(math.ceil(0.9 * len(x))) - 1] for _, x in blocks]
        for _, x in blocks:
            q = np.sort(x.values)[int(math.ceil(0.9 * len(x))) - 1]
            self.assertGreaterEqual(np.mean(x.values <= q), 0.9)
        self.assertIn(ad.block_width(s, t)["width"], per)

    def test_adaptive_batches_use_past_scores_only(self):
        tc = pd.date_range("2020-01-01", periods=2000, freq="3min")
        tn = pd.date_range(tc[-1] + pd.Timedelta("3min"), periods=1500, freq="3min")
        sc, sn = np.abs(self.rng.normal(size=2000)), np.abs(self.rng.normal(size=1500))
        a = ad.adaptive_batches(sc, tc, sn, tn)
        sn2 = sn.copy()
        cut = 900
        sn2[cut:] *= 50
        b = ad.adaptive_batches(sc, tc, sn2, tn)
        first_changed_batch = tn[cut].floor("6h")
        same = tn <= first_changed_batch + pd.Timedelta("6h") - pd.Timedelta("3min")
        np.testing.assert_allclose(a.width[same], b.width[same])
        self.assertGreater(b.width.iloc[-1], a.width.iloc[-1])

    def test_adaptive_batches_widen_after_misses(self):
        tc = pd.date_range("2020-01-01", periods=3000, freq="3min")
        tn = pd.date_range(tc[-1] + pd.Timedelta("3min"), periods=6000, freq="3min")
        sc = np.abs(self.rng.normal(size=3000))
        sn = 2.0 * np.abs(self.rng.normal(size=6000))
        out = ad.adaptive_batches(sc, tc, sn, tn)
        cover_late = np.mean(sn[3000:] <= out.width.values[3000:])
        static = np.mean(sn[3000:] <= ad.conformal_rank(sc))
        self.assertGreater(cover_late, static + 0.1)

    def test_interval_and_point_scores(self):
        s = ad.interval_scores(np.array([1.0, 2.0, 5.0]), np.array([0.5, 2.5, 4.0]), np.array([1.5, 3.5, 6.0]))
        self.assertAlmostEqual(s["coverage"], 2 / 3)
        self.assertAlmostEqual(s["mean_width"], 4 / 3)
        self.assertAlmostEqual(s["winkler"], (1 + (1 + 20 * 0.5) + 2) / 3)
        p = ad.point_scores(np.array([1.0, 2.0, 3.0]), np.array([1.0, 2.0, 6.0]))
        self.assertAlmostEqual(p["RMSE"], math.sqrt(3))
        self.assertAlmostEqual(p["total_pct"], 50.0)

    def test_joint_weights_and_loss(self):
        v, q = np.array([1.0, 2.0]), np.array([10.0, 40.0])
        np.testing.assert_allclose(ad.joint_weights(v, q).mean(), 1.0)
        self.assertAlmostEqual(ad.joint_loss(v, v, q, q), 0.0)


if __name__ == "__main__":
    unittest.main()
