"""Unit tests of the general configuration (sewerflowpat_general)."""
import numpy as np
import pandas as pd

import sewerflowpat_general as sg


def _synthetic(n=3000, seed=0):
    rng = np.random.default_rng(seed)
    sec = sg.Section(diameter=1.0)
    t = pd.date_range("2024-01-01", periods=n, freq="min")
    h = 0.25 + 0.15 * np.sin(np.arange(n) / 120) + 0.01 * rng.standard_normal(n)
    vm = sg.manning_velocity(sec, h, 0.002, 0.013)
    v = 0.9 * vm * (1 + 0.3 * (h - 0.25)) * np.exp(0.02 * rng.standard_normal(n))
    return sec, t, h, v


def test_circular_section_full_area():
    sec = sg.Section(diameter=2.0)
    A, R, T = sec.props(np.array([1.0]))
    assert np.isclose(A[0], np.pi / 2, rtol=1e-3)  # half of a circle of radius 1
    assert np.isclose(R[0], 0.5, rtol=1e-3)
    assert np.isclose(T[0], 2.0, rtol=1e-3)


def test_table_section_matches_rectangle():
    sec = sg.Section(depth_table=np.array([0.0, 1.0]), width_table=np.array([2.0, 2.0]))
    A, R, T = sec.props(np.array([0.5]))
    assert np.isclose(A[0], 1.0, rtol=1e-6)
    assert np.isclose(T[0], 2.0)
    assert np.isclose(R[0], 1.0 / 3.0, rtol=1e-6)


def test_fit_improves_on_anchor_and_bounds_hold():
    sec, t, h, v = _synthetic()
    m = sg.fit(t, h, v, sec, 0.002, 0.013)
    out = m.predict(t, h)
    assert set(["v_hat", "v_lo", "v_hi", "q_hat_Ls", "regime"]).issubset(out.columns)
    assert np.all(out.factor.between(np.exp(-1.2) - 1e-12, np.exp(1.2) + 1e-12))
    assert np.all(out.v_lo <= out.v_hat) and np.all(out.v_hat <= out.v_hi)
    tail = slice(int(0.8 * len(h)), None)
    rm = lambda x: np.sqrt(np.mean((x - v[tail]) ** 2))
    assert rm(out.v_hat.values[tail]) <= rm(m.anchor(h[tail])) + 1e-9


def test_predictions_are_causal():
    sec, t, h, v = _synthetic()
    m = sg.fit(t, h, v, sec, 0.002, 0.013)
    a = m.predict(t, h)
    h2 = h.copy()
    h2[2000:] += 0.1  # change the future only
    b = m.predict(t, h2)
    pd.testing.assert_frame_equal(a.iloc[:2000], b.iloc[:2000])
