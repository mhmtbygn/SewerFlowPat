"""State-gated configuration of SewerFlowPat-Omega XAI.

The gate forms a convex combination of bounded log corrections of the calibrated Manning anchor.
The weights depend on a hydraulic state cell built from past level changes, rainfall presence and a
depth band. All quantities are estimated on a commissioning period that precedes prediction.

    g_hat(t) = clip(b + sum_m w[c(t), m] * g_m(t), -c, c),   w >= 0,  sum_m w = 1
    v_hat    = s * v_Manning(h) * exp(g_hat)
    Q_hat    = min(1000 * kappa(h) * A(h) * v_hat, Q_range)

kappa(h) is an instrument-consistent area factor estimated from commissioning records of depth,
velocity and logged discharge. b is one local log-scale offset. The clip keeps the gated
correction inside the bound of the experts.
"""
from __future__ import annotations

import itertools
import math

import numpy as np
import pandas as pd

CLIP = 1.2


# ----------------------------------------------------------------------------------------------
# Instrument-consistent area factor
# ----------------------------------------------------------------------------------------------
def area_factor_fit(h, q_ls, v, area, bins: int = 10, min_rows: int = 200) -> dict:
    """Depth-binned median of logged discharge over mapped area times recorded velocity."""
    h, q_ls, v, area = (np.asarray(a, float) for a in (h, q_ls, v, area))
    rho = q_ls / (1000.0 * area * v)
    ok = np.isfinite(rho) & (rho > 0) & np.isfinite(h)
    if ok.sum() == 0:
        raise ValueError("no valid commissioning records for the area factor")
    hh, rr = h[ok], rho[ok]
    edges = np.unique(np.quantile(hh, np.linspace(0, 1, bins + 1)))
    nodes_h, nodes_k, counts = [], [], []
    if len(edges) >= 2:
        idx = np.clip(np.searchsorted(edges, hh, side="right") - 1, 0, len(edges) - 2)
        for b in range(len(edges) - 1):
            m = idx == b
            if m.sum() >= min_rows:
                nodes_h.append(float(np.median(hh[m])))
                nodes_k.append(float(np.median(rr[m])))
                counts.append(int(m.sum()))
    if not nodes_h:
        nodes_h, nodes_k, counts = [float(np.median(hh))], [float(np.median(rr))], [int(ok.sum())]
    return dict(h=nodes_h, kappa=nodes_k, n=counts)


def area_factor(h, model: dict) -> np.ndarray:
    """Piecewise-linear interpolation between bin medians, constant beyond the end nodes."""
    return np.interp(np.asarray(h, float), model["h"], model["kappa"])


def discharge(v_hat, h, area, kappa_model: dict | None = None, q_range: float | None = None):
    q = 1000.0 * np.asarray(area, float) * np.asarray(v_hat, float)
    if kappa_model is not None:
        q = q * area_factor(h, kappa_model)
    if q_range is not None:
        q = np.minimum(q, q_range)
    return q


# ----------------------------------------------------------------------------------------------
# Convex stacking of bounded corrections
# ----------------------------------------------------------------------------------------------
def simplex_weights(G, y, w=None, ridge: float = 1e-10) -> np.ndarray:
    """Exact weighted least squares on the probability simplex by enumeration of faces."""
    G = np.asarray(G, float)
    y = np.asarray(y, float)
    n, M = G.shape
    w = np.ones(n) if w is None else np.asarray(w, float)
    K = G.T @ (G * w[:, None])
    c = G.T @ (w * y)
    best, arg = np.inf, None
    for r in range(1, M + 1):
        for S in itertools.combinations(range(M), r):
            S = list(S)
            k = len(S)
            kkt = np.zeros((k + 1, k + 1))
            kkt[:k, :k] = 2 * K[np.ix_(S, S)] + ridge * np.eye(k)
            kkt[:k, k] = 1.0
            kkt[k, :k] = 1.0
            rhs = np.r_[2 * c[S], 1.0]
            sol = np.linalg.lstsq(kkt, rhs, rcond=None)[0][:k]
            if np.any(sol < -1e-9):
                continue
            sol = np.clip(sol, 0, None)
            sol = sol / sol.sum()
            loss = float(sol @ K[np.ix_(S, S)] @ sol - 2 * sol @ c[S])
            if loss < best - 1e-15:
                best = loss
                arg = np.zeros(M)
                arg[S] = sol
    return arg


def weighted_loss(G, y, w, b, wts) -> float:
    """Weighted squared error of Eq. (23) for one offset and one weight vector."""
    r = np.asarray(y, float) - b - np.asarray(G, float) @ np.asarray(wts, float)
    return float(np.sum(np.asarray(w, float) * r ** 2) / np.sum(w))


def joint_exact(G, y, w, max_offset: float = 0.25):
    """Exact joint minimiser of Eq. (23) over the offset box and the simplex.

    The problem is a convex quadratic programme. Faces of the simplex are enumerated with the offset
    free; when the free offset leaves the box, the offset is fixed at the nearer bound and the simplex
    problem is solved again. Used only to report the optimisation gap of the alternating solver.
    """
    G, y, w = np.asarray(G, float), np.asarray(y, float), np.asarray(w, float)
    n, M = G.shape
    best = (np.inf, 0.0, None)
    X = np.column_stack([np.ones(n), G])
    K = X.T @ (X * w[:, None])
    c = X.T @ (w * y)
    for r in range(1, M + 1):
        for S in itertools.combinations(range(M), r):
            idx = [0] + [1 + j for j in S]
            k = len(idx)
            kkt = np.zeros((k + 1, k + 1))
            kkt[:k, :k] = 2 * K[np.ix_(idx, idx)]
            kkt[1:k, k] = 1.0
            kkt[k, 1:k] = 1.0
            sol = np.linalg.lstsq(kkt, np.r_[2 * c[idx], 1.0], rcond=None)[0][:k]
            b, ws = float(sol[0]), sol[1:]
            if np.any(ws < -1e-9) or abs(b) > max_offset:
                continue
            wv = np.zeros(M)
            wv[list(S)] = np.clip(ws, 0, None) / np.clip(ws, 0, None).sum()
            loss = weighted_loss(G, y, w, b, wv)
            if loss < best[0]:
                best = (loss, b, wv)
    for b in (-max_offset, max_offset) if max_offset > 0 else (0.0,):
        wv = simplex_weights(G, y - b, w)
        loss = weighted_loss(G, y, w, b, wv)
        if loss < best[0]:
            best = (loss, b, wv)
    return best


def gate_diagnostics(G, y, w, b, wts, max_offset, names) -> dict:
    """Loss of the fitted pooled gate, of the exact joint optimum and of every single expert."""
    loss = weighted_loss(G, y, w, b, wts)
    exact_loss, exact_b, exact_w = joint_exact(G, y, w, max_offset)
    out = dict(loss=loss, exact_loss=exact_loss, exact_offset=exact_b,
               relative_gap=float(loss / exact_loss - 1) if exact_loss > 0 else 0.0)
    M = np.asarray(G).shape[1]
    for j, nm in enumerate(names):
        e = np.zeros(M)
        e[j] = 1.0
        out[f"loss_single_{nm}"] = weighted_loss(G, y, w, 0.0, e)
    out["loss_best_single"] = min(out[f"loss_single_{nm}"] for nm in names)
    return out


def volume_pairs_pct(obs, est, time, step: str) -> float:
    """Error (%) of total volume integrated over consecutive native-step pairs (trapezoidal rule)."""
    t = pd.DatetimeIndex(time).as_unit("ns")
    ok = np.diff(t.asi8) == pd.Timedelta(step).value
    o, e = np.asarray(obs, float), np.asarray(est, float)
    vo = float(((o[:-1] + o[1:])[ok]).sum())
    ve = float(((e[:-1] + e[1:])[ok]).sum())
    return 100 * (ve / vo - 1)


def joint_weights(v, q_ls) -> np.ndarray:
    """Row weights that linearise the joint velocity and discharge loss in log-correction space."""
    v, q_ls = np.asarray(v, float), np.asarray(q_ls, float)
    return 0.5 * v ** 2 / np.mean(v ** 2) + 0.5 * q_ls ** 2 / np.mean(q_ls ** 2)


class StateGate:
    """Cell-wise convex weights over expert log corrections with one local log-scale offset.

    The offset b updates the field scale of the anchor (s_local = s * exp(b)). Cell weights are
    shrunk towards the pooled weights by n / (n + n0). The combined correction is clipped to the
    bound of the experts.
    """

    def __init__(self, names: list[str], min_cell: int = 200, n0: float = 1000.0, offset: bool = True,
                 max_offset: float = 0.25):
        self.names, self.min_cell, self.n0 = list(names), int(min_cell), float(n0)
        self.offset, self.max_offset = bool(offset), float(max_offset)

    def cells(self, regime_cell, h) -> np.ndarray:
        return 2 * np.asarray(regime_cell, int) + (np.asarray(h, float) > self.h_split).astype(int)

    def fit(self, G, y, w, regime_cell, h) -> "StateGate":
        G, y, w = np.asarray(G, float), np.asarray(y, float), np.asarray(w, float)
        self.h_split = float(np.median(np.asarray(h, float)))
        self.b = 0.0
        self.pooled = simplex_weights(G, y, w)
        self.iterations, self.converged, self.last_step = 0, not self.offset, 0.0
        if self.offset:
            for it in range(1, 21):   # block-coordinate descent: alternate the offset and the pooled weights
                b = float(np.clip(np.sum(w * (y - G @ self.pooled)) / np.sum(w), -self.max_offset, self.max_offset))
                pooled = simplex_weights(G, y - b, w)
                step = max(abs(b - self.b), float(np.max(np.abs(pooled - self.pooled))))
                done = abs(b - self.b) < 1e-10 and np.allclose(pooled, self.pooled, atol=1e-10)
                self.b, self.pooled = b, pooled
                self.iterations, self.last_step = it, step
                if done:
                    self.converged = True
                    break
        self.diagnostics = gate_diagnostics(G, y, w, self.b, self.pooled, self.max_offset if self.offset else 0.0,
                                            self.names)
        self.diagnostics.update(iterations=self.iterations, converged=self.converged, last_step=self.last_step)
        c = self.cells(regime_cell, h)
        self.table = {}
        for cell in np.unique(c):
            m = c == cell
            own = bool(m.sum() >= self.min_cell)
            wc = self.pooled.copy()
            if own:
                lam = m.sum() / (m.sum() + self.n0)
                wc = lam * simplex_weights(G[m], y[m] - self.b, w[m]) + (1 - lam) * self.pooled
            self.table[int(cell)] = dict(n=int(m.sum()), own=own, w=wc)
        return self

    def weights(self, regime_cell, h) -> np.ndarray:
        c = self.cells(regime_cell, h)
        W = np.tile(self.pooled, (len(c), 1))
        for cell, rec in self.table.items():
            W[c == cell] = rec["w"]
        return W

    def log_correction(self, G, regime_cell, h) -> np.ndarray:
        g = self.b + np.sum(self.weights(regime_cell, h) * np.asarray(G, float), axis=1)
        return np.clip(g, -CLIP, CLIP)

    def frame(self) -> pd.DataFrame:
        rows = [dict(cell="pooled", n=np.nan, own=True, offset=self.b, **dict(zip(self.names, self.pooled)))]
        rows += [dict(cell=k, n=r["n"], own=r["own"], offset=self.b, **dict(zip(self.names, r["w"])))
                 for k, r in sorted(self.table.items())]
        return pd.DataFrame(rows)


def range_guard(g_local, g_default, h, h_low: float, h_high: float) -> np.ndarray:
    """Outside the depth range seen by a locally fitted correction, use the default correction."""
    h = np.asarray(h, float)
    inside = (h >= h_low) & (h <= h_high)
    return np.where(inside, g_local, g_default)


# ----------------------------------------------------------------------------------------------
# Loss and acceptance rule
# ----------------------------------------------------------------------------------------------
def joint_loss(v, v_hat, q, q_hat) -> float:
    """Dimensionless loss J: mean of velocity and discharge RMSE, each divided by the recorded mean."""
    v, v_hat, q, q_hat = (np.asarray(a, float) for a in (v, v_hat, q, q_hat))
    return 0.5 * (np.sqrt(np.mean((v_hat - v) ** 2)) / np.mean(v)
                  + np.sqrt(np.mean((q_hat - q) ** 2)) / np.mean(q))


def accept(loss_candidate, loss_default, tol: float = 0.01) -> bool:
    """Deploy the candidate only if it improves on the default by at least tol in every window."""
    lc, ld = np.atleast_1d(np.asarray(loss_candidate, float)), np.atleast_1d(np.asarray(loss_default, float))
    return bool(np.all(lc <= (1 - tol) * ld))


# ----------------------------------------------------------------------------------------------
# Prediction intervals
# ----------------------------------------------------------------------------------------------
def conformal_rank(scores, alpha: float = 0.1) -> float:
    a = np.sort(np.asarray(scores, float))
    a = a[np.isfinite(a)]
    rank = int(math.ceil((1 - alpha) * (len(a) + 1)))
    return float(a[rank - 1]) if 0 < rank <= len(a) else float("inf")


def mondrian(scores, cells, cells_new, alpha: float = 0.1, min_cell: int = 50):
    """Split-conformal half-widths per state cell; small cells use the pooled order statistic."""
    scores, cells, cells_new = np.asarray(scores, float), np.asarray(cells), np.asarray(cells_new)
    pooled = conformal_rank(scores, alpha)
    out = np.full(len(cells_new), pooled)
    for c in np.unique(cells_new):
        m = cells == c
        if m.sum() >= min_cell:
            out[cells_new == c] = conformal_rank(scores[m], alpha)
    return out


def block_width(scores, time, block: str = "3h", alpha: float = 0.1, delta: float = 0.1,
                min_rows: int = 20) -> dict:
    """Drift-tolerant half-width from block-wise score quantiles.

    For each calibration block the smallest score that covers at least a share 1 - alpha of the
    block is taken. The half-width is the ceil((1 - delta)(B + 1))-th smallest block value. If the
    blocks are exchangeable, a future block reaches empirical coverage of at least 1 - alpha with
    probability at least 1 - delta. When the rank exceeds B the largest block value is returned
    and the attained level B / (B + 1) is reported.
    """
    s = pd.Series(np.asarray(scores, float), index=pd.DatetimeIndex(time)).dropna()
    grp = s.groupby(s.index.floor(block))
    vals = []
    for _, x in grp:
        if len(x) >= min_rows:
            a = np.sort(x.values)
            vals.append(a[int(math.ceil((1 - alpha) * len(a))) - 1])
    vals = np.sort(np.asarray(vals))
    B = len(vals)
    if B == 0:
        raise ValueError("no calibration block with enough records")
    rank = int(math.ceil((1 - delta) * (B + 1)))
    finite = rank <= B
    return dict(width=float(vals[rank - 1] if finite else vals[-1]), blocks=B, rank=rank,
                finite_rank=bool(finite), attained_level=float((1 - delta) if finite else B / (B + 1)))


def adaptive_batches(scores_cal, time_cal, scores_new, time_new, alpha: float = 0.1,
                     gamma: float = 0.02, batch: str = "6h", window: str = "7D",
                     level_bounds: tuple = (0.001, 0.5)) -> pd.DataFrame:
    """Adaptive conformal half-widths with reference labels arriving one batch late.

    Batch b is predicted with the quantile at level 1 - alpha_b of the scores observed in the
    preceding window. After the batch has closed, alpha is moved by gamma * (alpha - miss share).
    """
    cal = pd.Series(np.asarray(scores_cal, float), index=pd.DatetimeIndex(time_cal)).dropna()
    new = pd.Series(np.asarray(scores_new, float), index=pd.DatetimeIndex(time_new))
    known = cal.copy()
    a_t = alpha
    width = pd.Series(np.nan, index=new.index)
    level = pd.Series(np.nan, index=new.index)
    for key, x in new.groupby(new.index.floor(batch)):
        hist = known[known.index >= key - pd.Timedelta(window)]
        if len(hist) < 50:
            hist = known.iloc[-max(50, len(hist)):]
        a_use = float(np.clip(a_t, *level_bounds))
        qhat = float(np.quantile(hist.values, 1 - a_use, method="higher"))
        width.loc[x.index] = qhat
        level.loc[x.index] = a_use
        xv = x.dropna()
        if len(xv):
            a_t = a_t + gamma * (alpha - float(np.mean(xv.values > qhat)))
            known = pd.concat([known, xv])
    return pd.DataFrame(dict(width=width, level=level))


def interval_scores(y, lo, hi, alpha: float = 0.1) -> dict:
    y, lo, hi = (np.asarray(a, float) for a in (y, lo, hi))
    cover = (y >= lo) & (y <= hi)
    winkler = hi - lo + 2 / alpha * (np.clip(lo - y, 0, None) + np.clip(y - hi, 0, None))
    return dict(coverage=float(np.mean(cover)), mean_width=float(np.mean(hi - lo)),
                winkler=float(np.mean(winkler)))


# ----------------------------------------------------------------------------------------------
# Scores
# ----------------------------------------------------------------------------------------------
def point_scores(obs, est) -> dict:
    obs, est = np.asarray(obs, float), np.asarray(est, float)
    e = est - obs
    return dict(RMSE=float(np.sqrt(np.mean(e ** 2))), MAE=float(np.mean(np.abs(e))),
                bias=float(np.mean(e)),
                NSE=float(1 - np.sum(e ** 2) / np.sum((obs - obs.mean()) ** 2)),
                total_pct=float(100 * (est.sum() / obs.sum() - 1)))
