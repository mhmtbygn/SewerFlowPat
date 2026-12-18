"""Hydraulic motif connectome: directed HydroDNA-25 codon routes at one gauge.

Five fields are tracked at the gauge:
    H  water depth                                  (measured)
    M  local change of the wetted area            (measured, from depth and geometry)
    P  depth difference from a second level sensor       (measured where a second sensor exists)
    C  velocity head of the estimated flow          (model state)
    F  friction slope of the estimated flow         (model state)
Each field receives one of five morphological operators (UP, DOWN, PEAK, VALLEY, BREAK) at each
time, or none when its change stays at noise level. A directed edge i -> j counts how often codon i
was active one step before codon j. Edges are routes of co-occurrence in time. They are not
physical or causal connectivity.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

FIELDS = "HMPCF"
OPS = "UDPVB"  # UP, DOWN, PEAK, VALLEY, BREAK
CODONS = [f + o for f in FIELDS for o in OPS]
FIELD_NAMES = {"H": "Depth", "M": "Area change", "P": "Depth difference", "C": "Velocity head", "F": "Friction"}
COLORS = {"H": "#0072B2", "M": "#009E73", "P": "#E69F00", "C": "#D55E00", "F": "#7A4FA0"}


def _lag(a: np.ndarray, i: int) -> np.ndarray:
    return a[np.maximum(0, np.arange(len(a)) - i)]


def operators(x: np.ndarray, lag: int, scale: float) -> np.ndarray:
    """Causal two-increment memberships in [0, 1] for UP, DOWN, PEAK, VALLEY and BREAK.

    a is the latest increment and b the previous one, both divided by a robust noise scale. A peak
    is recognised one lag after it occurs, so no future value is used.
    """
    a = (x - _lag(x, lag)) / scale
    b = _lag(a, lag)
    ramp = lambda z: np.clip((z - 1) / 3, 0, 1)
    P, N, p, n = ramp(a), ramp(-a), ramp(b), ramp(-b)
    mu = np.stack([P * p, N * n, p * N, n * P, np.clip((np.abs(a) - 5) / 4, 0, 1)], -1)
    return np.nan_to_num(mu)


def codon_states(fields: dict, lag: int, scales: dict) -> np.ndarray:
    """Return an integer state per field and time: 0 for no motif, 1..5 for U, D, P, V, B."""
    out = np.zeros((len(next(iter(fields.values()))), 5), int)
    for j, f in enumerate(FIELDS):
        x = fields.get(f)
        if x is None:
            out[:, j] = -1  # not observable at this site
            continue
        mu = operators(np.asarray(x, float), lag, scales[f])
        on = mu.max(1) >= 0.5
        out[:, j] = np.where(on, 1 + mu.argmax(1), 0)
    return out


def route_matrix(states: np.ndarray, mask: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Directed 25 x 25 counts of codon i at t-1 followed by codon j at t, for t in mask."""
    W = np.zeros((25, 25))
    act = np.zeros(25)
    idx = np.flatnonzero(mask)
    idx = idx[idx > 0]
    for j in range(5):
        s = states[idx, j]
        ok = s > 0
        np.add.at(act, j * 5 + s[ok] - 1, 1)
    for a in range(5):
        sa = states[idx - 1, a]
        for b in range(5):
            sb = states[idx, b]
            ok = (sa > 0) & (sb > 0)
            np.add.at(W, (a * 5 + sa[ok] - 1, b * 5 + sb[ok] - 1), 1)
    return W, act


def node_positions(gap: float = 0.35) -> np.ndarray:
    """Angles for 25 nodes in five field groups separated by gaps, clockwise from the top."""
    step = (2 * np.pi - 5 * gap) / 25
    ang = []
    for g in range(5):
        for k in range(5):
            ang.append(np.pi / 2 - (g * (5 * step + gap) + (k + 0.5) * step) - gap / 2)
    return np.array(ang)


def draw(ax, W: np.ndarray, act: np.ndarray, title: str, observable: dict, top: int = 40,
         max_lw: float = 4.0, lift: np.ndarray | None = None, min_lift: float = 1.1) -> list:
    """Circular connectome in the style of a chord diagram. Returns the drawn edges."""
    from matplotlib.path import Path
    from matplotlib.patches import PathPatch, Circle

    ang = node_positions()
    xy = np.c_[np.cos(ang), np.sin(ang)]
    ax.set_aspect("equal")
    ax.axis("off")
    ring = np.linspace(0, 2 * np.pi, 361)
    ax.plot(np.cos(ring), np.sin(ring), color="#E3E3E3", lw=0.6, zorder=1)
    total = W.sum()
    if lift is not None:
        W = np.where(lift >= min_lift, W, 0.0)
    edges = []
    if total > 0:
        flat = np.argsort(W.ravel())[::-1][:top]
        wmax = W.ravel()[flat[0]]
        for e in flat[::-1]:  # thin first, heavy on top
            i, j = divmod(e, 25)
            w = W[i, j]
            if w <= 0:
                continue
            lw = 0.4 + max_lw * w / wmax
            col = COLORS[CODONS[i][0]]
            alpha = 0.35 + 0.55 * w / wmax
            if i == j:
                c = xy[i] * 1.075
                ax.add_patch(Circle(c, 0.055, fill=False, lw=lw, color=col, alpha=alpha, zorder=2))
            else:
                p0, p2 = xy[i] * 0.97, xy[j] * 0.97
                ctrl = 0.18 * (p0 + p2) / 2
                ax.add_patch(PathPatch(Path([p0, ctrl, p2], [Path.MOVETO, Path.CURVE3, Path.CURVE3]),
                                       fc="none", ec=col, lw=lw, alpha=alpha, zorder=2,
                                       capstyle="round"))
            edges.append((CODONS[i], CODONS[j], w / total))
    amax = max(act.max(), 1)
    for n, (p, a) in enumerate(zip(xy, ang)):
        f = CODONS[n][0]
        ok = observable[f]
        size = 14 + 46 * (act[n] / amax) if ok else 14
        ax.scatter(*p, s=size, zorder=3, facecolor=COLORS[f] if ok and act[n] > 0 else "white",
                   edgecolor=COLORS[f] if ok else "#9A9A9A", lw=1.1)
        deg = (np.degrees(a)+180)%360-180
        rot = deg if -90 <= deg <= 90 else deg + 180
        ha = "left" if -90 <= deg <= 90 else "right"
        ax.text(*(p * 1.22), CODONS[n], rotation=rot, rotation_mode="anchor", ha=ha, va="center",
                color=COLORS[f] if ok else "#8A8A8A", fontsize=7)
    ax.set_xlim(-1.5, 1.5)
    ax.set_ylim(-1.5, 1.5)
    ax.set_title(title, loc="center",fontsize=9,pad=9)
    return edges
