"""SewerFlowPat-Omega XAI, general profile: fit and use the model at any new sewer gauge.

The general profile is a separate, geometry-only configuration for local calibration:
a scaled Manning anchor of the measured cross-section multiplied by a bounded correction
exp(clip(g, -1.2, 1.2)), where g is a small boosted-tree model of the dimensionless
geometry inputs h/D, R/D and T/D. It needs only a depth record, the section geometry,
the slope, a reference roughness and a short period of reference velocity (or discharge)
for calibration. Intervals target 90% coverage under within-cell exchangeability.

Usage
-----
Fit (CSV with columns time, h in m, and v in m/s or q in L/s):
    python sewerflowpat_general.py fit --input calib.csv --diameter 1.0 --slope 0.00155 \
        --manning-n 0.013 --model site_model.pkl
  or, for a non-circular section, --section section.csv with columns depth_m, width_m.
Predict (CSV with columns time, h):
    python sewerflowpat_general.py predict --input new_levels.csv --model site_model.pkl \
        --output estimates.csv
"""
from __future__ import annotations

import argparse
import pickle
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor

CLIP = 1.2
TREE_GRID = (10, 30, 100, 300)


# ----------------------------------------------------------------- geometry
@dataclass
class Section:
    """Cross-section given as a circular pipe or as a width-depth table."""
    diameter: float | None = None
    depth_table: np.ndarray | None = None
    width_table: np.ndarray | None = None
    height: float = field(init=False)

    def __post_init__(self):
        if self.diameter is None and self.depth_table is None:
            raise ValueError("give a diameter or a width-depth table")
        if self.diameter is not None:
            if self.depth_table is not None or self.width_table is not None:
                raise ValueError("choose only one section definition")
            self.height = float(self.diameter)
            if not np.isfinite(self.height) or self.height <= 0:
                raise ValueError("diameter must be positive and finite")
            self.diameter = self.height
        else:
            z = np.asarray(self.depth_table, float)
            w = np.asarray(self.width_table, float)
            if z.ndim!=1 or w.shape!=z.shape or len(z)<2 or not (np.isfinite(w).all() and np.isfinite(z).all()):
                raise ValueError("supply at least two finite depth and width pairs")
            if np.min(z)!=0 or len(np.unique(z))!=len(z) or np.any(w<0) or not np.any(w>0):
                raise ValueError("distinct depths from zero and nonnegative widths required")
            order = np.argsort(z)
            if np.any(w[order][1:-1] <= 0):
                raise ValueError("zero width at an interior depth")
            self.depth_table, self.width_table = z[order], w[order]
            self.height = float(z.max())
            dz = np.diff(z[order])
            wm = 0.5 * (w[order][1:] + w[order][:-1])
            self._area = np.concatenate([[0.0], np.cumsum(wm * dz)])
            # wetted perimeter: two side walls plus the bottom width
            side = np.sqrt(dz ** 2 + (np.diff(w[order]) / 2) ** 2)
            self._perim = np.concatenate([[w[order][0]], w[order][0] + 2 * np.cumsum(side)])

    def props(self, h):
        """Return wetted area A, hydraulic radius R and top width T for depth h (m)."""
        h = np.asarray(h, float)
        if np.any((h < 0) | (h > self.height)):
            raise ValueError("depth outside the section")
        if self.diameter is not None:
            r = self.diameter / 2
            theta = 4 * np.arcsin(np.sqrt(h / self.height))
            term = np.where(theta < 0.01, theta**3*(1/6-theta**2/120+theta**4/5040), theta-np.sin(theta))
            A = r ** 2 * term / 2
            P = r * theta
            T = 2 * np.sqrt(np.maximum(h * (2 * r - h), 0.0))
        else:
            # Partial area is quadratic when width varies linearly.
            i = np.clip(np.searchsorted(self.depth_table,h,side="right")-1,0,len(self.depth_table)-2)
            w_h = np.interp(h,self.depth_table,self.width_table)
            A = self._area[i]+0.5*(h-self.depth_table[i])*(self.width_table[i]+w_h)
            P = np.interp(h, self.depth_table, self._perim)
            T = w_h
        R = A / np.maximum(P, 1e-9)
        return A, R, T


def manning_velocity(section: Section, h, slope: float, n: float):
    """Uniform-flow Manning velocity of the section (m/s)."""
    _, R, _ = section.props(h)
    return R ** (2 / 3) * np.sqrt(slope) / n


def geometry_features(section: Section, h):
    A, R, T = section.props(h)
    D = section.height
    return np.column_stack([np.asarray(h, float) / D, R / D, T / D])


# ----------------------------------------------------------------- model
@dataclass
class GeneralModel:
    section: Section
    slope: float
    n_ref: float
    scale: float = 1.0
    trees: HistGradientBoostingRegressor | None = None
    level_threshold: float = 0.0
    quantiles: dict = field(default_factory=dict)
    step_s: float = 60.0

    def anchor(self, h):
        return self.scale * manning_velocity(self.section, h, self.slope, self.n_ref)

    def correction(self, h):
        g = self.trees.predict(geometry_features(self.section, h)) if self.trees is not None else 0.0
        return np.clip(g, -CLIP, CLIP)

    def _cells(self, time, h):
        dh = level_change(time, h, self.step_s)
        cell = np.ones(len(h), int)
        cell[dh < -self.level_threshold] = 0
        cell[dh > self.level_threshold] = 2
        return cell

    def predict(self, time, h):
        h = np.asarray(h, float)
        dates = pd.DatetimeIndex(time)
        if len(dates)!=len(h) or dates.hasnans or not dates.is_monotonic_increasing or not dates.is_unique:
            raise ValueError("one unique, increasing timestamp per row is required")
        status = np.select([~np.isfinite(h),h<=0,h>=self.section.height],
                           ["missing","nonpositive","full_or_surcharged"],default="ok")
        good = status=="ok"
        h = np.where(good,h,np.nan)
        A, _, _ = self.section.props(h)
        vc = self.anchor(h)
        factor = np.full(len(h),np.nan)
        if good.any():
            factor[good] = np.exp(self.correction(h[good]))
        v = vc*factor
        cell = self._cells(time, h)
        qn = np.array([self.quantiles.get(int(c), max(self.quantiles.values())) for c in cell])
        return pd.DataFrame({
            "v_hat": v, "v_lo": v * np.exp(-qn), "v_hi": v * np.exp(qn),
            "q_hat_Ls": 1000 * A * v, "q_lo_Ls": 1000 * A * v * np.exp(-qn),
            "q_hi_Ls": 1000 * A * v * np.exp(qn), "anchor_v": vc,
            "factor":factor, "regime":np.where(good,np.array(["falling","steady","rising"])[cell],"unavailable"),
            "status":status,
        })


def level_change(time, h, step_s):
    """Causal level change over about 15 grid steps (past values only)."""
    s = pd.Series(np.asarray(h, float), index=pd.to_datetime(time))
    lag = s.shift(15)
    return (s - lag).fillna(0.0).to_numpy()


def fit(time, h, v, section: Section, slope: float, n_ref: float, fractions=(0.6, 0.2, 0.2), seed=2026):
    """Fit the general profile with a chronological fit / selection / calibration split."""
    time = pd.to_datetime(pd.Series(time)).to_numpy()
    h = np.asarray(h, float)
    v = np.asarray(v, float)
    if not np.isfinite([slope,n_ref]).all() or slope<=0 or n_ref<=0:
        raise ValueError("a positive slope and roughness are required")
    if len(fractions)!=3 or min(fractions)<=0 or not np.isclose(sum(fractions),1):
        raise ValueError("three positive split fractions must sum to one")
    ok = np.isfinite(h) & np.isfinite(v) & (h>0) & (h<section.height) & (v>0) & pd.notna(time)
    time, h, v = time[ok], h[ok], v[ok]
    order = np.argsort(time)
    time, h, v = time[order], h[order], v[order]
    if pd.Index(time).has_duplicates:
        raise ValueError("duplicate calibration timestamps")
    n = len(h)
    if n < 200:
        raise ValueError("at least 200 paired depth-velocity records are needed")
    i1, i2 = int(fractions[0] * n), int((fractions[0] + fractions[1]) * n)
    if i1<2 or i2<=i1 or n-i2<9:
        raise ValueError("empty split or insufficient calibration data")
    fitp, selp, calp = slice(0, i1), slice(i1, i2), slice(i2, n)
    step_s = float(np.median(np.diff(time).astype("timedelta64[s]").astype(float)))

    model = GeneralModel(section, slope, n_ref, step_s=step_s)
    vm = manning_velocity(section, h, slope, n_ref)
    w = v ** 2  # velocity-squared weights (Lemma 2)
    model.scale = float(np.sum(w[fitp] * vm[fitp] * v[fitp]) / np.sum(w[fitp] * vm[fitp] ** 2))

    X = geometry_features(section, h)
    y = np.log(v / model.anchor(h))
    leaf = int(np.clip(i1 // 200, 20, 200))
    best, best_loss = None, np.inf
    base = np.sqrt(np.mean((model.anchor(h[selp]) - v[selp]) ** 2))
    for k in TREE_GRID:
        reg = HistGradientBoostingRegressor(max_depth=3, learning_rate=0.05, max_iter=k,
                                            min_samples_leaf=leaf, random_state=seed)
        reg.fit(X[fitp], np.clip(y[fitp], -CLIP, CLIP), sample_weight=w[fitp])
        pred = model.anchor(h[selp]) * np.exp(np.clip(reg.predict(X[selp]), -CLIP, CLIP))
        loss = np.sqrt(np.mean((pred - v[selp]) ** 2))
        if loss < best_loss * 0.99:
            best, best_loss = reg, loss
    # keep the correction only if it beats the scaled anchor by at least 1 %
    model.trees = best if best_loss < 0.99 * base else None

    dh = level_change(time[fitp], h[fitp], step_s)
    model.level_threshold = float(np.quantile(np.abs(dh), 0.75)) or 1e-9
    resid = np.abs(np.log(v[calp] / (model.anchor(h[calp]) * np.exp(model.correction(h[calp])))))
    cell = model._cells(time[calp], h[calp])
    for c in (0, 1, 2):
        r = np.sort(resid[cell == c]) if np.sum(cell == c) >= 20 else np.sort(resid)
        k = min(len(r) - 1, int(np.ceil(0.9 * (len(r) + 1))) - 1)
        model.quantiles[c] = float(r[k])
    model.summary = {"records": n, "scale": model.scale, "trees": None if model.trees is None else model.trees.max_iter,
                     "selection_rmse_anchor": float(base), "selection_rmse_model": float(best_loss if model.trees is not None else base)}
    return model


# ----------------------------------------------------------------- command line
def _section_from_args(a):
    if a.section:
        t = pd.read_csv(a.section)
        return Section(depth_table=t["depth_m"].to_numpy(), width_table=t["width_m"].to_numpy())
    return Section(diameter=a.diameter)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    f = sub.add_parser("fit", help="fit the general profile at a new gauge")
    f.add_argument("--input", required=True)
    g = f.add_mutually_exclusive_group(required=True)
    g.add_argument("--diameter", type=float, help="circular pipe diameter (m)")
    g.add_argument("--section", help="CSV with columns depth_m, width_m")
    f.add_argument("--slope", type=float, required=True)
    f.add_argument("--manning-n", type=float, default=0.013)
    f.add_argument("--model", required=True)
    p = sub.add_parser("predict", help="estimate velocity and discharge from a level record")
    p.add_argument("--input", required=True)
    p.add_argument("--model", required=True)
    p.add_argument("--output", default="estimates.csv")
    a = ap.parse_args(argv)
    if a.cmd == "fit":
        d = pd.read_csv(a.input)
        sec = _section_from_args(a)
        if "v" not in d:
            if "q" not in d:
                raise ValueError("calibration needs v (m/s) or q (L/s)")
            hv=d["h"].to_numpy(dtype=float)
            A, _, _ = sec.props(np.where((hv>0)&(hv<sec.height),hv,np.nan))
            d["v"] = d["q"] / 1000.0 / A
        m = fit(d["time"], d["h"], d["v"], sec, a.slope, a.manning_n)
        with open(a.model, "wb") as fh:
            pickle.dump(m, fh)
        print(m.summary)
    else:
        with open(a.model, "rb") as fh:
            m = pickle.load(fh)
        d = pd.read_csv(a.input)
        out = m.predict(d["time"], d["h"].to_numpy())
        out.insert(0, "time", d["time"])
        out.insert(1, "h", d["h"])
        out.to_csv(a.output, index=False)
        print(f"wrote {len(out)} estimates to {a.output}")


if __name__ == "__main__":
    main()
