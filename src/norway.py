"""Third field site (Norway, B-WaterSmart sewer data). Protocol: norway/PROTOCOL.md."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor

from . import data as d
from . import omega_field as o
from .analysis import metrics

K = "N"
D_IN, D_OUT = 0.160, 0.187
CUTS = ["2023-09-01", "2023-12-01", "2024-02-01"]
START = "2023-01-01"
OUT = Path("results/norway")
_geo0 = d.geo


def _geo(h, k):
    if k == K:
        return d.circle(np.clip(h, 0, D_IN), D_IN)[:3]
    return _geo0(h, k)


def install():
    d.D[K], d.slope[K], d.rough[K] = D_IN, 0.01, 0.013
    d.geo = _geo


def read(root: Path) -> pd.DataFrame:
    def rd(f):
        x = pd.read_csv(root / f, encoding="latin-1").dropna(how="all")
        x.index = pd.to_datetime(x.Date + " " + x.Time, format="%m/%d/%Y %H:%M:%S")
        x = x.rename(columns={x.columns[3]: "h", x.columns[5]: "q", x.columns[8]: "v"})[["h", "q", "v"]]
        return x[~x.index.duplicated()]
    i, u = rd("Inflow_Sewer.csv"), rd("Outflow_Sewer.csv")
    grid = pd.date_range(START, i.index.max().floor("5min"), freq="5min")
    x = i.reindex(grid)
    x["c"] = u.h.reindex(grid)
    p = pd.read_csv(root / "Precipitation_data.csv")
    p.index = pd.to_datetime(p.iloc[:, 0], format="%m/%d/%Y %H:%M")
    r = p.iloc[:, 1].astype(float)
    # each minute is assigned to the 5-min grid point at or after it (causal)
    pos = grid.searchsorted(r.index, side="left")
    ok = (pos < len(grid)) & (r.index > grid[0] - pd.Timedelta("5min"))
    x["r5"] = np.bincount(pos[ok], weights=r.values[ok], minlength=len(grid))
    x.loc[~x.h.between(0.0005, 10), "h"] = np.nan
    return x


def table(x: pd.DataFrame):
    n = lambda m: max(1, int(round(m / 5)))
    h = x.h.ffill(limit=n(15))
    valid = x.h.notna()
    hh = h.clip(upper=D_IN * 0.999)
    A, R, T = _geo(np.nan_to_num(hh.values, nan=0.01), K)
    A = pd.Series(np.where(hh.notna(), A, np.nan), index=x.index)
    Afull = np.pi * D_IN ** 2 / 4
    lag = lambda s, k: s.shift(k).fillna(s)
    f = pd.DataFrame(index=x.index)
    f["h_D"], f["R_D"], f["T_D"] = hh / D_IN, R / D_IN, T / D_IN
    fam = {"geometry": ["h_D", "R_D", "T_D"], "edge": [], "peak": [], "break": [], "return": [], "mass": [],
           "rain": [], "diamond": []}
    for m in (5, 15, 60, 180):
        f[f"edge_{m}"] = (hh - lag(hh, n(m))) / D_IN
        fam["edge"].append(f"edge_{m}")
    for m in (60, 360):
        f[f"above_min_{m}"] = (hh - hh.rolling(n(m), min_periods=1).min()) / D_IN
        f[f"below_max_{m}"] = (hh.rolling(n(m), min_periods=1).max() - hh) / D_IN
        fam["peak"] += [f"above_min_{m}", f"below_max_{m}"]
    f["hysteresis"] = np.sign(f["edge_15"]) * f["above_min_360"]
    fam["peak"].append("hysteresis")
    dh = hh.diff()
    f["break_max_15"] = dh.abs().rolling(n(15), min_periods=1).max() / D_IN
    f["break_std_60"] = dh.rolling(n(60), min_periods=2).std() / D_IN
    fam["break"] = ["break_max_15", "break_std_60"]
    tod = (x.index.hour * 60 + x.index.minute) / 1440.0
    f["tod_sin"], f["tod_cos"] = np.sin(2 * np.pi * tod), np.cos(2 * np.pi * tod)
    f["return_24h"] = (hh - lag(hh, n(1440))) / D_IN
    fam["return"] = ["tod_sin", "tod_cos", "return_24h"]
    f["mass_15"] = (A - lag(A, n(15))) / Afull
    f["mass_180"] = (A - lag(A, n(180))) / Afull
    fam["mass"] = ["mass_15", "mass_180"]
    for m in (15, 60, 180, 1440):
        f[f"rain_{m}"] = x.r5.rolling(n(m), min_periods=1).sum()
        fam["rain"].append(f"rain_{m}")
    c = x.c.ffill(limit=n(15))
    f["diamond_h_minus_outflow"] = (x.h - c) / D_IN
    f["outflow_D"] = c / D_OUT
    fam["diamond"] = ["diamond_h_minus_outflow", "outflow_D"]
    f.loc[~valid] = np.nan
    return f, fam


def regime(F, thr):
    e = F["edge_15"].values
    return np.where(e > thr, 2, np.where(e < -thr, 0, 1)) + 3 * (F["rain_60"].values > 0)


def run(root: Path, seed: int = 2026) -> dict:
    install()
    OUT.mkdir(parents=True, exist_ok=True)
    x = read(root)
    F, fam = table(x)
    ids = np.searchsorted(pd.to_datetime(CUTS), x.index, side="right")
    free = x.h.between(0.005, 0.9 * D_IN) & x.v.notna()
    parts = []
    for j in range(4):
        m = (ids == j) & free.values
        if j < 3:
            m &= (x.v > 0.02).values
        parts.append((F[m], x[m]))
    (Ft, xt), (Fs, xs), (Fc, xc), (Fe, xe) = parts
    present = list(fam)
    # validation grid (weighting x depth), as for the other field sites
    grid = []
    for weighted in (True, False):
        for depth, leaf in ((3, 200), (6, 100)):
            m = o.OmegaXAI(K, present, seed, max_iter=800, learning_rate=0.05, max_depth=depth, min_leaf=leaf,
                           weighted=weighted).fit(Ft, xt.v.values, fam, Fs, xs.v.values, refit=False)
            p = m.predict(Fs)
            ev = metrics(xs.v.values, p)["NRMSE"]
            eq = metrics(xs.q.values, p * _geo(xs.h.values, K)[0] * 1000)["NRMSE"]
            grid.append(dict(weighted=weighted, depth=depth, min_leaf=leaf, n_iter=m.n_iter, val_loss=(ev + eq) / 2))
    grid = pd.DataFrame(grid)
    grid.to_csv(OUT / "hyper_validation.csv", index=False)
    b = grid[grid.weighted].sort_values("val_loss").iloc[0]
    hp = dict(max_iter=800, learning_rate=0.05, max_depth=int(b.depth), min_leaf=int(b.min_leaf), weighted=True)
    Om = lambda fams: o.OmegaXAI(K, fams, seed, **hp)

    def val_loss(fams):
        m = Om(fams).fit(Ft, xt.v.values, fam, Fs, xs.v.values, refit=False)
        p = m.predict(Fs)
        return (metrics(xs.v.values, p)["NRMSE"] + metrics(xs.q.values, p * _geo(xs.h.values, K)[0] * 1000)["NRMSE"]) / 2

    path, current = [], ["geometry"]
    best = val_loss(current)
    path.append(dict(step=0, added="geometry", loss=best, accepted=True))
    while True:
        rest = [f for f in present if f not in current]
        if not rest:
            break
        trials = [(val_loss(current + [f]), f) for f in rest]
        l, f = min(trials)
        for lt, ft in trials:
            path.append(dict(step=len(current), added=ft, loss=lt, accepted=(ft == f and l <= best * 0.99)))
        if l <= best * 0.99:
            current.append(f); best = l
        else:
            break
    path.append(dict(step=-1, added="all (teacher)", loss=val_loss(present), accepted=False))
    pd.DataFrame(path).to_csv(OUT / "distillation.csv", index=False)
    model = Om(current).fit(Ft, xt.v.values, fam, Fs, xs.v.values)
    teacher = Om(present).fit(Ft, xt.v.values, fam, Fs, xs.v.values)
    geo_only = Om(["geometry"]).fit(Ft, xt.v.values, fam, Fs, xs.v.values)
    preds = {"SewerFlowPat-Ω XAI": model.predict(Fe), "Ω teacher (all motifs)": teacher.predict(Fe),
             "Ω geometry only": geo_only.predict(Fe)}
    # comparators
    _, _, _, mt = o.manning(xt.h.values, K)
    _, _, _, me = o.manning(xe.h.values, K)
    s = np.dot(mt, xt.v.values) / np.dot(mt, mt)
    preds["Calibrated Manning"] = s * me
    bb, aa = np.polyfit(np.log(xt.h.values), np.log(xt.v.values), 1)
    preds["Power-law rating"] = np.exp(aa) * xe.h.values ** bb
    H = lambda idx: np.column_stack([x.h.ffill().shift(k).reindex(idx).values for k in range(17)])
    Ht, He = H(xt.index), H(xe.index)
    Ht = np.where(np.isnan(Ht), Ht[:, :1], Ht)
    He = np.where(np.isnan(He), He[:, :1], He)
    sub = np.linspace(0, len(Ht) - 1, min(50000, len(Ht)), dtype=int)
    rf = RandomForestRegressor(n_estimators=60, min_samples_leaf=35, max_depth=12, n_jobs=2, random_state=seed).fit(Ht[sub], xt.v.values[sub])
    preds["Random forest, depth lags"] = rf.predict(He)
    gb = HistGradientBoostingRegressor(max_iter=100, max_leaf_nodes=15, min_samples_leaf=50, early_stopping=False,
                                       random_state=seed).fit(Ht[sub], xt.v.values[sub])
    preds["Gradient boosting, depth lags"] = gb.predict(He).clip(0)
    cols = teacher.cols
    nb = HistGradientBoostingRegressor(max_iter=model.n_iter or 300, learning_rate=0.05, max_depth=hp["max_depth"],
                                       min_samples_leaf=hp["min_leaf"], l2_regularization=1.0, early_stopping=False,
                                       random_state=seed).fit(Ft[cols].values, xt.v.values)
    preds["Boosting, motif inputs, no anchor"] = nb.predict(Fe[cols].values).clip(0)
    # intervals
    thr = float(np.quantile(np.abs(Ft["edge_15"].values[np.isfinite(Ft["edge_15"].values)]), 0.75))
    pc = model.predict(Fc)
    sc = np.abs(np.log(xc.v.values / pc))
    cc, ce = regime(Fc, thr), regime(Fe, thr)
    qv = np.empty(len(Fe))
    for c in np.unique(ce):
        r = np.sort(sc[cc == c]) if (cc == c).sum() >= 50 else np.sort(sc)
        qv[ce == c] = r[min(len(r) - 1, int(np.ceil(0.9 * (len(r) + 1))) - 1)]
    lo, hi = preds["SewerFlowPat-Ω XAI"] * np.exp(-qv), preds["SewerFlowPat-Ω XAI"] * np.exp(qv)
    A_e = _geo(xe.h.values, K)[0]
    y, z = xe.v.values, xe.q.values
    rows = []
    for nm, p in preds.items():
        mv, mq = metrics(y, p), metrics(z, p * A_e * 1000)
        rows.append(dict(method=nm, n=len(y), v_RMSE=mv["RMSE"], v_MAE=mv["MAE"], v_NSE=mv["NSE"], v_KGE=mv["KGE"],
                         v_bias=mv["bias"], q_RMSE=mq["RMSE"], q_MAE=mq["MAE"], q_NSE=mq["NSE"]))
    res = pd.DataFrame(rows).sort_values("v_RMSE")
    res.to_csv(OUT / "metrics.csv", index=False)
    day = xe.index.normalize()
    rng = np.random.default_rng(seed)
    L = pd.DataFrame({nm: np.abs(y - p) for nm, p in preds.items()}, index=xe.index).groupby(day).mean()
    LQ = pd.DataFrame({nm: np.abs(z - p * A_e * 1000) for nm, p in preds.items()}, index=xe.index).groupby(day).mean()
    pr = []
    for tgt, T in (("v", L), ("q", LQ)):
        idx = rng.integers(len(T), size=(5000, len(T)))
        for nm in T.columns:
            if nm == "SewerFlowPat-Ω XAI":
                continue
            dd = (T["SewerFlowPat-Ω XAI"] - T[nm]).values
            bs = dd[idx].mean(1)
            pr.append(dict(target=tgt, comparator=nm, days=len(dd), delta_MAE=dd.mean(), lo=np.quantile(bs, 0.025),
                           hi=np.quantile(bs, 0.975), p=wilcoxon(dd).pvalue))
    pr = pd.DataFrame(pr)
    out = []
    for _, g in pr.groupby("target"):
        g = g.sort_values("p").copy(); g["Holm"] = (g.p * np.arange(len(g), 0, -1)).cummax().clip(upper=1); out.append(g)
    pd.concat(out).to_csv(OUT / "paired.csv", index=False)
    info = dict(hyper=hp, families=current, n_trees=model.n_iter, scale=model.scale,
                n=[len(p[1]) for p in parts], test_period=[str(xe.index.min()), str(xe.index.max())],
                coverage_v=float(np.mean((y >= lo) & (y <= hi))), width_v=float(np.mean(hi - lo)),
                share_negative_velocity_test=float(np.mean(y < 0)))
    (OUT / "summary.json").write_text(json.dumps(info, indent=2))
    pe = pd.DataFrame({"h": xe.h.values, "c": xe.c.values, "v": y, "q": z, "A": A_e, "lo": lo, "hi": hi,
                       "g": model.correction(Fe)}, index=xe.index)
    for nm, p in preds.items():
        pe["v_" + nm] = p
    pe.to_csv(OUT / "predictions.csv.gz", float_format="%.6g")
    return info
