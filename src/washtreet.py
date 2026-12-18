"""External laboratory test on the WASHTREET street-drainage facility (Naves et al., 2019/2020).

The protocol is fixed in washtreet/PROTOCOL.md. Model building uses only the hydraulic tests in the
"O" configuration; the wash-off tests are scored once by `evaluate`.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor

from .data import circle

D = 0.190          # pipe 5 diameter (m)
SLOPE = 0.0052     # pipe 5 slope
N_REF = 0.010      # assumed reference roughness (no value given for the facility)
CLIP = 1.2
FAMILIES = ["geometry", "edge", "peak", "break", "mass", "diamond"]
OUT = Path("results/washtreet")


def read_test(folder: Path) -> pd.DataFrame:
    """1 s means of depths S5, S6 (m) and outlet discharge (L/s); causal 10 s smoothing of depth."""
    d = pd.read_csv(folder / "Depth_Processed(mm).csv", sep=";")
    q = pd.read_csv(folder / "Flow_Processed(Ls).csv", sep=None, engine="python")
    q.columns = [c.strip().lstrip("﻿") for c in q.columns]
    d.columns = [c.strip().lstrip("﻿") for c in d.columns]
    d = d.set_index("Time(s)")[["S5(mm)", "S6(mm)"]]
    q = q.set_index("Time(s)")[["Q_Outlet(L/s)"]]
    d.index = pd.to_timedelta(d.index, unit="s")
    q.index = pd.to_timedelta(q.index, unit="s")
    x = d.resample("1s").mean().join(q.resample("1s").mean(), how="outer")
    x.columns = ["s5", "s6", "q"]
    for c in ["s5", "s6"]:
        x[c] = (x[c].rolling(10, min_periods=1).mean() / 1000).clip(lower=0)
    x["test"] = folder.name
    return x


def features(x: pd.DataFrame) -> pd.DataFrame:
    h = x.s6.clip(upper=D - 1e-4)
    A, R, T, *_ = circle(np.maximum(h.values, 1e-6), D)
    f = pd.DataFrame(index=x.index)
    f["h_D"], f["R_D"], f["T_D"] = h / D, R / D, T / D
    lag = lambda s, n: s.shift(n).fillna(s)
    for k in (2, 5, 15, 45):
        f[f"edge_{k}"] = (h - lag(h, k)) / D
    for k in (30, 120):
        f[f"above_min_{k}"] = (h - h.rolling(k, min_periods=1).min()) / D
        f[f"below_max_{k}"] = (h.rolling(k, min_periods=1).max() - h) / D
    dh = h.diff().fillna(0)
    f["break_max_10"] = dh.abs().rolling(10, min_periods=1).max() / D
    f["break_std_30"] = dh.rolling(30, min_periods=2).std().fillna(0) / D
    Aser = pd.Series(A, index=x.index)
    Afull = np.pi * D ** 2 / 4
    f["mass_5"] = (Aser - lag(Aser, 5)) / Afull
    f["mass_30"] = (Aser - lag(Aser, 30)) / Afull
    f["diamond_s5_minus_s6"] = (x.s5 - x.s6) / D
    f["A"] = A
    f["vM"] = R ** (2 / 3) * np.sqrt(SLOPE) / N_REF
    return f


FAM = {"geometry": ["h_D", "R_D", "T_D"], "edge": ["edge_2", "edge_5", "edge_15", "edge_45"],
       "peak": ["above_min_30", "below_max_30", "above_min_120", "below_max_120"],
       "break": ["break_max_10", "break_std_30"], "mass": ["mass_5", "mass_30"],
       "diamond": ["diamond_s5_minus_s6"]}


def scored(x: pd.DataFrame) -> np.ndarray:
    return (x.s6.values >= 0.001) & np.isfinite(x.q.values) & (x.q.values > 0)


class Anchored:
    def __init__(self, families, n_iter=None, max_iter=400):
        self.families, self.n_iter, self.max_iter = list(families), n_iter, max_iter

    def fit(self, F, q):
        qa = F.A.values * F.vM.values * 1000
        self.s = float(np.dot(qa, q) / np.dot(qa, qa))
        cols = [c for f in self.families for c in FAM[f]]
        self.cols = cols
        y = np.log(q / (self.s * qa))
        it = self.n_iter or self.max_iter
        self.m = HistGradientBoostingRegressor(max_iter=it, learning_rate=0.05, max_depth=3, min_samples_leaf=50,
                                               l2_regularization=1.0, early_stopping=False,
                                               random_state=2026).fit(F[cols].values, y, sample_weight=(q / q.mean()) ** 2)
        return self

    def staged(self, F):
        qa = self.s * F.A.values * F.vM.values * 1000
        for g in self.m.staged_predict(F[self.cols].values):
            yield qa * np.exp(np.clip(g, -CLIP, CLIP))

    def predict(self, F):
        qa = self.s * F.A.values * F.vM.values * 1000
        return qa * np.exp(np.clip(self.m.predict(F[self.cols].values), -CLIP, CLIP))


def nrmse(y, p):
    return np.sqrt(np.mean((p - y) ** 2)) / np.mean(y)


def loto(train: dict, families) -> tuple:
    """Leave-one-training-test-out: mean NRMSE at every 10th tree, best tree count."""
    curves = []
    for held in train:
        tr = pd.concat([train[t] for t in train if t != held])
        m = Anchored(families).fit(tr, tr.q.values)
        te = train[held]
        curves.append([nrmse(te.q.values, p) for i, p in enumerate(m.staged(te), 1)])
    c = np.mean(curves, axis=0)
    idx = np.arange(9, len(c), 10)
    j = idx[np.argmin(c[idx])]
    return float(c[j]), int(j + 1)


def select(train: dict) -> dict:
    path = []
    current = ["geometry"]
    best, nit = loto(train, current)
    path.append(dict(step=0, added="geometry", loss=best, n_trees=nit, accepted=True))
    while True:
        rest = [f for f in FAMILIES if f not in current]
        if not rest:
            break
        trials = [(loto(train, current + [f]), f) for f in rest]
        (l, n), f = min(trials, key=lambda t: t[0][0])
        for (lt, nt), ft in trials:
            path.append(dict(step=len(current), added=ft, loss=lt, n_trees=nt,
                             accepted=(ft == f and l <= best * 0.99)))
        if l <= best * 0.99:
            current.append(f); best, nit = l, n
        else:
            break
    return dict(families=current, n_trees=nit, loss=best, path=path)


def prepare(folders) -> dict:
    out = {}
    for fo in folders:
        x = read_test(fo)
        F = features(x).join(x[["q", "s5", "s6"]])
        out[fo.name] = F[scored(x)].copy()
    return out


def develop(hyd_root: Path) -> dict:
    """Model building on the three 'O' hydraulic tests only."""
    OUT.mkdir(parents=True, exist_ok=True)
    train = prepare(sorted(p for p in hyd_root.glob("HY*_O")))
    sel = select(train)
    pd.DataFrame(sel["path"]).to_csv(OUT / "selection_path.csv", index=False)
    # leave-one-test-out residuals for the conformal intervals
    res = []
    for held in train:
        tr = pd.concat([train[t] for t in train if t != held])
        m = Anchored(sel["families"], n_iter=sel["n_trees"]).fit(tr, tr.q.values)
        te = train[held]
        res.append(pd.DataFrame({"r": np.abs(np.log(te.q.values / m.predict(te))), "e5": te.edge_5.values}))
    res = pd.concat(res)
    thr = float(np.quantile(np.abs(pd.concat(train.values()).edge_5.values), 0.75))
    cell = np.where(res.e5 > thr, 2, np.where(res.e5 < -thr, 0, 1))
    qcell = {}
    for c in (0, 1, 2):
        r = np.sort(res.r.values[cell == c])
        k = min(len(r) - 1, int(np.ceil(0.9 * (len(r) + 1))) - 1)
        qcell[c] = float(r[k])
    info = dict(families=sel["families"], n_trees=sel["n_trees"], loto_nrmse=sel["loss"], threshold=thr,
                q_cells=qcell, training_tests=list(train), n_training_records=int(sum(len(v) for v in train.values())))
    (OUT / "development.json").write_text(json.dumps(info, indent=2))
    return info


def evaluate(hyd_root: Path, wash_root: Path) -> pd.DataFrame:
    """Single scoring of the wash-off tests with the frozen development choices."""
    info = json.loads((OUT / "development.json").read_text())
    train = prepare(sorted(p for p in hyd_root.glob("HY*_O")))
    folders=sorted(p for p in wash_root.glob("ST*_O") if p.is_dir())
    names=["Depth_Processed(mm).csv","Flow_Processed(Ls).csv"]
    availability=pd.DataFrame([dict(test=p.name,depth=(p/names[0]).is_file(),flow=(p/names[1]).is_file())
                               for p in folders],columns=["test","depth","flow"])
    availability.to_csv(OUT/"input_availability.csv",index=False)
    frozen={"ST02","ST10","ST12","ST20","ST22","ST24","ST26","ST30"}
    eligible=[p for p in folders if p.name.split("_")[0] in frozen and all((p/n).is_file() for n in names)]
    if len(eligible)!=8 or {p.name.split("_")[0] for p in eligible}!=frozen:
        raise ValueError("The eight archived experiments cannot be matched. See input_availability.csv")
    test = prepare(eligible)
    tr = pd.concat(train.values())
    q = tr.q.values
    preds = {}
    qa_tr = tr.A.values * tr.vM.values * 1000
    preds["Reference Manning"] = lambda F: F.A.values * F.vM.values * 1000
    s = float(np.dot(qa_tr, q) / np.dot(qa_tr, qa_tr))
    preds["Calibrated Manning"] = lambda F, s=s: s * F.A.values * F.vM.values * 1000
    b, la = np.polyfit(np.log(tr.s6.values), np.log(q), 1)
    preds["Power-law rating"] = lambda F, b=b, la=la: np.exp(la) * F.s6.values ** b
    lag_tr = np.column_stack([pd.concat([v.s6.shift(k).fillna(v.s6) for v in train.values()]).values for k in range(17)])
    rf = RandomForestRegressor(n_estimators=200, min_samples_leaf=10, random_state=2026, n_jobs=2).fit(lag_tr, q)
    preds["Random forest, depth lags"] = lambda F: rf.predict(np.column_stack([F.s6.shift(k).fillna(F.s6).values for k in range(17)]))
    cols = [c for f in FAMILIES for c in FAM[f]]
    hgb = HistGradientBoostingRegressor(max_iter=info["n_trees"], learning_rate=0.05, max_depth=3, min_samples_leaf=50,
                                        l2_regularization=1.0, random_state=2026).fit(tr[cols].values, q)
    preds["Boosting, motif inputs, no anchor"] = lambda F: np.clip(hgb.predict(F[cols].values), 0, None)
    om = Anchored(info["families"], n_iter=info["n_trees"]).fit(tr, q)
    preds["SewerFlowPat-Ω XAI"] = om.predict
    rows, per, keep = [], [], []
    for name, f in preds.items():
        for t, F in test.items():
            p = f(F)
            y = F.q.values
            m5 = F.s6.values >= 0.005
            per.append(dict(method=name, test=t, n=len(y), rmse=np.sqrt(np.mean((p - y) ** 2)),
                            nse=1 - np.mean((p - y) ** 2) / np.var(y),
                            volume_error_pct=100 * (p.sum() - y.sum()) / y.sum(),
                            peak_error_pct=100 * (p.max() - y.max()) / y.max(),
                            v_rmse=np.sqrt(np.mean(((p - y)[m5] / 1000 / F.A.values[m5]) ** 2)) if m5.any() else np.nan))
            keep.append(pd.DataFrame({"method": name, "test": t, "t_s": F.index.total_seconds(), "h": F.s6.values,
                                      "q": y, "q_hat": p}))
    per = pd.DataFrame(per)
    allp = pd.concat(keep)
    for name, g in allp.groupby("method", sort=False):
        e = g.q_hat - g.q
        r = np.corrcoef(g.q, g.q_hat)[0, 1]
        kge = 1 - np.sqrt((r - 1) ** 2 + (g.q_hat.std() / g.q.std() - 1) ** 2 + (g.q_hat.mean() / g.q.mean() - 1) ** 2)
        pt = per[per.method == name]
        rows.append(dict(method=name, n=len(g), q_rmse=np.sqrt(np.mean(e ** 2)), q_mae=np.mean(np.abs(e)),
                         q_bias=e.mean(), nse=1 - np.mean(e ** 2) / g.q.var(ddof=0), kge=kge,
                         median_abs_volume_error_pct=pt.volume_error_pct.abs().median(),
                         median_abs_peak_error_pct=pt.peak_error_pct.abs().median(),
                         v_rmse_pooled=np.nanmean(pt.v_rmse)))
    pooled = pd.DataFrame(rows)
    # intervals for the proposed model
    g = allp[allp.method == "SewerFlowPat-Ω XAI"]
    e5 = pd.concat([F.edge_5 for F in test.values()]).values
    cell = np.where(e5 > info["threshold"], 2, np.where(e5 < -info["threshold"], 0, 1))
    qv = np.array([info["q_cells"][str(c)] for c in cell])
    lo, hi = g.q_hat.values * np.exp(-qv), g.q_hat.values * np.exp(qv)
    cover = np.mean((g.q.values >= lo) & (g.q.values <= hi))
    allp.loc[allp.method == "SewerFlowPat-Ω XAI", "lo"] = lo
    allp.loc[allp.method == "SewerFlowPat-Ω XAI", "hi"] = hi
    # paired per-test comparison
    rng = np.random.default_rng(2026)
    base = per[per.method == "SewerFlowPat-Ω XAI"].set_index("test").rmse
    pr = []
    for name in preds:
        if name == "SewerFlowPat-Ω XAI":
            continue
        other = per[per.method == name].set_index("test").rmse.loc[base.index]
        dlt = (base - other).values
        bs = dlt[rng.integers(len(dlt), size=(5000, len(dlt)))].mean(1)
        pr.append(dict(comparator=name, tests=len(dlt), mean_delta_rmse=dlt.mean(), lo=np.quantile(bs, 0.025),
                       hi=np.quantile(bs, 0.975), wins=int((dlt < 0).sum()), p=wilcoxon(dlt).pvalue))
    pr = pd.DataFrame(pr).sort_values("p")
    pr["Holm"] = (pr.p * np.arange(len(pr), 0, -1)).cummax().clip(upper=1)
    pooled.to_csv(OUT / "external_pooled.csv", index=False)
    per.to_csv(OUT / "external_per_test.csv", index=False)
    pr.to_csv(OUT / "external_paired.csv", index=False)
    allp.to_csv(OUT / "external_predictions.csv.gz", index=False, float_format="%.6g")
    (OUT / "external_intervals.json").write_text(json.dumps(dict(coverage=cover, mean_width_Ls=float(np.mean(hi - lo)),
                                                                n=int(len(lo))), indent=2))
    (OUT / "external_meta.json").write_text(json.dumps(dict(test_tests=list(test), n_test_records=int(sum(len(v) for v in test.values())),
                                                            calibrated_scale=s, rating=[float(b), float(la)],
                                                            omega_scale=om.s), indent=2))
    return pooled
