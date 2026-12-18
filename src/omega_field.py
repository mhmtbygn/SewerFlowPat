"""SewerFlowPat-Omega XAI: physics-anchored motif correction for a single level gauge.

The estimator predicts the section-mean velocity that a calibrated velocity instrument would report,
from the current depth, its causal history, the clock and (where available) rainfall and a second
level sensor. No velocity or discharge reading enters any input array.

    v_hat = v_M(h) * exp(g(phi))

v_M is the Manning velocity of the mapped section with a reference slope and roughness, and g is a
bounded sum of shallow regression trees fitted on causal motif features phi. The anchor keeps the
depth-velocity shape of open-channel flow when a depth falls outside the training range.
"""

from __future__ import annotations

import json
from time import perf_counter

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor

from . import data as d
from .analysis import metrics
from .field import windows

R = d.R
G_ACC = 9.81

# Motif families. Each family is a block of causal features. "rain" and "diamond" exist only where
# the site supplies the corresponding instruments.
FAMILIES = ["geometry", "edge", "peak", "break", "return", "mass", "rain", "diamond"]

CLIP = 1.2  # bound on |g|, identical to the scalar correction


def _lag(s: pd.Series, n: int) -> pd.Series:
    """Causal lag. Missing prehistory or gaps revert to the current value."""
    out = s.shift(n)
    return out.fillna(s)


def _rain(index: pd.DatetimeIndex) -> pd.DataFrame:
    """Mean tip depth of the three Graz gauges on the analysis grid, summed over past windows."""
    step = (index[1] - index[0])
    total = pd.Series(0.0, index=index)
    files = sorted((d.raw / "g/precipitation data").glob("*.csv"))
    for f in files:
        r = pd.read_csv(f, index_col=0, parse_dates=True).iloc[:, 0]
        r.index = r.index.tz_localize(None)
        # each tip is assigned to the next grid point at or after it (causal)
        pos = index.searchsorted(r.index, side="left")
        ok = (pos < len(index)) & (r.index >= index[0])
        total += pd.Series(np.bincount(pos[ok], weights=r.values[ok], minlength=len(index)), index=index)
    total /= max(1, len(files))
    out = {}
    for minutes in (15, 60, 180, 1440):
        n = max(1, int(pd.Timedelta(f"{minutes}min") / step))
        out[f"rain_{minutes}"] = total.rolling(n, min_periods=1).sum()
    return pd.DataFrame(out)


def motif_table(x: pd.DataFrame, k: str) -> tuple[pd.DataFrame, dict]:
    """Causal motif features on the regular grid of one site.

    Returns the feature table (NaN where the current depth is missing) and a dictionary mapping
    each motif family to its column names.
    """
    step = 1 if k == "E" else 3
    n = lambda minutes: max(1, int(round(minutes / step)))
    D = d.D[k]
    h = x.h.ffill(limit=n(15))
    valid = x.h.notna()
    hh = h  # Preserve long gaps; never use a full-series statistic.
    A, Rh, T = d.geo(hh.clip(0.001, D - 0.001).values, k)
    Afull = d.geo(np.array([D - 0.001]), k)[0][0]
    A = pd.Series(A, index=x.index)
    f = pd.DataFrame(index=x.index)
    fam = {}
    # Geometry: where on the section the water surface lies
    f["h_D"] = hh / D
    f["R_D"] = Rh / D
    f["T_D"] = T / D
    fam["geometry"] = ["h_D", "R_D", "T_D"]
    # Edge: directed depth change over several horizons (UP / DOWN)
    fam["edge"] = []
    for m in (3, 15, 60, 180):
        c = f"edge_{m}"
        f[c] = (hh - _lag(hh, n(m))) / D
        fam["edge"].append(c)
    # Peak, valley and hysteresis: position of the current depth inside its recent envelope
    fam["peak"] = []
    for m in (60, 360):
        w = n(m)
        f[f"above_min_{m}"] = (hh - hh.rolling(w, min_periods=1).min()) / D
        f[f"below_max_{m}"] = (hh.rolling(w, min_periods=1).max() - hh) / D
        fam["peak"] += [f"above_min_{m}", f"below_max_{m}"]
    f["hysteresis"] = np.sign(f["edge_15"]) * f["above_min_360"]
    fam["peak"].append("hysteresis")
    # Break: abrupt change and short-term roughness of the level trace
    dh = hh.diff().fillna(0.0)
    f["break_max_15"] = dh.abs().rolling(n(15), min_periods=1).max() / D
    f["break_std_60"] = dh.rolling(n(60), min_periods=2).std().fillna(0.0) / D
    fam["break"] = ["break_max_15", "break_std_60"]
    # Return / loop: the diurnal cycle of dry-weather flow and the return to yesterday's state
    tod = (x.index.hour * 60 + x.index.minute) / 1440.0
    f["tod_sin"] = np.sin(2 * np.pi * tod)
    f["tod_cos"] = np.cos(2 * np.pi * tod)
    f["return_24h"] = (hh - _lag(hh, n(1440))) / D
    fam["return"] = ["tod_sin", "tod_cos", "return_24h"]
    # Mass: storage change of the wetted area (continuity, per unit length)
    f["mass_15"] = (A - _lag(A, n(15))) / Afull
    f["mass_180"] = (A - _lag(A, n(180))) / Afull
    fam["mass"] = ["mass_15", "mass_180"]
    if k == "G":
        try:
            if len(x.index) < 2 or not list((d.raw / "g/precipitation data").glob("*.csv")):
                raise FileNotFoundError("rain record unavailable")
            rain = _rain(x.index)
        except Exception:  # rain gauges not supplied: the inputs stay missing (trees route NaN natively)
            rain = pd.DataFrame({f"rain_{m}": np.nan for m in (15, 60, 180, 1440)}, index=x.index)
        f = f.join(rain)
        fam["rain"] = list(rain.columns)
        c = x.c.ffill(limit=n(15))
        o = x.o.ffill(limit=n(15))
        f["diamond_h_minus_chamber"] = (hh - c) / D
        f["chamber_D"] = c / D
        f["overflow_level"] = o
        fam["diamond"] = ["diamond_h_minus_chamber", "chamber_D", "overflow_level"]
    else:
        fam["rain"] = []
        fam["diamond"] = []
    f.loc[~valid] = np.nan
    return f, fam


def manning(x_h: np.ndarray, k: str) -> tuple:
    A, Rh, T = d.geo(np.clip(x_h, 0.001, d.D[k] - 0.001), k)
    return A, Rh, T, Rh ** (2 / 3) * np.sqrt(d.slope[k]) / d.rough[k]


class OmegaXAI:
    """Physics-anchored motif correction. Fit on development labels only."""

    def __init__(self, k: str, families: list[str], seed: int = 2026, max_iter: int = 600,
                 learning_rate: float = 0.05, max_depth: int = 3, min_leaf: int = 200,
                 weighted: bool = False):
        self.k, self.families, self.seed, self.weighted = k, list(families), seed, weighted
        self.params = dict(max_iter=max_iter, learning_rate=learning_rate, max_depth=max_depth,
                           min_samples_leaf=min_leaf, l2_regularization=1.0,
                           early_stopping=False, random_state=seed)

    def columns(self, fam: dict) -> list[str]:
        return [c for f in self.families for c in fam.get(f, [])]

    def fit(self, F: pd.DataFrame, v: np.ndarray, fam: dict, Fval=None, vval=None,
            refit: bool = True) -> "OmegaXAI":
        self.cols = self.columns(fam)
        _, _, _, m = manning(F["h_D"].values * d.D[self.k], self.k)
        # one free scale: calibrated Manning (unweighted least squares on velocity)
        self.scale = float(np.dot(m, v) / np.dot(m, m))
        y = np.log(v / (self.scale * m))
        w = (v / v.mean()) ** 2 if self.weighted else None
        if not self.cols:
            self.model, self.n_iter = None, 0
            return self
        self.model = HistGradientBoostingRegressor(**self.params).fit(F[self.cols].values, y, sample_weight=w)
        self.n_iter = self.params["max_iter"]
        if Fval is not None:
            # choose the number of trees on the selection partition (velocity RMSE)
            _, _, _, mv = manning(Fval["h_D"].values * d.D[self.k], self.k)
            best, arg = np.inf, 1
            for i, g in enumerate(self.model.staged_predict(Fval[self.cols].values), start=1):
                if i % 10 and i != self.params["max_iter"]:
                    continue
                e = np.sqrt(np.mean((self.scale * mv * np.exp(np.clip(g, -CLIP, CLIP)) - vval) ** 2))
                if e < best:
                    best, arg = e, i
            self.n_iter, self.val_rmse = arg, best
            if refit:
                p = dict(self.params, max_iter=arg)
                self.model = HistGradientBoostingRegressor(**p).fit(F[self.cols].values, y, sample_weight=w)
            else:
                self._best_stage = arg
        return self

    def correction(self, F: pd.DataFrame) -> np.ndarray:
        if self.model is None:
            return np.zeros(len(F))
        stage = getattr(self, "_best_stage", None)
        if stage is None:
            g = self.model.predict(F[self.cols].values)
        else:
            for i, g in enumerate(self.model.staged_predict(F[self.cols].values), start=1):
                if i == stage:
                    break
        return np.clip(g, -CLIP, CLIP)

    def predict(self, F: pd.DataFrame) -> np.ndarray:
        _, _, _, m = manning(F["h_D"].values * d.D[self.k], self.k)
        return self.scale * m * np.exp(self.correction(F))


def regime(F: pd.DataFrame, k: str, thr: float) -> np.ndarray:
    """Mondrian cells for interval calibration: rising / steady / falling, and wet / dry at Graz."""
    e = F["edge_15"].values
    cell = np.where(e > thr, 2, np.where(e < -thr, 0, 1))
    if k == "G":
        cell = cell + 3 * (F["rain_60"].values > 0)
    return cell


def conformal_rank(residuals, alpha=0.1):
    """Finite-sample order statistic for new fits. Archived bounds are left unchanged."""
    a=np.asarray(residuals,dtype=float).ravel()
    if a.size==0 or not np.isfinite(a).all() or not 0<alpha<1 or np.any(a<0):
        raise ValueError("finite nonnegative calibration scores and 0 < alpha < 1 required")
    rank=int(np.ceil((1-alpha)*(len(a)+1)))
    return float(np.partition(a,rank-1)[rank-1]) if rank<=len(a) else float("inf")


def conformal(F_cal, v_cal, p_cal, F_test, p_test, k, thr, alpha=0.1):
    """Split-conformal multiplicative intervals in log velocity, calibrated per regime cell."""
    s = np.abs(np.log(v_cal / p_cal))
    c_cal, c_test = regime(F_cal, k, thr), regime(F_test, k, thr)
    q_all = conformal_rank(s,alpha)
    q = np.full(len(p_test), q_all)
    table = []
    for c in np.unique(np.r_[c_cal, c_test]):
        m = c_cal == c
        if m.sum() >= 50:
            qc = conformal_rank(s[m],alpha)
        else:
            qc = q_all
        q[c_test == c] = qc
        table.append(dict(cell=int(c), n_cal=int(m.sum()), n_test=int((c_test == c).sum()), q=float(qc)))
    return p_test * np.exp(-q), p_test * np.exp(q), table


def interval_scores(y, lo, hi, alpha=0.1):
    cov = np.mean((y >= lo) & (y <= hi))
    w = np.mean(hi - lo)
    score = np.mean(hi - lo + 2 / alpha * ((lo - y).clip(0) + (y - hi).clip(0)))
    return dict(coverage=cov, width=w, score=score, error=abs(cov - (1 - alpha)))


def partitions(k: str, cfg: dict):
    """Regular grid, the four chronological partitions and the exact scored rows of the scalar correction."""
    x = d.series(k)
    ids = np.searchsorted(pd.to_datetime(cfg["cuts"][k]), x.index, side="right")
    rows = []
    for j in range(4):
        s, _ = windows(x[ids == j])
        rows.append(s.index)
    return x, ids, rows


def hyper_search(k: str, cfg: dict) -> pd.DataFrame:
    """Validation grid: weighting x (depth, leaf size). Test records are not touched."""
    x, ids, rows = partitions(k, cfg)
    F, fam = motif_table(x, k)
    fam = {f: c for f, c in fam.items() if c}
    (Ft, xt), (Fs, xs) = [(F.loc[r], x.loc[r]) for r in rows[:2]]
    present = [f for f in FAMILIES if f in fam]
    out = []
    for weighted in (True, False):
        for depth, lr, leaf in ((3, 0.05, 200), (6, 0.05, 100)):
            m = OmegaXAI(k, present, cfg["seed"], max_iter=800, learning_rate=lr, max_depth=depth,
                         min_leaf=leaf, weighted=weighted).fit(Ft, xt.v.values, fam, Fs, xs.v.values, refit=False)
            p = m.predict(Fs)
            ev = metrics(xs.v.values, p)["NRMSE"]
            eq = metrics(xs.q.values, p * d.geo(xs.h.values, k)[0] * 1000)["NRMSE"]
            out.append(dict(site=k, weighted=weighted, depth=depth, lr=lr, min_leaf=leaf, n_iter=m.n_iter,
                            val_v_NRMSE=ev, val_q_NRMSE=eq, val_loss=(ev + eq) / 2))
    return pd.DataFrame(out)


def hyper(k: str) -> dict:
    """Hyperparameters chosen on the selection partition (validation loss)."""
    g = pd.read_csv(R / "omega_hyper_validation.csv")
    # velocity-squared weights make the log-ratio loss a first-order approximation of the velocity
    # squared error (Lemma 2); tree depth and leaf size are then chosen on validation
    b = g[(g.site == k) & g.weighted].sort_values("val_loss").iloc[0]
    return dict(max_iter=800, learning_rate=float(b.lr), max_depth=int(b.depth),
                min_leaf=int(b.min_leaf), weighted=bool(b.weighted))


def run_site(k: str, cfg: dict) -> dict:
    seed = cfg["seed"]
    hp = hyper(k)
    Omega = lambda fams: OmegaXAI(k, fams, seed, **hp)
    x, ids, rows = partitions(k, cfg)
    tic = perf_counter()
    F, fam = motif_table(x, k)
    feat_s = perf_counter() - tic
    fam = {f: c for f, c in fam.items() if c}
    sets = [(F.loc[r], x.loc[r]) for r in rows]
    (Ft, xt), (Fs, xs), (Fc, xc), (Fe, xe) = sets
    vt, vs, vc, ve = [s.v.values for _, s in sets]
    qe = xe.q.values
    present = [f for f in FAMILIES if f in fam]
    # 1. Full teacher: every available family
    teacher = Omega(present).fit(Ft, vt, fam, Fs, vs)
    # 2. Physics-first forward distillation. Start from the anchor with its geometry correction and
    #    add one motif family at a time only if it lowers the validation loss by at least 1 %.
    def val_loss(families):
        m = Omega(families).fit(Ft, vt, fam, Fs, vs, refit=False)
        p = m.predict(Fs)
        ev = metrics(vs, p)["NRMSE"]
        eq = metrics(xs.q.values, p * d.geo(xs.h.values, k)[0] * 1000)["NRMSE"]
        return (ev + eq) / 2
    path = []
    current = ["geometry"]
    best_loss = val_loss(current)
    path.append(dict(step=0, added="geometry", families="geometry", loss=best_loss, size=1, accepted=True))
    tol = 0.01
    while True:
        rest = [f for f in present if f not in current]
        if not rest:
            break
        trials = [(val_loss(current + [f]), f) for f in rest]
        l, f = min(trials)
        step = len(current)
        for lt, ft in trials:
            path.append(dict(step=step, added=ft, families="+".join(current + [ft]), loss=lt,
                             size=len(current) + 1, accepted=(ft == f and l <= best_loss * (1 - tol))))
        if l <= best_loss * (1 - tol):
            current.append(f)
            best_loss = l
        else:
            break
    teacher_loss = val_loss(present)
    path.append(dict(step=-1, added="all (teacher)", families="+".join(present), loss=teacher_loss,
                     size=len(present), accepted=False))
    pd.DataFrame(path).to_csv(R / f"omega_distillation_{k}.csv", index=False)
    distilled = Omega(current).fit(Ft, vt, fam, Fs, vs)
    # 3. Comparators on the same motif inputs and ablations of the anchor
    preds = {"OmegaXAI": distilled.predict(Fe), "OmegaTeacher": teacher.predict(Fe)}
    cols = teacher.cols
    tm = perf_counter()
    rf = RandomForestRegressor(n_estimators=150, min_samples_leaf=35, max_depth=14, n_jobs=2,
                               random_state=seed).fit(Ft[cols].values, vt)
    preds["ForestMotif"] = rf.predict(Fe[cols].values)
    rf_s = perf_counter() - tm
    hgb = HistGradientBoostingRegressor(max_iter=distilled.n_iter or 300, learning_rate=hp["learning_rate"],
                                        max_depth=hp["max_depth"], min_samples_leaf=hp["min_leaf"],
                                        l2_regularization=1.0, random_state=seed,
                                        early_stopping=False).fit(Ft[cols].values, vt)
    preds["BoostMotifNoAnchor"] = hgb.predict(Fe[cols].values).clip(0)
    geo_only = Omega(["geometry"]).fit(Ft, vt, fam, Fs, vs)
    hu = pd.read_csv(R / "omega_hyper_validation.csv")
    bu = hu[(hu.site == k) & ~hu.weighted].sort_values("val_loss").iloc[0]
    unw = OmegaXAI(k, current, seed, max_iter=800, learning_rate=float(bu.lr), max_depth=int(bu.depth),
                   min_leaf=int(bu.min_leaf), weighted=False).fit(Ft, vt, fam, Fs, vs)
    preds["OmegaUnweighted"] = unw.predict(Fe)
    preds["OmegaGeometryOnly"] = geo_only.predict(Fe)
    # 4. Intervals
    thr = np.quantile(np.abs(Ft["edge_15"].values), 0.75)
    pc = distilled.predict(Fc)
    lo, hi, table = conformal(Fc, vc, pc, Fe, preds["OmegaXAI"], k, thr)
    # global (single-cell) version for comparison
    s = np.abs(np.log(vc / pc))
    qg = conformal_rank(s)
    pd.DataFrame({"cell":regime(Fc,k,thr),"absolute_log_error":s},index=Fc.index).to_csv(
        R / f"calibration_scores_{k}.csv.gz",float_format="%.17g")
    lo_g, hi_g = preds["OmegaXAI"] * np.exp(-qg), preds["OmegaXAI"] * np.exp(qg)
    A_e = d.geo(xe.h.values, k)[0]
    rows_out = []
    for nm, p in preds.items():
        for target, obs, pp in [("v", ve, p), ("q", qe, p * A_e * 1000)]:
            rows_out.append(dict(site=k, target=target, method=nm, **metrics(obs, pp)))
    ints = []
    for nm, (a, b) in {"Mondrian": (lo, hi), "Global": (lo_g, hi_g)}.items():
        ints.append(dict(site=k, target="v", calibration=nm, **interval_scores(ve, a, b)))
        ints.append(dict(site=k, target="q", calibration=nm,
                         **interval_scores(qe, a * A_e * 1000, b * A_e * 1000)))
    # 5. Store per-row test predictions aligned with the rows of the scalar correction
    out = pd.DataFrame(index=xe.index)
    out["h"] = xe.h.values
    out["v"] = ve
    out["q"] = qe
    out["A"] = A_e
    out["vM"] = distilled.scale * manning(xe.h.values, k)[3]
    out["g"] = distilled.correction(Fe)
    for nm, p in preds.items():
        out["v_" + nm] = p
    out["v_lo"], out["v_hi"] = lo, hi
    out["cell"] = regime(Fe, k, thr)
    for c in teacher.cols:
        out["f_" + c] = Fe[c].values
    out.to_csv(R / f"omega_predictions_{k}.csv.gz", float_format="%.17g")
    # 6. Family importance by refitting without each retained family (signed and absolute)
    imp = []
    full = preds["OmegaXAI"]
    for f in distilled.families:
        rest = [c for c in distilled.families if c != f]
        m = Omega(rest).fit(Ft, vt, fam, Fs, vs)
        p = m.predict(Fe)
        imp.append(dict(site=k, family=f, mean_signed=float(np.mean(full - p)),
                        mean_abs=float(np.mean(np.abs(full - p))),
                        rmse_without=metrics(ve, p)["RMSE"], rmse_with=metrics(ve, full)["RMSE"]))
    for f in [c for c in present if c not in distilled.families]:
        m = Omega(distilled.families + [f]).fit(Ft, vt, fam, Fs, vs)
        p = m.predict(Fe)
        imp.append(dict(site=k, family=f, mean_signed=float(np.mean(p - full)),
                        mean_abs=float(np.mean(np.abs(p - full))),
                        rmse_without=metrics(ve, full)["RMSE"], rmse_with=metrics(ve, p)["RMSE"],
                        note="added back"))
    pd.DataFrame(imp).to_csv(R / f"omega_family_importance_{k}.csv", index=False)
    pd.DataFrame(rows_out).to_csv(R / f"omega_metrics_{k}.csv", index=False)
    pd.DataFrame(ints).to_csv(R / f"omega_intervals_{k}.csv", index=False)
    pd.DataFrame(table).to_csv(R / f"omega_interval_cells_{k}.csv", index=False)
    info = dict(site=k, hyper=hp, families=distilled.families, teacher=teacher.families, scale=distilled.scale,
                effective_n=d.rough[k] / distilled.scale, n_trees=distilled.n_iter,
                n_trees_teacher=teacher.n_iter, threshold_edge15=float(thr),
                features=distilled.cols, feature_seconds=feat_s, forest_seconds=rf_s,
                n=[len(r) for r in rows])
    (R / f"omega_params_{k}.json").write_text(json.dumps(info, indent=2, default=str))
    import pickle
    with open(R / f"omega_model_{k}.pkl", "wb") as fh:
        pickle.dump(dict(model=distilled, q_cells=table, threshold=thr, q_global=float(qg), rank_rule="kth"), fh)
    return info
