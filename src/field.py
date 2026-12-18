"""Calibration, compression, test and robustness analysis."""

from . import data as d
from .models import features, calibrate, omega, simple, learned
from .analysis import metrics, compare, interval
from time import perf_counter
import numpy as np, pandas as pd, json
from sklearn.ensemble import HistGradientBoostingRegressor

R = d.R


def windows(x: pd.DataFrame) -> tuple:
    """Start each partition afresh. Missing lag values revert to the current observation."""
    H = np.lib.stride_tricks.sliding_window_view(x.h.values, 17)[:, ::-1]
    x = x.iloc[16:]
    m = x[["v", "q", "h"]].notna().all(axis=1).values
    H = H[m]
    return x[m], np.where(np.isnan(H), H[:, :1], H)


def run(k: str, cfg: dict) -> dict:
    """The selection code only receives development labels."""
    rng = np.random.default_rng(cfg["seed"])
    x = d.series(k)
    ids = np.searchsorted(pd.to_datetime(cfg["cuts"][k]), x.index, side="right")
    sets = [windows(x[ids == j]) for j in range(4)]
    pd.DataFrame(
        [
            [
                j,
                len(x[ids == j]),
                len(s),
                s.index.min(),
                s.index.max(),
                s.h.min(),
                s.h.max(),
                s.v.mean(),
                s.q.mean(),
            ]
            for j, (s, H) in enumerate(sets)
        ],
        columns="partition grid n first last min_h max_h mean_v mean_q".split(),
    ).to_csv(R / f"split_{k}.csv", index=False)
    (train, H), (val, L), (cal, C), (test, P) = sets
    f = features(H, k)
    g = features(L, k)
    betas = {}
    rows = []
    v = train.v.values
    for j in range(16):
        tic = perf_counter()
        b = calibrate(f, v, j)
        fit = perf_counter() - tic
        betas[j] = b
        start = perf_counter()
        p = omega(g, j, b)
        cost = perf_counter() - start
        ev = metrics(val.v.values, p)["NRMSE"]
        eq = metrics(val.q.values, p * g["A"] * 1000)["NRMSE"]
        _, _, iv = interval(v, omega(f, j, b), val.v.values, p)
        rows.append(
            [
                j,
                len(b),
                fit,
                cost,
                ev,
                eq,
                iv["error"],
                (ev + eq) / 2 + 0.05 * iv["error"],
            ]
        )
    rank = pd.DataFrame(rows, columns="mask size fit_s pred_s v q miscal loss".split())
    best = rank.loc[rank.loss.idxmin()]
    mask = int(
        rank[
            (rank.loss <= best.loss * 1.02)
            & (rank.v <= best.v * 1.05)
            & (rank.q <= best.q * 1.05)
        ]
        .sort_values(["size", "loss"])
        .iloc[0]["mask"]
    )
    rank["selected"] = rank["mask"] == mask
    rank.to_csv(R / f"selection_{k}.csv", index=False)
    print("Frozen", k, mask, flush=True)
    # chronological internal folds within training, no overlap
    cv = []
    for j in range(1, 4):
        a, b = windows(x[ids == 0].iloc[: len(x[ids == 0]) * j // 4])
        u, w = windows(
            x[ids == 0].iloc[
                len(x[ids == 0]) * j // 4 : len(x[ids == 0]) * (j + 1) // 4
            ]
        )
        ff = features(b, k)
        gg = features(w, k)
        for m in range(16):
            p = omega(gg, m, calibrate(ff, a.v.values, m))
            cv.append(
                [
                    j,
                    m,
                    len(u),
                    metrics(u.v.values, p)["RMSE"],
                    metrics(u.q.values, p * gg["A"] * 1000)["RMSE"],
                ]
            )
    pd.DataFrame(cv, columns="fold mask n v q".split()).to_csv(
        R / f"blocked_{k}.csv", index=False
    )
    tic = perf_counter()
    g = features(P, k)
    base = perf_counter() - tic
    gc = features(C, k)
    preds, params, cost = simple(f, v, g, H, P, k)
    params.update(
        mask=mask,
        beta={str(j): b.tolist() for j, b in betas.items()},
        effective_n=d.rough[k] / params["CalM"],
    )
    (R / f"params_{k}.json").write_text(json.dumps(params, indent=2))
    for name, m in [
        ("Full", 15),
        ("Omega", mask),
        ("Shape", 1),
        ("NoShape", 14),
        ("NoTrend", 13),
        ("NoEvent", 11),
        ("NoRoute", 7),
    ]:
        start = perf_counter()
        preds[name] = omega(g, m, betas[m])
        cost[name] = (rank.fit_s[m], perf_counter() - start)
    deep, times = learned(H, v, P, k, cfg["seed"])
    preds.update(deep)
    cost.update(times)
    qpred = {nm: p * g["A"] * 1000 for nm, p in preds.items()}
    y = test.v.values
    z = test.q.values
    t = test.index
    score = []
    unc = []
    a = test.copy()
    a["A"] = g["A"]
    a["fr_reference"] = g["fr"]
    a["closure"] = z - y * g["A"] * 1000
    for key in ["br", "ret", "wave", "pulse"]:
        a[key] = g[key]
    for nm in ["NoShape", "NoTrend", "NoEvent", "NoRoute"]:
        a["effect_" + nm] = preds["Full"] - preds[nm]
    for target, obs, pp in [("v", y, preds), ("q", z, qpred)]:
        for nm, p in pp.items():
            score.append(
                dict(
                    site=k,
                    target=target,
                    method=nm,
                    **metrics(obs, p),
                    fit_s=cost[nm][0],
                    pred_s=cost[nm][1],
                    feature_s=base,
                )
            )
            a[target + "_" + nm] = p
        for nm, m in [("Full", 15), ("Omega", mask), ("Shape", 1), ("CalM", None)]:
            pcal = gc["m"] * params["CalM"] if m is None else omega(gc, m, betas[m])
            if target == "q":
                pcal *= 1000 * gc["A"]
            lo, hi, iv = interval(cal[target].values, pcal, obs, pp[nm])
            unc.append(dict(site=k, target=target, method=nm, **iv))
            if nm == "Omega":
                a[target + "_lo"] = lo
                a[target + "_hi"] = hi
    compare(k, t, [y, z], [preds, qpred], cfg["seed"])
    groups = {
        "low": a.h / d.D[k] < 0.2,
        "mid": a.h.between(0.2 * d.D[k], 0.5 * d.D[k], inclusive="left"),
        "high": a.h / d.D[k] >= 0.5,
        "beyond_train": (a.h > train.h.max()) | (a.h < train.h.min()),
    }
    if k == "G":
        wet = np.zeros(len(a), bool)
        for file in (d.raw / "g/precipitation data").glob("*.csv"):
            rain = pd.read_csv(file, index_col=0, parse_dates=True).index.tz_localize(
                None
            )
            idx = rain.searchsorted(t, side="right") - 1
            wet |= (idx >= 0) & ((t - rain[idx]) <= pd.Timedelta("60min"))
        a["wet"] = wet
        groups.update(wet=wet, no_tip=~wet)
        # nested simultaneous levels on identical rows, fixing model capacity
        for extra in [[], ["c"], ["c", "o"]]:
            m = train[["c", "o"]].notna().all(axis=1).values
            mm = a[["c", "o"]].notna().all(axis=1).values
            X = np.column_stack([H, train[extra].values])[m]
            Y = np.column_stack([P, a[extra].values])[mm]
            model = HistGradientBoostingRegressor(
                max_iter=100,
                max_leaf_nodes=15,
                min_samples_leaf=50,
                early_stopping=False,
                random_state=cfg["seed"],
            ).fit(X, v[m])
            pred = model.predict(Y).clip(0)
            for target, obs, p in [
                ("v", y[mm], pred),
                ("q", z[mm], pred * g["A"][mm] * 1000),
            ]:
                score.append(
                    dict(
                        site=k,
                        target=target,
                        method="Levels" + str(1 + len(extra)),
                        **metrics(obs, p),
                    )
                )
        sw = pd.read_csv(R / "swmm.csv", index_col=0, parse_dates=True).iloc[72:]
        ss, hh = windows(sw)
        gg = features(hh, k)
        ss = ss.copy()
        for nm, p in [
            ("Omega", omega(gg, mask, betas[mask])),
            ("CalM", gg["m"] * params["CalM"]),
            ("Manning", gg["m"]),
        ]:
            ss[nm] = p
            for target, obs, p0 in [
                ("v", ss.v.values, p),
                ("q", ss.q.values, p * gg["A"] * 1000),
            ]:
                score.append(
                    dict(site="SWMM", target=target, method=nm, **metrics(obs, p0))
                )
        ss.to_csv(R / "replay_comparison.csv")
    else:
        # stress on all raw velocities, even zero. No use in calibration.
        raw = x[ids == 3].copy()
        raw[["v", "q"]] = raw[["vr", "qr"]]
        rr, hh = windows(raw)
        gg = features(hh, k)
        for nm, p in [
            ("Omega", omega(gg, mask, betas[mask])),
            ("CalM", gg["m"] * params["CalM"]),
        ]:
            for target, obs, p0 in [
                ("v", rr.v.values, p),
                ("q", rr.q.values, p * gg["A"] * 1000),
            ]:
                score.append(
                    dict(site="E_raw", target=target, method=nm, **metrics(obs, p0))
                )
        dk = pd.read_csv(
            next((d.raw / "e/data").glob("000D*")),
            index_col="Timestamp",
            parse_dates=True,
        )
        pairs = pd.merge_asof(
            dk,
            x[["q"]].dropna(),
            left_index=True,
            right_index=True,
            tolerance=pd.Timedelta("60s"),
            direction="nearest",
        ).dropna()
        pairs.to_csv(R / "optical_pairs.csv")
    subgroup = []
    for label, m in groups.items():
        if sum(m) < 2:
            continue
        for nm in ["Omega", "CalM", "Full", "Boost"]:
            for target, obs, p in [("v", y, preds[nm]), ("q", z, qpred[nm])]:
                subgroup.append(
                    dict(
                        site=k,
                        group=label,
                        target=target,
                        method=nm,
                        **metrics(obs[m], p[m]),
                        coverage=np.mean(
                            (obs[m] >= a[target + "_lo"][m])
                            & (obs[m] <= a[target + "_hi"][m])
                        )
                        if nm == "Omega"
                        else np.nan,
                    )
                )
    # perturb unique timestamps before constructing windows
    robustness = []
    for sig, drop in [(0, 0), (0.001, 0), (0.005, 0), (0.01, 0), (0, 0.1), (0, 0.3)]:
        u = x[ids == 3].copy()
        h = u.h.copy()
        h += rng.normal(0, sig, len(h))
        h[rng.random(len(h)) < drop] = np.nan
        u["h"] = h.ffill(limit=3).clip(0.001, d.D[k] - 0.001)
        u.loc[~u.index.isin(t), "v"] = np.nan
        r, hh = windows(u)
        gg = features(hh, k)
        for nm, p in [
            ("Omega", omega(gg, mask, betas[mask])),
            ("CalM", gg["m"] * params["CalM"]),
        ]:
            robustness.append(
                [
                    k,
                    nm,
                    sig,
                    drop,
                    len(r),
                    len(r) / len(t),
                    metrics(r.v.values, p)["RMSE"],
                    metrics(r.q.values, p * gg["A"] * 1000)["RMSE"],
                ]
            )
    pd.DataFrame(
        robustness, columns="site method sigma drop n availability v q".split()
    ).to_csv(R / f"robust_{k}.csv", index=False)
    pd.DataFrame(subgroup).to_csv(R / f"groups_{k}.csv", index=False)
    pd.DataFrame(unc).to_csv(R / f"intervals_{k}.csv", index=False)
    pd.DataFrame(score).to_csv(R / f"metrics_{k}.csv", index=False)
    a.to_csv(R / f"predictions_{k}.csv.gz", float_format="%.9g")
    print(k, len(a), np.median(abs(a.closure)), flush=True)
    return dict(mask=mask, beta=betas[mask], coef=params["CalM"], g=g, y=y, z=z)


def both(cfg: dict) -> None:
    """Transfer only relative corrections over a new site-specific reference."""
    r = {k: run(k, cfg) for k in "EG"}
    out = []
    for i, k in [("E", "G"), ("G", "E")]:
        s = r[i]
        b = r[k]
        g = b["g"]
        for name, p in [
            ("Omega", omega(g, s["mask"], s["beta"])),
            ("CalM", g["m"] * s["coef"]),
        ]:
            for tar, y, yp in [("v", b["y"], p), ("q", b["z"], p * g["A"] * 1000)]:
                out.append(
                    dict(
                        source=i, target=k, method=name, quantity=tar, **metrics(y, yp)
                    )
                )
    pd.DataFrame(out).to_csv(R / "transfer.csv", index=False)
