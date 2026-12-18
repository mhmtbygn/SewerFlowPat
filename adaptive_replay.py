"""Commissioning replay of the state-gated configuration on the scored field records.

For each site the scored records are ordered in time. The evaluation blocks are the last three
sixths of the series. Every quantity used in a block (tuned learners, gate weights, area factor,
acceptance decision and interval calibration) is estimated on records that precede the block.

Usage (from the package root):
    python adaptive_replay.py                 # full replay, writes results/adaptive/
    python adaptive_replay.py --dry-run       # the same procedure inside the first half only
"""
from __future__ import annotations

import argparse
import json
import os
import time
import warnings
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "2")

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler

from src import adaptive as ad

ROOT = Path(__file__).resolve().parent
R = ROOT / "results"
SEED = 2026
N_CONFIG = 20            # identical search budget for every tuned learner
Q_RANGE = {"E": None, "G": 2500.0}   # documented analogue output range at Graz, L/s
FROZEN = {"Geometry only": "v_OmegaGeometryOnly", "Selected motifs": "v_OmegaXAI",
          "All motifs": "v_OmegaTeacher"}
GEOMETRY = ["f_h_D", "f_R_D", "f_T_D"]

SPACE = {
    "hgb": dict(max_iter=[50, 100, 200, 400], learning_rate=[0.02, 0.05, 0.1],
                max_depth=[2, 3, 4, 6], min_samples_leaf=[50, 100, 200, 400],
                l2_regularization=[0.0, 1.0, 10.0]),
    "rf": dict(n_estimators=[50, 100, 150], max_depth=[6, 10, 14, None],
               min_samples_leaf=[10, 35, 100, 300], max_features=[0.33, 0.5, 1.0]),
    "mlp": dict(hidden_layer_sizes=[(32,), (64,), (32, 32), (64, 32)], alpha=[1e-5, 1e-4, 1e-3, 1e-2],
                learning_rate_init=[1e-3, 3e-3], batch_size=[256, 1024]),
}
LEARNERS = {  # name: (family, anchored, geometry inputs only)
    "Refit geometry": ("hgb", True, True),
    "Refit motifs": ("hgb", True, False),
    "Random forest": ("rf", False, False),
    "Gradient boosting": ("hgb", False, False),
    "Neural network": ("mlp", False, False),
}


STEP = {"E": "1min", "G": "3min"}   # native grid of the scored records


def load(site: str) -> pd.DataFrame:
    """Scored records of the frozen models.

    The discharge limits of the original regime-cell interval are those of the selected-motif model:
    its velocity limits multiplied by the mapped area. An earlier version took them by mistake from the
    archived predictions of an earlier model; both limits now come from one file.
    """
    d = pd.read_csv(R / f"omega_predictions_{site}.csv.gz", index_col=0, parse_dates=True).sort_index()
    assert d.index.is_unique
    d["q_lo_sel"], d["q_hi_sel"] = 1000.0 * d["A"] * d["v_lo"], 1000.0 * d["A"] * d["v_hi"]
    return d


def sample_configs(family: str, rng: np.random.Generator, n: int) -> list[dict]:
    keys = sorted(SPACE[family])
    seen, out = set(), []
    while len(out) < n:
        cfg = {k: SPACE[family][k][rng.integers(len(SPACE[family][k]))] for k in keys}
        sig = json.dumps(cfg, sort_keys=True, default=str)
        if sig not in seen:
            seen.add(sig)
            out.append(cfg)
    return out


class Learner:
    """One tuned comparator. Anchored learners return a bounded correction of the Manning anchor."""

    def __init__(self, family, anchored, cols, cfg, seed):
        self.family, self.anchored, self.cols, self.cfg, self.seed = family, anchored, cols, cfg, seed

    def fit(self, X: pd.DataFrame, v, anchor):
        Z = X[self.cols].to_numpy(float)
        self.med = np.nanmedian(Z, axis=0)
        y = np.log(v / anchor) if self.anchored else v
        w = (v / v.mean()) ** 2 if self.anchored else None
        if self.family == "hgb":
            self.m = HistGradientBoostingRegressor(early_stopping=False, random_state=self.seed,
                                                   **self.cfg).fit(Z, y, sample_weight=w)
        elif self.family == "rf":
            self.m = RandomForestRegressor(n_jobs=2, random_state=self.seed, **self.cfg).fit(
                np.where(np.isnan(Z), self.med, Z), y)
        else:
            Z = np.where(np.isnan(Z), self.med, Z)
            self.sc = StandardScaler().fit(Z)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                self.m = MLPRegressor(max_iter=60, early_stopping=True, n_iter_no_change=5,
                                      random_state=self.seed, **self.cfg).fit(self.sc.transform(Z), y)
        return self

    def predict(self, X: pd.DataFrame, anchor):
        Z = X[self.cols].to_numpy(float)
        if self.family != "hgb":
            Z = np.where(np.isnan(Z), self.med, Z)
        if self.family == "mlp":
            Z = self.sc.transform(Z)
        p = self.m.predict(Z)
        if self.anchored:
            return anchor * np.exp(np.clip(p, -ad.CLIP, ad.CLIP))
        return np.clip(p, 1e-3, None)


def tune(name, d, a, site, fold, log):
    """Equal-budget random search on the first commissioning stage [0, a)."""
    family, anchored, geom = LEARNERS[name]
    cols = GEOMETRY if geom else [c for c in d.columns if c.startswith("f_")]
    i1 = int(0.75 * a)
    v, q, A, anchor = (d[c].to_numpy(float) for c in ("v", "q", "A", "vM"))
    rng = np.random.default_rng([SEED, ord(site), fold, sum(map(ord, name))])
    best, arg = np.inf, None
    for j, cfg in enumerate(sample_configs(family, rng, N_CONFIG)):
        t0 = time.perf_counter()
        m = Learner(family, anchored, cols, cfg, SEED).fit(d.iloc[:i1], v[:i1], anchor[:i1])
        p = m.predict(d.iloc[i1:a], anchor[i1:a])
        loss = ad.joint_loss(v[i1:a], p, q[i1:a], 1000 * A[i1:a] * p)
        log.append(dict(site=site, fold=fold, learner=name, trial=j + 1, validation_loss=loss,
                        seconds=time.perf_counter() - t0, **{k: str(x) for k, x in cfg.items()}))
        if loss < best:
            best, arg = loss, cfg
    return Learner(family, anchored, cols, arg, SEED).fit(d.iloc[:a], v[:a], anchor[:a]), arg, best


def rating_fit(h, v):
    b, lna = np.polyfit(np.log(h), np.log(v), 1)
    return float(np.exp(lna)), float(b)


def replay_site(site: str, d: pd.DataFrame, out: dict, cache: Path | None = None):
    n = len(d)
    v, q, A, h, anchor = (d[c].to_numpy(float) for c in ("v", "q", "A", "h", "vM"))
    regime = d["cell"].to_numpy(int)
    y = np.log(v / anchor)
    ends = [n // 2, 2 * n // 3, 5 * n // 6, n]
    for fold, (end, stop) in enumerate(zip(ends[:-1], ends[1:]), 1):
        a, b = int(0.5 * end), int(0.75 * end)
        mid = (b + end) // 2
        assert 0 < a < b < mid < end < stop
        ev = slice(end, stop)
        # ---- stage 1: tuned learners on [0, a)
        V = {"Calibrated Manning": anchor.copy()}
        for nm, col in FROZEN.items():
            V[nm] = d[col].to_numpy(float)
        store = cache / f"stage1_{site}_{fold}.npz" if cache is not None else None
        if store is not None and store.exists():
            with np.load(store) as z:
                for nm in LEARNERS:
                    V[nm] = z[nm.replace(" ", "_")]
        else:
            for nm in LEARNERS:
                m, cfg, loss = tune(nm, d, a, site, fold, out["hpo"])
                V[nm] = m.predict(d, anchor)
                V[nm][:a] = np.nan        # fitted rows are never reused downstream
                out["chosen"].append(dict(site=site, fold=fold, learner=nm, validation_loss=loss,
                                          **{k: str(x) for k, x in cfg.items()}))
            if store is not None:
                np.savez_compressed(store, **{nm.replace(" ", "_"): V[nm] for nm in LEARNERS})
        ra, rb = rating_fit(h[:a], v[:a])
        V["Power-law rating"] = ra * h ** rb
        # ---- stage 2: area factor, local scale and gate weights on [a, b)
        s2 = slice(a, b)
        kap = ad.area_factor_fit(h[s2], q[s2], v[s2], A[s2])
        for hh, kk, nn in zip(kap["h"], kap["kappa"], kap["n"]):
            out["kappa"].append(dict(site=site, fold=fold, depth_m=hh, kappa=kk, n=nn))
        experts = list(FROZEN) + ["Refit geometry", "Refit motifs"]
        g_default = np.log(V["Geometry only"] / anchor)
        lo_h, hi_h = float(h[:a].min()), float(h[:a].max())
        cols = []
        for m in experts:
            g = np.log(V[m] / anchor)
            if m.startswith("Refit"):       # locally fitted corrections are used inside their depth range only
                g = ad.range_guard(g, g_default, h, lo_h, hi_h)
                V[m + ", guarded"] = anchor * np.exp(g)   # the same guard applied to the stand-alone refit
            cols.append(g)
        G = np.column_stack(cols)
        assert np.nanmax(np.abs(G[a:])) <= ad.CLIP + 1e-9
        w = ad.joint_weights(v[s2], q[s2])
        gate = ad.StateGate(experts).fit(G[s2], y[s2], w, regime[s2], h[s2])
        pooled = ad.StateGate(experts, min_cell=10 ** 9).fit(G[s2], y[s2], w, regime[s2], h[s2])
        out["optim"].append(dict(site=site, fold=fold, rows=b - a, **gate.diagnostics))
        V["State gate"] = np.full(n, np.nan)
        V["Pooled weights"] = np.full(n, np.nan)
        V["State gate"][a:] = anchor[a:] * np.exp(gate.log_correction(G[a:], regime[a:], h[a:]))
        V["Pooled weights"][a:] = anchor[a:] * np.exp(pooled.log_correction(G[a:], regime[a:], h[a:]))
        out["weights"].append(gate.frame().assign(site=site, fold=fold, h_split=gate.h_split,
                                                  refit_depth_low=lo_h, refit_depth_high=hi_h))
        Qc = {m: ad.discharge(p, h, A, kap, Q_RANGE[site]) for m, p in V.items()}   # instrument-consistent
        Qm = {m: ad.discharge(p, h, A) for m, p in V.items()}                         # mapped area
        Qk = {m: ad.discharge(p, h, A, kap) for m, p in V.items()}                    # area factor, no clipping
        Qx = {m: ad.discharge(p, h, A, None, Q_RANGE[site]) for m, p in V.items()}    # mapped area, clipping
        # ---- stage 3: acceptance against the frozen geometry-only default in two windows of [b, end)
        wins = (slice(b, mid), slice(mid, end))
        s3 = slice(b, end)
        lg = [ad.joint_loss(v[x], V["State gate"][x], q[x], Qc["State gate"][x]) for x in wins]
        ld = [ad.joint_loss(v[x], V["Geometry only"][x], q[x], Qc["Geometry only"][x]) for x in wins]
        deployed = "State gate" if ad.accept(lg, ld) else "Geometry only"
        for D_ in (V, Qc, Qm, Qk, Qx):
            D_["Adaptive"] = D_[deployed]
        # ---- post hoc four-stage sensitivity: acceptance on the first two thirds of [b, end),
        #      interval calibration on the last third only (disjoint from the acceptance windows)
        c1, c2 = b + (end - b) // 3, b + 2 * (end - b) // 3
        wins4 = (slice(b, c1), slice(c1, c2))
        s4 = slice(c2, end)
        lg4 = [ad.joint_loss(v[x], V["State gate"][x], q[x], Qc["State gate"][x]) for x in wins4]
        ld4 = [ad.joint_loss(v[x], V["Geometry only"][x], q[x], Qc["Geometry only"][x]) for x in wins4]
        deployed4 = "State gate" if ad.accept(lg4, ld4) else "Geometry only"
        V["Adaptive, four-stage"], Qc["Adaptive, four-stage"] = V[deployed4], Qc[deployed4]
        Qm["Adaptive, four-stage"], Qk["Adaptive, four-stage"] = Qm[deployed4], Qk[deployed4]
        Qx["Adaptive, four-stage"] = Qx[deployed4]
        out["decisions"].append(dict(site=site, fold=fold, deployed=deployed, offset=gate.b,
                                     loss_gate_1=lg[0], loss_default_1=ld[0], loss_gate_2=lg[1], loss_default_2=ld[1],
                                     rows_stage1=a, rows_stage2=b - a, rows_stage3=end - b, rows_scored=stop - end,
                                     stage1_end=str(d.index[a - 1]), stage2_end=str(d.index[b - 1]),
                                     stage3_end=str(d.index[end - 1]), scored_start=str(d.index[end]),
                                     scored_end=str(d.index[stop - 1]),
                                     scored_rows_outside_refit_depth=int(((h[ev] < lo_h) | (h[ev] > hi_h)).sum()),
                                     deployed_four_stage=deployed4, loss_gate_4a=lg4[0], loss_default_4a=ld4[0],
                                     loss_gate_4b=lg4[1], loss_default_4b=ld4[1], rows_stage4=end - c2))
        # ---- intervals for the deployed estimate, calibrated on [b, end)
        t = d.index
        res = pd.DataFrame(index=t[ev])
        for target, obs, est in (("v", v, V["Adaptive"]), ("q", q, Qc["Adaptive"])):
            sc = np.abs(np.log(obs / est))
            mw = ad.mondrian(sc[s3], regime[s3], regime[ev])
            bw = ad.block_width(sc[s3], t[s3])
            aw = ad.adaptive_batches(sc[s3], t[s3], sc[ev], t[ev])
            res[f"{target}_w_state"], res[f"{target}_w_block"] = mw, bw["width"]
            res[f"{target}_w_monitored"] = aw["width"].values
            out["blocks"].append(dict(site=site, fold=fold, target=target, calibration="three-stage", **bw))
        for target, obs, est in (("v", v, V["Adaptive, four-stage"]), ("q", q, Qc["Adaptive, four-stage"])):
            sc = np.abs(np.log(obs / est))
            res[f"{target}_w4_state"] = ad.mondrian(sc[s4], regime[s4], regime[ev])
            bw4 = ad.block_width(sc[s4], t[s4])
            res[f"{target}_w4_block"] = bw4["width"]
            out["blocks"].append(dict(site=site, fold=fold, target=target, calibration="four-stage", **bw4))
            res[f"{target}_w4_monitored"] = ad.adaptive_batches(sc[s4], t[s4], sc[ev], t[ev])["width"].values
        # ---- per-row output of the scored block
        res = res.assign(site=site, fold=fold, h=h[ev], v=v[ev], q=q[ev], A=A[ev], regime=regime[ev],
                         kappa=ad.area_factor(h[ev], kap),
                         v_lo_sel=d["v_lo"].values[ev], v_hi_sel=d["v_hi"].values[ev],
                         q_lo_sel=d["q_lo_sel"].values[ev], q_hi_sel=d["q_hi_sel"].values[ev],
                         gate_offset=gate.b, gate_cell=gate.cells(regime[ev], h[ev]),
                         deployed=deployed, refit_inside=((h[ev] >= lo_h) & (h[ev] <= hi_h)))
        Wev = gate.weights(regime[ev], h[ev])
        for j, m in enumerate(experts):   # expert corrections and weights behind every gated estimate
            res["g_" + m] = G[ev, j]
            res["w_" + m] = Wev[:, j]
        for m in V:
            res["v_" + m] = V[m][ev]
            res["qc_" + m] = Qc[m][ev]
            res["qm_" + m] = Qm[m][ev]
            res["qk_" + m] = Qk[m][ev]
            res["qx_" + m] = Qx[m][ev]
        out["rows"].append(res.copy())
        print(site, fold, "deployed:", deployed, "J gate", np.round(lg, 4), "J default", np.round(ld, 4), flush=True)


METHODS = ["Calibrated Manning", "Power-law rating", "Geometry only", "Selected motifs", "All motifs",
           "Refit geometry", "Refit motifs", "Refit geometry, guarded", "Refit motifs, guarded",
           "Random forest", "Gradient boosting", "Neural network",
           "Pooled weights", "State gate", "Adaptive"]
EXTRA = ["Adaptive, four-stage"]   # post hoc sensitivity, kept out of the paired tests


def summarise(rows: pd.DataFrame, outdir: Path):
    met, ints, tests, daily_rows = [], [], [], []
    for site, x in rows.groupby("site"):
        for scope, g in [("all", x)] + [(f"block {f}", gg) for f, gg in x.groupby("fold")]:
            for m in METHODS + EXTRA:
                sv = ad.point_scores(g.v, g["v_" + m])
                sm = ad.point_scores(g.q, g["qm_" + m])
                sc = ad.point_scores(g.q, g["qc_" + m])
                sk = ad.point_scores(g.q, g["qk_" + m])
                sx = ad.point_scores(g.q, g["qx_" + m])
                step = STEP[site]
                met.append(dict(site=site, scope=scope, method=m, n=len(g),
                                v_RMSE=sv["RMSE"], v_MAE=sv["MAE"], v_bias=sv["bias"], v_NSE=sv["NSE"],
                                q_mapped_RMSE=sm["RMSE"], q_mapped_MAE=sm["MAE"], q_mapped_total_pct=sm["total_pct"],
                                q_RMSE=sc["RMSE"], q_MAE=sc["MAE"], q_NSE=sc["NSE"], q_total_pct=sc["total_pct"],
                                q_kappa_only_RMSE=sk["RMSE"], q_clip_only_RMSE=sx["RMSE"],
                                q_volume_pairs_pct=ad.volume_pairs_pct(g.q, g["qc_" + m], g.index, step),
                                q_mapped_volume_pairs_pct=ad.volume_pairs_pct(g.q, g["qm_" + m], g.index, step),
                                J=ad.joint_loss(g.v, g["v_" + m], g.q, g["qc_" + m])))
        # intervals
        va, qa = x["v_Adaptive"], x["qc_Adaptive"]
        ints.append(dict(site=site, target="v", interval="archived regime cells (selected motifs)",
                         **ad.interval_scores(x.v, x.v_lo_sel, x.v_hi_sel)))
        ints.append(dict(site=site, target="q", interval="archived regime cells (selected motifs)",
                         **ad.interval_scores(x.q, x.q_lo_sel, x.q_hi_sel)))
        for target, obs, est, sfx, tag in (("v", x.v, va, "w", ""), ("q", x.q, qa, "w", ""),
                                            ("v", x.v, x["v_Adaptive, four-stage"], "w4", "four-stage, "),
                                            ("q", x.q, x["qc_Adaptive, four-stage"], "w4", "four-stage, ")):
            for key, label in (("state", "state cells, commissioning scores"),
                               ("block", "block-wise, drift-tolerant"),
                               ("monitored", "adaptive batches, delayed reference")):
                wdt = x[f"{target}_{sfx}_{key}"]
                ints.append(dict(site=site, target=target, interval=tag + label,
                                 **ad.interval_scores(obs, est * np.exp(-wdt), est * np.exp(wdt))))
                if key == "block":
                    cov = ((obs >= est * np.exp(-wdt)) & (obs <= est * np.exp(wdt)))
                    blk = cov.groupby(cov.index.floor("3h")).agg(["mean", "size"])
                    blk = blk[blk["size"] >= 20]
                    ints[-1].update(blocks=len(blk), blocks_at_or_above_target=float((blk["mean"] >= 0.9).mean()))
        # day-level paired comparisons of the adaptive estimate
        day = x.index.floor("D")
        keep = x.groupby(day).size() >= 30
        for target, obs, pref in (("v", "v", "v_"), ("q", "q", "qc_")):
            e = {m: ((x[pref + m] - x[obs]) ** 2).groupby(day).mean().pow(0.5)[keep] for m in METHODS}
            for m in METHODS:
                daily_rows.append(pd.DataFrame(dict(site=site, target=target, method=m, day=e[m].index, rmse=e[m].values)))
                if m == "Adaptive":
                    continue
                dff = (e["Adaptive"] - e[m]).to_numpy()
                rng = np.random.default_rng([SEED, ord(site), ord(target), sum(map(ord, m))])
                boot = dff[rng.integers(0, len(dff), size=(5000, len(dff)))].mean(1)
                try:
                    p = float(stats.wilcoxon(dff).pvalue) if np.any(dff != 0) else 1.0
                except ValueError:
                    p = 1.0
                tests.append(dict(site=site, target=target, comparator=m, days=len(dff),
                                  mean_daily_rmse_difference=float(dff.mean()),
                                  ci_low=float(np.percentile(boot, 2.5)), ci_high=float(np.percentile(boot, 97.5)),
                                  days_adaptive_lower=int((dff < 0).sum()), p_signed_rank=p))
    tests = pd.DataFrame(tests)
    p = tests.p_signed_rank.to_numpy()
    o = np.argsort(p, kind="stable")
    adj = np.maximum.accumulate(np.minimum(1, p[o] * (len(p) - np.arange(len(p)))))
    holm = np.empty(len(p))
    holm[o] = adj
    tests["p_holm"] = holm
    pd.DataFrame(met).to_csv(outdir / "metrics.csv", index=False)
    pd.DataFrame(ints).to_csv(outdir / "intervals.csv", index=False)
    tests.to_csv(outdir / "paired_days.csv", index=False)
    pd.concat(daily_rows).to_csv(outdir / "daily_rmse.csv", index=False)


def graz_events(rows: pd.DataFrame, outdir: Path):
    """Rain windows and high-variation windows that lie inside the scored Graz blocks."""
    x = rows[rows.site == "G"]
    if x.empty:
        return
    methods = ["Calibrated Manning", "Geometry only", "Selected motifs", "Adaptive"]
    out = []

    def score(s, kind, a, b, eligible):
        ii = np.diff(s.index.as_unit("s").asi8) == 180
        if ii.sum() < 2:
            return
        vol = lambda z: float(((z.to_numpy()[:-1] + z.to_numpy()[1:])[ii] * 0.09).sum())
        ref = vol(s.q)
        for m in methods:
            for area, pref in (("mapped", "qm_"), ("instrument-consistent", "qc_")):
                est = s[pref + m]
                out.append(dict(kind=kind, start=a, end=b, eligible=eligible, matched_intervals=int(ii.sum()),
                                method=m, area=area, recorded_volume_m3=ref, estimated_volume_m3=vol(est),
                                volume_error_pct=100 * (vol(est) / ref - 1), recorded_peak_Ls=float(s.q.max()),
                                peak_error_pct=100 * (float(est.max()) / float(s.q.max()) - 1),
                                v_RMSE=float(np.sqrt(np.mean((s["v_" + m] - s.v) ** 2))),
                                q_RMSE=float(np.sqrt(np.mean((est - s.q) ** 2)))))

    win = pd.read_csv(R / "graz_events/graz_rain_eligibility.csv", parse_dates=["start_fixed_CET", "end_fixed_CET"])
    for r in win[win.partition == "test"].itertuples():
        first, last = r.start_fixed_CET.ceil("3min"), r.end_fixed_CET.floor("3min")
        if first < x.index[0] or last > x.index[-1]:
            continue
        score(x.loc[first:last], "rain window", r.start_fixed_CET, r.end_fixed_CET, bool(r.eligible))
    st = pd.read_csv(R / "storms/storm_events_G.csv", parse_dates=["peak"])
    for pk in st.peak:
        a, b = pk - pd.Timedelta("6h"), pk + pd.Timedelta("8h")
        if a < x.index[0] or b > x.index[-1]:
            continue
        score(x.loc[a:b], "high-variation window", a, b, True)
    pd.DataFrame(out).to_csv(outdir / "graz_events.csv", index=False)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true", help="apply the procedure inside the first half only")
    ap.add_argument("--sites", default="EG")
    ap.add_argument("--reuse-stage1", action="store_true",
                    help="store the tuned stage-1 predictions and reuse them when present")
    args = ap.parse_args()
    outdir = R / ("adaptive_dry_run" if args.dry_run else "adaptive")
    outdir.mkdir(parents=True, exist_ok=True)
    cache = None
    if args.reuse_stage1:
        cache = outdir / "stage1"
        cache.mkdir(exist_ok=True)
    out = dict(hpo=[], chosen=[], kappa=[], weights=[], decisions=[], blocks=[], rows=[], optim=[])
    t0 = time.perf_counter()
    for site in args.sites:
        d = load(site)
        if args.dry_run:
            d = d.iloc[: len(d) // 2]
        replay_site(site, d, out, cache)
    rows = pd.concat(out["rows"])
    rows.index.name = "time"
    rows.to_csv(outdir / "predictions.csv.gz", float_format="%.9g")
    for k in ("hpo", "chosen", "kappa", "decisions", "blocks", "optim"):
        if out[k] or not (outdir / f"{k}.csv").exists():
            pd.DataFrame(out[k]).to_csv(outdir / f"{k}.csv", index=False)
    pd.concat(out["weights"]).to_csv(outdir / "gate_weights.csv", index=False)
    summarise(rows, outdir)
    if not args.dry_run:
        graz_events(rows, outdir)
    (outdir / "runtime.json").write_text(json.dumps(dict(seconds=time.perf_counter() - t0, seed=SEED,
                                                         configurations_per_learner=N_CONFIG), indent=1))


if __name__ == "__main__":
    main()
