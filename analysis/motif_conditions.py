"""Where do the motif families help? Errors of the frozen corrections by hydraulic condition.

Usage (from the package root):
    python analysis/motif_conditions.py
Reads results/omega_predictions_{E,G}.csv.gz (chronological evaluation records) and writes
results/analysis/motif_conditions.csv. Conditions are defined from the level record only: the level
hydraulic regime (falling, steady, rising), rainfall in the preceding hour (Graz), a depth band
(terciles of the evaluation depth) and the upper 5% of absolute 15 min level change. Differences are
selected-motif (or all-motif) minus geometry-only RMSE, with 95% percentile intervals from 2,000
resamples of calendar days inside each condition. The analysis is post hoc and descriptive.
"""
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
R = ROOT / "results"
OUT = R / "analysis"
OUT.mkdir(exist_ok=True)
SEED = 2026
MODELS = {"geometry": "v_OmegaGeometryOnly", "selected": "v_OmegaXAI", "all": "v_OmegaTeacher"}


def rmse_by_day(err2, day):
    s = pd.DataFrame(dict(e=err2, d=day)).groupby("d")["e"].agg(["sum", "size"])
    return s["sum"].to_numpy(), s["size"].to_numpy()


def boot_diff(e_a, e_b, day, rng, n=2000):
    sa, na = rmse_by_day(e_a, day)
    sb, _ = rmse_by_day(e_b, day)
    k = len(na)
    idx = rng.integers(0, k, size=(n, k))
    ra = np.sqrt(sa[idx].sum(1) / na[idx].sum(1))
    rb = np.sqrt(sb[idx].sum(1) / na[idx].sum(1))
    d = ra - rb
    return float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5)), k


def main():
    rows = []
    for site in "EG":
        d = pd.read_csv(R / f"omega_predictions_{site}.csv.gz", index_col=0, parse_dates=True).sort_index()
        day = d.index.floor("D")
        regime = d["cell"].to_numpy() % 3
        rain = d["cell"].to_numpy() >= 3
        terc = np.quantile(d.h, [1 / 3, 2 / 3])
        band = np.digitize(d.h, terc)
        dh = d["f_edge_15"].abs().to_numpy()
        fast = dh >= np.nanquantile(dh, 0.95)
        cond = {"all records": np.ones(len(d), bool),
                "falling level": regime == 0, "steady level": regime == 1, "rising level": regime == 2,
                "lower depth tercile": band == 0, "middle depth tercile": band == 1, "upper depth tercile": band == 2,
                "fastest 5% of 15 min level change": fast}
        if site == "G":
            cond["rain in preceding hour"] = rain
            cond["no rain in preceding hour"] = ~rain
            cond["rising level with rain"] = (regime == 2) & rain
        rng = np.random.default_rng([SEED, ord(site)])
        for name, m in cond.items():
            x = d[m]
            dd = day[m]
            e = {k: ((x[c] - x.v) ** 2).to_numpy() for k, c in MODELS.items()}
            eq = {k: ((1000 * x.A * x[c] - x.q) ** 2).to_numpy() for k, c in MODELS.items()}
            r = dict(site=site, condition=name, n=int(m.sum()), days=int(dd.nunique()))
            for k in MODELS:
                r[f"v_RMSE_{k}"] = float(np.sqrt(e[k].mean()))
                r[f"q_RMSE_{k}"] = float(np.sqrt(eq[k].mean()))
            for k in ("selected", "all"):
                lo, hi, _ = boot_diff(e[k], e["geometry"], dd, rng)
                r[f"v_diff_{k}"] = r[f"v_RMSE_{k}"] - r["v_RMSE_geometry"]
                r[f"v_diff_{k}_lo"], r[f"v_diff_{k}_hi"] = lo, hi
                r[f"v_change_{k}_pct"] = 100 * (r[f"v_RMSE_{k}"] / r["v_RMSE_geometry"] - 1)
            rows.append(r)
    out = pd.DataFrame(rows)
    out.to_csv(OUT / "motif_conditions.csv", index=False)
    pd.set_option("display.width", 250)
    print(out[["site", "condition", "n", "days", "v_RMSE_geometry", "v_RMSE_selected", "v_RMSE_all",
               "v_diff_selected_lo", "v_diff_selected_hi", "v_change_selected_pct", "v_change_all_pct"]].round(4).to_string())


if __name__ == "__main__":
    main()
