"""Sensitivity of the grouped Shapley attributions of the frozen selected-motif models to the reference.

Usage (from the package root):
    python analysis/shapley_reference.py
Reads the stored estimators (results/omega_model_{E,G}.pkl, files of this package) and the archived
inputs of the evaluation records. Four references are compared: the first valid input row (used in
the original analysis), the median input row, a dry-weather reference (median of steady-level records
without rainfall below the median depth) and the average over 25 representative rows (evaluation
depth quantiles 2%, 6%, ..., 98%), which gives the interventional attribution against that background.
Writes results/analysis/shapley_reference.csv (family-level summaries) and prints the agreement.
"""
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

from src import data as sd
from src.local_xai import explain
from src.omega_field import motif_table

ROOT = Path(__file__).resolve().parents[1]
R = ROOT / "results"
OUT = R / "analysis"
OUT.mkdir(exist_ok=True)


def families(site):
    with np.load(ROOT / "data_manifest/SHP_66.npz") as z:
        sd.profile = tuple(z[k] for k in ["z", "w", "a", "p"])
    probe = pd.DataFrame({"h": [.2, .2], "c": [.1, .1], "o": [0., 0.]},
                         index=pd.date_range("2020", periods=2, freq="1min" if site == "E" else "3min"))
    return motif_table(probe, site)[1]


def main():
    rows = []
    for site in "EG":
        a = pd.read_csv(R / f"omega_predictions_{site}.csv.gz", index_col=0, parse_dates=True).sort_index()
        model = pickle.load(open(R / f"omega_model_{site}.pkl", "rb"))["model"]
        F = a.filter(regex="^f_").rename(columns=lambda c: c[2:])
        fam = families(site)
        X = F[model.cols]
        dry = (a["cell"].to_numpy() % 3 == 1) & (a["cell"].to_numpy() < 3) & (a.h.to_numpy() <= np.median(a.h))
        order = np.argsort(a.h.to_numpy())
        reps = [order[int(p * (len(order) - 1))] for p in np.linspace(0.02, 0.98, 25)]
        refs = {"first valid row": [X.iloc[0]], "median row": [X.median()],
                "dry-weather median": [X[dry].median()], "25 representative rows": [X.iloc[i] for i in reps]}
        phis = {}
        for name, rr in refs.items():
            acc = None
            for ref in rr:
                p = explain(model, F, fam, ref)
                err = float(np.max(np.abs(p.base_log + p.filter(regex="^phi_").sum(axis=1) - p.log_correction)))
                assert err < 1e-9, err
                ph = p.filter(regex="^phi_")
                acc = ph if acc is None else acc + ph
            phis[name] = acc / len(rr)
        base = phis["first valid row"]
        fams = [c[4:] for c in base.columns]
        for name, ph in phis.items():
            imp = ph.abs().mean()
            r = dict(site=site, reference=name, families="+".join(fams))
            for f in fams:
                r[f"mean_abs_phi_{f}"] = float(imp["phi_" + f])
                r[f"r_vs_first_{f}"] = float(np.corrcoef(ph["phi_" + f], base["phi_" + f])[0, 1])
                r[f"sign_agreement_{f}"] = float(np.mean(np.sign(ph["phi_" + f]) == np.sign(base["phi_" + f])))
            rank_ref = base.abs().mean().rank().to_numpy()
            rank_new = imp.rank().to_numpy()
            r["spearman_family_rank"] = float(stats.spearmanr(rank_ref, rank_new).statistic) if len(fams) > 2 else float(
                1.0 if np.array_equal(rank_ref, rank_new) else -1.0)
            # record-level rank of the dominant family
            r["same_dominant_family_share"] = float(np.mean(ph.abs().to_numpy().argmax(1) == base.abs().to_numpy().argmax(1)))
            rows.append(r)
    out = pd.DataFrame(rows)
    out.to_csv(OUT / "shapley_reference.csv", index=False)
    pd.set_option("display.width", 250)
    print(out.round(4).T.to_string())


if __name__ == "__main__":
    main()
