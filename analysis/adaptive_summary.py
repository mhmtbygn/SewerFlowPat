"""Tables and headline values of the commissioning replay, derived from results/adaptive/*.csv.

Usage (from the package root):
    python analysis/adaptive_summary.py
Writes table_methods.csv, table_intervals.csv, table_events.csv, table_blocks.csv and summary.json
to results/adaptive/.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "adaptive"
ORDER = ["Calibrated Manning", "Power-law rating", "Geometry only", "Selected motifs", "All motifs",
         "Refit geometry", "Refit motifs", "Refit geometry, guarded", "Refit motifs, guarded",
         "Random forest", "Gradient boosting", "Neural network",
         "Pooled weights", "State gate", "Adaptive"]
LABEL = {"Calibrated Manning": "Calibrated Manning (frozen)", "Power-law rating": "Power-law rating (local fit)",
         "Geometry only": "Ω geometry only (frozen)", "Selected motifs": "Ω selected motifs (frozen)",
         "All motifs": "Ω all motifs (frozen)", "Refit geometry": "Ω geometry, refitted (tuned)",
         "Refit motifs": "Ω all motifs, refitted (tuned)",
         "Refit geometry, guarded": "Ω geometry, refitted, range guard",
         "Refit motifs, guarded": "Ω all motifs, refitted, range guard", "Random forest": "Random forest (tuned)",
         "Gradient boosting": "Gradient boosting (tuned)", "Neural network": "Multilayer perceptron (tuned)",
         "Pooled weights": "Gate with pooled weights", "State gate": "State gate", "Adaptive": "Adaptive estimate"}


def main():
    met = pd.read_csv(OUT / "metrics.csv")
    allm = met[met.scope == "all"].set_index(["site", "method"])
    rows = []
    for m in ORDER:
        e, g = allm.loc[("E", m)], allm.loc[("G", m)]
        rows.append(dict(method=LABEL[m], D_v_RMSE=e.v_RMSE, D_Q_RMSE=e.q_RMSE, D_volume_pct=e.q_volume_pairs_pct,
                         G_v_RMSE=g.v_RMSE, G_Q_RMSE_mapped=g.q_mapped_RMSE, G_Q_RMSE=g.q_RMSE,
                         G_volume_pct=g.q_volume_pairs_pct, D_sum_pct=e.q_total_pct, G_sum_pct=g.q_total_pct))
    pd.DataFrame(rows).to_csv(OUT / "table_methods.csv", index=False)

    ints = pd.read_csv(OUT / "intervals.csv")
    ints.assign(coverage_pct=100 * ints.coverage, blocks_at_target_pct=100 * ints.blocks_at_or_above_target)[
        ["site", "target", "interval", "coverage_pct", "mean_width", "winkler", "blocks", "blocks_at_target_pct"]
    ].to_csv(OUT / "table_intervals.csv", index=False)

    ev = pd.read_csv(OUT / "graz_events.csv")
    ev["group"] = np.where(ev.kind == "high-variation window", "high-variation windows",
                           np.where(ev.eligible, "rain windows, adequately observed", "rain windows, lower support"))
    tab = ev.groupby(["group", "method", "area"]).agg(
        windows=("start", "size"), median_signed_volume_pct=("volume_error_pct", "median"),
        median_abs_volume_pct=("volume_error_pct", lambda s: s.abs().median()),
        median_abs_peak_pct=("peak_error_pct", lambda s: s.abs().median()),
        median_q_RMSE=("q_RMSE", "median"), median_v_RMSE=("v_RMSE", "median")).reset_index()
    tab.to_csv(OUT / "table_events.csv", index=False)

    blocks = met[(met.scope != "all") & met.method.isin(["Geometry only", "Selected motifs", "All motifs", "Adaptive"])]
    blocks[["site", "scope", "method", "n", "v_RMSE", "q_RMSE", "q_total_pct", "J"]].to_csv(
        OUT / "table_blocks.csv", index=False)

    dec = pd.read_csv(OUT / "decisions.csv")
    kap = pd.read_csv(OUT / "kappa.csv")
    pair = pd.read_csv(OUT / "paired_days.csv").set_index(["site", "target", "comparator"])
    gw = pd.read_csv(OUT / "gate_weights.csv")
    hpo = pd.read_csv(OUT / "hpo.csv")
    rows_n = pd.read_csv(OUT / "predictions.csv.gz", usecols=["site", "h", "q"])
    s = dict(rows_scored={k: int(v) for k, v in rows_n.groupby("site").size().items()},
             rows_scored_total=int(len(rows_n)),
             graz_rows_at_output_limit=int(((rows_n.site == "G") & (rows_n.q >= 2450)).sum()),
             deployed={f"{r.site}{r.fold}": r.deployed for r in dec.itertuples()},
             offsets={f"{r.site}{r.fold}": float(r.offset) for r in dec.itertuples()},
             kappa_range={k: [float(g.kappa.min()), float(g.kappa.max())] for k, g in kap.groupby("site")},
             kappa_depth_range_G=[float(kap[kap.site == "G"].depth_m.min()), float(kap[kap.site == "G"].depth_m.max())],
             tuning_trials=int(len(hpo)), tuning_seconds=float(hpo.seconds.sum()),
             scored_rows_outside_refit_depth={f"{r.site}{r.fold}": int(r.scored_rows_outside_refit_depth)
                                              for r in dec.itertuples()})
    for site in "EG":
        a, g = allm.loc[(site, "Adaptive")], allm.loc[(site, "Geometry only")]
        s[f"{site}_v_reduction_pct"] = float(100 * (1 - a.v_RMSE / g.v_RMSE))
        s[f"{site}_q_reduction_pct"] = float(100 * (1 - a.q_RMSE / g.q_RMSE))
        for target in "vq":
            r = pair.loc[(site, target, "Geometry only")]
            s[f"{site}_{target}_paired_vs_geometry"] = dict(days=int(r.days), mean=float(r.mean_daily_rmse_difference),
                                                            ci=[float(r.ci_low), float(r.ci_high)],
                                                            days_lower=int(r.days_adaptive_lower),
                                                            p_holm=float(r.p_holm))
    # discharge conversion ablation (mapped area, clipping only, area factor only, both)
    abl = []
    for site in "EG":
        for m in ORDER + ["Adaptive, four-stage"]:
            r = allm.loc[(site, m)]
            abl.append(dict(site=site, method=LABEL.get(m, m), mapped=r.q_mapped_RMSE, clip_only=r.q_clip_only_RMSE,
                            kappa_only=r.q_kappa_only_RMSE, kappa_and_clip=r.q_RMSE,
                            volume_mapped_pairs_pct=r.q_mapped_volume_pairs_pct, volume_pairs_pct=r.q_volume_pairs_pct))
    pd.DataFrame(abl).to_csv(OUT / "table_discharge_ablation.csv", index=False)
    # per-event results of the adequately observed rain windows
    ev[(ev.group == "rain windows, adequately observed")].to_csv(OUT / "table_events_individual.csv", index=False)
    # optimisation diagnostics of the pooled gate
    if (OUT / "optim.csv").exists():
        pd.read_csv(OUT / "optim.csv").to_csv(OUT / "table_optimisation.csv", index=False)
    pooled = gw[gw.cell == "pooled"].drop(columns=["cell", "n", "own"])
    pooled.to_csv(OUT / "table_pooled_weights.csv", index=False)
    (OUT / "summary.json").write_text(json.dumps(s, indent=1))
    print(json.dumps(s, indent=1))


if __name__ == "__main__":
    main()
