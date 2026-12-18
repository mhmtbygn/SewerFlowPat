"""Direct day-level comparison of state-dependent weights (state gate) with pooled weights.

Both combinations are defined on every scored record of the commissioning replay, whatever the
acceptance decision. For each site and target the daily RMSE difference (state gate minus pooled
weights) is summarized by its mean, a 5,000-draw day bootstrap interval and a Wilcoxon signed-rank
test. Holm adjustment covers these four tests only. Writes results/analysis/gate_vs_pooled.csv.
"""
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
SEED = 2026


def main():
    d = pd.read_csv(ROOT / "results" / "adaptive" / "daily_rmse.csv")
    rows = []
    for (site, target), g in d.groupby(["site", "target"]):
        w = g.pivot(index="day", columns="method", values="rmse")
        dff = (w["State gate"] - w["Pooled weights"]).to_numpy()
        rng = np.random.default_rng([SEED, ord(site), ord(target), 7])
        boot = dff[rng.integers(0, len(dff), size=(5000, len(dff)))].mean(1)
        p = float(stats.wilcoxon(dff).pvalue) if np.any(dff != 0) else 1.0
        rows.append(dict(site=site, target=target, days=len(dff), mean_daily_rmse_difference=float(dff.mean()),
                         ci_low=float(np.percentile(boot, 2.5)), ci_high=float(np.percentile(boot, 97.5)),
                         days_gate_lower=int((dff < 0).sum()), p_signed_rank=p))
    t = pd.DataFrame(rows)
    p = t.p_signed_rank.to_numpy()
    o = np.argsort(p, kind="stable")
    adj = np.maximum.accumulate(np.minimum(1, p[o] * (len(p) - np.arange(len(p)))))
    t.loc[t.index[o], "p_holm"] = adj
    out = ROOT / "results" / "analysis"
    out.mkdir(parents=True, exist_ok=True)
    t.to_csv(out / "gate_vs_pooled.csv", index=False)
    print(t.to_string(index=False))


if __name__ == "__main__":
    main()
