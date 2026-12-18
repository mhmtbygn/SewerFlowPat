"""Storm-event and discharge-ceiling analysis of the frozen Graz test predictions.

Storm-row summaries, the storm and ceiling analysis and its figure.
No model is refitted; only the frozen prediction files of the package are read.

Usage (from the package root):
    python analysis/storm_and_ceiling_analysis.py
Outputs are written to results/storms/.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "storms"
OUT.mkdir(parents=True, exist_ok=True)
rng = np.random.default_rng(2026)

om = pd.read_csv(ROOT / "results" / "omega_predictions_G.csv.gz", index_col=0, parse_dates=True)
old = pd.read_csv(ROOT / "results" / "predictions_G.csv.gz", index_col=0, parse_dates=True)
arc = pd.read_csv(ROOT / "archived" / "results" / "predictions_G.csv.gz", index_col=0, parse_dates=True)
a = om[["h", "v", "q", "A", "v_OmegaXAI", "v_lo", "v_hi", "v_OmegaGeometryOnly"]].join(
    old[["v_Forest", "v_Boost", "v_CalM", "q_Forest", "q_Boost", "q_CalM", "q_Rating", "q_RegNLS"]], how="inner")
for c in ["v_FrictionNN", "v_GRU", "q_FrictionNN", "q_GRU"]:
    if c in arc.columns:
        a = a.join(arc[[c]], how="left")
a["q_OmegaXAI"] = a.A * a.v_OmegaXAI * 1000


def rmse(x, y):
    return float(np.sqrt(np.nanmean((x - y) ** 2)))


def block_boot_diff(e1, e2, block=10, nrep=5000):
    """Moving-block bootstrap 95% interval of RMSE(e1) - RMSE(e2)."""
    n = len(e1); nb = int(np.ceil(n / block))
    starts = rng.integers(0, n - block + 1, size=(nrep, nb))
    idx = (starts[:, :, None] + np.arange(block)[None, None, :]).reshape(nrep, -1)[:, :n]
    d = np.sqrt((e1[idx] ** 2).mean(1)) - np.sqrt((e2[idx] ** 2).mean(1))
    return float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))


METHODS = ["v_OmegaXAI", "v_OmegaGeometryOnly", "v_Forest", "v_Boost", "v_FrictionNN", "v_CalM"]

# 1. ten test days with the largest depth range; window 6 h before to 8 h after the depth peak
drange = a.groupby(a.index.normalize()).h.agg(lambda s: s.max() - s.min()).sort_values(ascending=False)
events, used = [], []
for d0 in drange.index:
    if len(events) == 10:
        break
    b = a[(a.index >= d0 - pd.Timedelta("6h")) & (a.index < d0 + pd.Timedelta("30h"))]
    pk = b.h.idxmax()
    if any(abs((pk.floor("h") - u).total_seconds()) < 12 * 3600 for u in used):
        continue
    used.append(pk.floor("h"))
    w = a[(a.index >= pk - pd.Timedelta("6h")) & (a.index <= pk + pd.Timedelta("8h"))]
    row = dict(peak=str(pk), n=len(w), hmax=float(w.h.max()), vmax=float(w.v.max()))
    for m in METHODS:
        row[m] = rmse(w[m].values, w.v.values)
        row["bias_" + m] = float(np.nanmean(w[m] - w.v))
    row["diff_vs_Forest"] = row["v_OmegaXAI"] - row["v_Forest"]
    row["ci_lo"], row["ci_hi"] = block_boot_diff((w.v_OmegaXAI - w.v).values, (w.v_Forest - w.v).values)
    row["coverage"] = float(((w.v >= w.v_lo) & (w.v <= w.v_hi)).mean())
    events.append(row)
ev = pd.DataFrame(events)
ev.to_csv(OUT / "storm_events_G.csv", index=False)

# 2. discharge RMSE with records within 50 L/s of the 2,500 L/s technical ceiling excluded
cap = a.q >= 2450
qtab = {m: dict(all=rmse(a[m].values, a.q.values), excl=rmse(a[m][~cap].values, a.q[~cap].values))
        for m in ["q_OmegaXAI", "q_Forest", "q_Boost", "q_CalM", "q_Rating", "q_RegNLS", "q_FrictionNN", "q_GRU"] if m in a}
summary = dict(events_omega_better=int((ev.diff_vs_Forest < 0).sum()),
               events_ci_favour_omega=int((ev.ci_hi < 0).sum()),
               events_ci_favour_forest=int((ev.ci_lo > 0).sum()),
               n_near_ceiling=int(cap.sum()), q_max_recorded=float(a.q.max()), q_rmse=qtab)
json.dump(summary, open(OUT / "storm_and_ceiling_summary.json", "w"), indent=1)

# 3. Storm figure
ev = ev.assign(peak=pd.to_datetime(ev.peak)).sort_values("peak").reset_index(drop=True)
lab = [p.strftime("%d %b") for p in ev.peak]
y = np.arange(len(ev))[::-1]
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False})
fig, ax = plt.subplots(1, 2, figsize=(7.2, 3.6), gridspec_kw=dict(width_ratios=[1.35, 1]))
for k, c, mk, l in [("v_OmegaXAI", "#0072B2", "o", "SewerFlowPat-Ω XAI"), ("v_Forest", "#E69F00", "s", "Random forest, depth lags"),
                    ("v_OmegaGeometryOnly", "#009E73", "^", "Ω geometry only"), ("v_CalM", "#7F7F7F", "D", "Calibrated Manning")]:
    ax[0].scatter(ev[k], y, color=c, marker=mk, s=26, label=l, zorder=3)
d = ev.diff_vs_Forest.values
ax[1].errorbar(d, y, xerr=[d - ev.ci_lo.values, ev.ci_hi.values - d], fmt="o", color="#0072B2", capsize=2, ms=4)
ax[1].axvline(0, color="black", lw=0.8, ls="--")
ax[1].set_xticks([-0.10, -0.05, 0.0, 0.05])
ax[1].set_xlim(-.105,.055)
ax[0].set_xticks([.05,.15,.25,.35])
for i, (t, xl) in enumerate([("(a)", "Window velocity RMSE (m/s)"), ("(b)", "RMSE difference, Ω minus forest (m/s)")]):
    ax[i].set_yticks(y); ax[i].set_yticklabels(lab); ax[i].set_xlabel(xl)
    ax[i].grid(axis="x", color="#DDDDDD", lw=0.6); ax[i].set_title(t, loc="left", fontweight="bold")
fig.legend(*ax[0].get_legend_handles_labels(),frameon=False,fontsize=7.6,ncol=2,loc="lower center",bbox_to_anchor=(0.5,0.0))
fig.tight_layout(rect=(0.0,0.125,1,1)); fig.savefig(OUT / "FigS3_storms.png", dpi=600)
print(json.dumps({k: v for k, v in summary.items() if k != "q_rmse"}, indent=1))
print(ev[["peak", "n"] + METHODS + ["ci_lo", "ci_hi", "coverage"]].round(4).to_string())
