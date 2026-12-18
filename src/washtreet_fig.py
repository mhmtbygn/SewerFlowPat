"""Figure of the blind WASHTREET laboratory test."""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

OUT = Path("results/washtreet")
COL = {"SewerFlowPat-Ω XAI": "#D55E00", "Calibrated Manning": "#0072B2", "Random forest, depth lags": "#009E73",
       "Power-law rating": "#7A4FA0", "Boosting, motif inputs, no anchor": "#999999", "Reference Manning": "#56B4E9"}


def make(fig_dir=Path("figures_omega")):
    p = pd.read_csv(OUT / "external_predictions.csv.gz")
    per = pd.read_csv(OUT / "external_per_test.csv")
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8, "axes.spines.top": False,
                         "axes.spines.right": False})
    fig = plt.figure(figsize=(7.2, 5.4))
    gs = fig.add_gridspec(2, 3, height_ratios=[1, 1.05], hspace=0.45, wspace=0.32)
    tests = sorted(p.test.unique())
    pick = ["ST02_30_D1_O", "ST26_80_D3_O", "ST22_80_D1_O"]
    for i, t in enumerate(pick):
        ax = fig.add_subplot(gs[0, i])
        g = p[p.test == t]
        base = g[g.method == "SewerFlowPat-Ω XAI"]
        ax.fill_between(base.t_s, base.lo, base.hi, color="#F6C8A8", lw=0, label="90 % interval")
        ax.plot(base.t_s, base.q, color="black", lw=1.0, label="Measured outlet")
        for m in ["Calibrated Manning", "Random forest, depth lags", "SewerFlowPat-Ω XAI"]:
            gm = g[g.method == m]
            ax.plot(gm.t_s, gm.q_hat, color=COL[m], lw=0.9, label=m)
        rain = t.split("_")[1]
        ax.set_title(f"{t[:4]}: {rain} mm/h" + (" (sensor fault)" if t.startswith("ST22") else ""), fontsize=8, loc="left")
        ax.set_xlabel("Time (s)")
        if i == 0:
            ax.set_ylabel("Discharge (L/s)")
        ax.text(-0.25 if i == 0 else -0.12, 1.08, "abc"[i], transform=ax.transAxes, fontweight="bold", fontsize=10)
    h, l = fig.axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=5, frameon=False, fontsize=7, bbox_to_anchor=(0.5, 1.0))
    ax = fig.add_subplot(gs[1, :])
    order = per.groupby("method").rmse.median().sort_values().index.tolist()
    for j, m in enumerate(order):
        y = per[per.method == m].rmse.values * 1000
        x = j + np.random.default_rng(j).uniform(-0.12, 0.12, len(y))
        ax.scatter(x, y, s=12, color=COL.get(m, "#555555"), alpha=0.8, zorder=3)
        tt = per[per.method == m].test.values
        k = int(np.flatnonzero(tt == "ST22_80_D1_O")[0]) if "ST22_80_D1_O" in tt else None
        if k is not None and j == 0:
            ax.annotate("ST22: pipe-5 sensor fault", (x[k], y[k]), xytext=(22, -22), textcoords="offset points",
                        fontsize=7, color="#555555", arrowprops=dict(arrowstyle="-", lw=0.6, color="#777777"))
        ax.plot([j - 0.25, j + 0.25], [np.median(y)] * 2, color="black", lw=1.6, zorder=4)
    ax.set_xticks(range(len(order)))
    ax.set_xticklabels([m.replace(", ", ",\n").replace("SewerFlowPat-Ω XAI", "SewerFlowPat-Ω\nXAI").replace("Calibrated Manning", "Calibrated\nManning").replace("Reference Manning", "Reference\nManning").replace("Power-law rating", "Power-law\nrating") for m in order], fontsize=7)
    ax.set_ylabel("Discharge RMSE per test (mL/s)")
    ax.set_title("Blind test on the 8 wash-off experiments: one point per experiment, bar = median", fontsize=8, loc="left")
    ax.text(-0.08, 1.06, "d", transform=ax.transAxes, fontweight="bold", fontsize=10)
    fig.savefig(fig_dir / "fig_washtreet.png", dpi=600, bbox_inches="tight")
    plt.close(fig)
