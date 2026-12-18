"""Figure of the commissioning replay: errors, area factor and interval coverage.

Usage (from the package root):
    python analysis/plot_adaptive.py
Reads results/adaptive/*.csv and writes results/adaptive/adaptive_replay.png.
"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "adaptive"
SHOW = ["Calibrated Manning", "Geometry only", "Selected motifs", "All motifs", "Refit geometry, guarded",
        "Refit motifs, guarded", "Random forest", "Gradient boosting", "Pooled weights", "Adaptive"]
LABEL = {"Refit geometry, guarded": "Refit geometry (guard)", "Refit motifs, guarded": "Refit motifs (guard)",
         "Adaptive": "Adaptive estimate"}
SITE = {"E": "Dübendorf", "G": "Graz"}
FOCAL, GREY, DARK = "#B5403A", "#8A8A8A", "#3A3A3A"


def draw():
    # house figure style: serif text, 5.7 in wide, 600 dpi, no top/right spines, frameless legends
    plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "Liberation Serif", "DejaVu Serif"],
                         "mathtext.fontset": "stix", "font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8,
                         "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 7,
                         "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False,
                         "axes.titlelocation": "left", "savefig.dpi": 600, "savefig.bbox": "standard"})
    met = pd.read_csv(OUT / "metrics.csv")
    met = met[met.scope == "all"].set_index(["site", "method"])
    ints = pd.read_csv(OUT / "intervals.csv")
    kap = pd.read_csv(OUT / "kappa.csv")
    fig, axes = plt.subplots(2, 2, figsize=(5.7, 5.6), gridspec_kw=dict(wspace=0.12, hspace=0.55))
    fig.subplots_adjust(left=0.235, right=0.95, top=0.95, bottom=0.09)
    # a, b: velocity and discharge error of selected methods, relative to geometry only
    for ax, (col, unit, title) in zip(axes[0], [("v_RMSE", "velocity", "(a) Velocity error"),
                                                 ("q_RMSE", "discharge", "(b) Discharge error")]):
        y = np.arange(len(SHOW))[::-1]
        for site, mk, off in (("E", "o", 0.16), ("G", "s", -0.16)):
            ratio = np.array([met.loc[(site, m), col] / met.loc[(site, "Geometry only"), col] for m in SHOW])
            for yy, rr, m in zip(y, ratio, SHOW):
                c = FOCAL if m == "Adaptive" else GREY
                ax.plot([1, min(rr, 2.6)], [yy + off] * 2, color=c, lw=0.8, zorder=1)
                ax.scatter(min(rr, 2.6), yy + off, marker=mk, s=26, color=c, zorder=2,
                           edgecolor=DARK, linewidth=0.5)
                if rr > 2.6:
                    ax.text(2.71, yy + off, f"{rr:.1f}", va="center", ha="left", fontsize=7, color="#6B6B6B")
        ax.axvline(1, color=DARK, lw=0.8)
        ax.set_yticks(y, [LABEL.get(m, m) for m in SHOW] if col == "v_RMSE" else [])
        ax.set_xlim(0.2, 3.0)
        ax.set_ylim(-0.6, len(SHOW) - 0.4)
        ax.set_xlabel(f"RMSE / RMSE of geometry only")
        ax.set_title(title)
    axes[0, 0].scatter([], [], marker="o", s=26, color=GREY, edgecolor=DARK, linewidth=0.5, label="Dübendorf")
    axes[0, 0].scatter([], [], marker="s", s=26, color=GREY, edgecolor=DARK, linewidth=0.5, label="Graz")
    axes[0, 0].legend(loc="upper right", handletextpad=0.2)
    # c: instrument-consistent area factor at Graz (second row gets its own horizontal spacing)
    for a_ in axes[1]:
        p_ = a_.get_position()
    p0, p1 = axes[1, 0].get_position(), axes[1, 1].get_position()
    axes[1, 0].set_position([0.10, p0.y0, 0.36, p0.height])
    axes[1, 1].set_position([0.61, p1.y0, 0.34, p1.height])
    ax = axes[1, 0]
    for (fold, g), ls, mk in zip(kap[kap.site == "G"].groupby("fold"), ("-", "--", ":"), ("o", "s", "^")):
        ax.plot(g.depth_m, g.kappa, ls=ls, marker=mk, ms=3.5, lw=1.1, color=DARK, label=f"block {fold}")
    ax.axhline(1, color=GREY, lw=0.8)
    ax.set_xlabel("Inlet depth (m)")
    ax.set_ylabel("Area factor κ(h)")
    ax.set_title("(c) Area factor at Graz")
    ax.legend(loc="lower right")
    ax.margins(0.06)
    # d: interval coverage
    ax = axes[1, 1]
    kinds = ["archived regime cells (selected motifs)", "state cells, commissioning scores",
             "block-wise, drift-tolerant", "adaptive batches, delayed reference"]
    short = ["Original\ncells", "State\ncells", "Block-\nwise", "Moni-\ntored"]
    groups = [("E", "v", "o", "none"), ("E", "q", "o", "full"), ("G", "v", "s", "none"), ("G", "q", "s", "full")]
    for j, (site, target, mk, fill) in enumerate(groups):
        cov = [100 * float(ints[(ints.site == site) & (ints.target == target) & (ints.interval == k)].coverage.iloc[0])
               for k in kinds]
        ax.plot(np.arange(len(kinds)) + (j - 1.5) * 0.14, cov, ls="none", marker=mk, ms=5.5, color=DARK,
                fillstyle=fill, markeredgewidth=0.9,
                label=f"{SITE[site]}, {'velocity' if target == 'v' else 'discharge'}")
    ax.axhline(90, color=FOCAL, lw=0.9)
    ax.text(1.01, 90, "target", transform=ax.get_yaxis_transform(), color=FOCAL, fontsize=7, ha="left", va="center")
    ax.set_xticks(range(len(kinds)), short)
    ax.set_xlim(-0.6, len(kinds) - 0.4)
    ax.set_ylabel("Coverage of 90% intervals (%)")
    ax.set_title("(d) Interval coverage")
    ax.set_ylim(70, 101)
    ax.legend(loc="lower right", fontsize=7, handletextpad=0.2, labelspacing=0.3)
    return fig


if __name__ == "__main__":
    f = draw()
    f.savefig(OUT / "adaptive_replay.png")
    plt.close(f)
