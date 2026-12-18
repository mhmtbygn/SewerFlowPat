"""Rebuild all figures from measured and numerical outputs."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.dates as md
from matplotlib.patches import FancyBboxPatch
from matplotlib.colors import LinearSegmentedColormap
import pandas as pd, numpy as np
from . import data as d

R = d.R
blue = "#17436b"
teal = "#008579"
red = "#cd532c"
ink = "#172b3d"
grey = "#718295"
cm = LinearSegmentedColormap.from_list(
    "a", ["#eff5fa", "#80cfc3", "#078e86", "#10385f"]
)
plt.rcParams.update(
    {
        "font.size": 8.5,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.edgecolor": grey,
        "axes.titleweight": "bold",
        "axes.titlelocation": "left",
        "axes.labelcolor": ink,
        "text.color": ink,
        "xtick.color": ink,
        "ytick.color": ink,
        "legend.frameon": False,
        "svg.fonttype": "none",
        "pdf.fonttype": 42,
        "lines.linewidth": 1.35,
    }
)


def save(i):
    f = plt.gcf()
    for ext in ["png", "pdf"]:
        f.savefig(
            f"figures/F{i:02}.{ext}",
            dpi=600 if ext == "png" else 160,
            bbox_inches="tight",
            pad_inches=0.08,
        )
    plt.close(f)


def pair(h=2.65):
    return plt.subplots(1, 2, figsize=(7.1, h), layout="constrained")


def make() -> None:
    sites = ["Dübendorf", "Graz"]
    a = [
        pd.read_csv(R / f"predictions_{k}.csv.gz", index_col=0, parse_dates=True)
        for k in "EG"
    ]
    z = np.load(R / "inverse.npz")
    m = np.load(R / "atlas.npz")
    p = np.load(R / "pipe.npz")
    f, ax = plt.subplots(figsize=(7.1, 2.35))
    ax.axis("off")
    ax.set_xlim(0, 3)
    ax.set_ylim(0, 2)
    for j, (color, txts) in enumerate(
        [
            (
                blue,
                [
                    ("Spatial depth field", "Offline • known geometry"),
                    ("Continuity constraint", "Q = q + F"),
                    ("Momentum fit", "Common mode + contrasts"),
                ],
            ),
            (
                teal,
                [
                    ("One local depth history", "Causal • site calibration"),
                    ("Candidate corrections", "16 subsets of four blocks"),
                    ("Selected estimator", "One resistance coefficient"),
                ],
            ),
        ]
    ):
        for i, (name, lab) in enumerate(txts):
            y = 1.53 - j
            ax.add_patch(
                FancyBboxPatch(
                    (i + 0.035, y - 0.34),
                    0.86,
                    0.67,
                    boxstyle="round,pad=.02,rounding_size=.04",
                    facecolor=color + "0e",
                    edgecolor=color,
                    lw=0.9,
                )
            )
            ax.text(
                i + 0.465,
                y + 0.09,
                name,
                ha="center",
                va="center",
                color=color,
                weight="bold",
                fontsize=8.3,
            )
            ax.text(i + 0.465, y - 0.11, lab, ha="center", va="center", fontsize=7.4)
            if i < 2:
                ax.annotate(
                    "",
                    (i + 1.03, y),
                    (i + 0.91, y),
                    arrowprops=dict(arrowstyle="->", color=color),
                )
    save(1)
    f, ax = pair(2.55)
    for j, k in enumerate("EG"):
        if j == 0:
            h = np.linspace(0, 1, 600)
            w = d.circle(h)[2]
        else:
            h, w = d.profile[:2]
        axis = ax[j]
        axis.plot(np.r_[-w / 2, w[::-1] / 2], np.r_[h, h[::-1]], color=ink)
        level = 0.32 * d.D[k]
        axis.fill_betweenx(h, -w / 2, w / 2, where=h <= level, color="#99d7d0")
        axis.set_aspect("equal")
        axis.set(
            xlabel="Horizontal coordinate (m)",
            ylabel="Depth (m)",
            title=["a   Circular pipe", "b   SHP_66 profile"][j],
        )
    save(2)
    tab = pd.read_csv(R / "dna.csv")
    f, axes = plt.subplots(1, 3, figsize=(7.1, 2.25), layout="constrained")
    for ax, i in zip(axes, [1, 2, 4]):
        u = tab[tab.scale == i].frequency.values.reshape(5, 5)
        im = ax.imshow(u, cmap=cm, vmin=0, vmax=max(0.01, tab.frequency.max()))
        ax.set_xticks(range(5), list("UDPVB"))
        ax.set_yticks(range(5), list("HMPCF"))
        ax.set_title(f"Lag {i * 0.75:g} s")
    f.colorbar(im, ax=axes, shrink=0.8, label="Active fraction")
    save(3)
    f, ax = plt.subplots(figsize=(7.1, 3.6), layout="constrained")
    im = ax.imshow(
        m["motifs"][:, 32].T,
        cmap=cm,
        vmin=0,
        vmax=1,
        aspect="auto",
        extent=(0, 120, 15.5, -0.5),
        interpolation="nearest",
    )
    ax.set_yticks(
        range(16),
        "Edge Corner Loop Break Diamond Merge Split Return Pulse Wave Compression Expansion Hysteresis Fractal Transition Balance".split(),
    )
    ax.set_xlabel("Time (s)")
    f.colorbar(im, ax=ax, label="Membership", shrink=0.8)
    save(4)
    f, axes = plt.subplots(1, 4, figsize=(7.1, 2.3), layout="constrained")
    for idx, ax in enumerate(axes):
        w = m["routes"][:, 32, :, idx].T
        im = ax.imshow(
            w, aspect="auto", cmap="BrBG", vmin=-1, vmax=1, extent=(0, 120, 4.5, -0.5)
        )
        ax.set_yticks(range(5), list("HMPCF"))
        ax.set_xlabel("Time (s)")
        ax.set_title(["Edge", "Corner", "Loop", "Break"][idx])
    f.colorbar(im, ax=axes, shrink=0.7, label="Route weight")
    save(5)
    f, ax = pair()
    V = z["V"] * 1e6
    for j in range(3):
        ax[0].plot(z["t"], V[:, j], color=[teal, red, blue][j], label=f"Zone {j + 1}")
    ax[0].set(
        title="a   Regional momentum",
        xlabel="Time (s)",
        ylabel="Residual (10⁻⁶ m³ s⁻²)",
    )
    ax[0].legend(ncol=3, fontsize=7)
    ax[1].plot(z["t"], V.mean(1), color=blue, label="Mean")
    ax[1].plot(z["t"], V[:, 0] - V[:, 2], color=red, label="Zone 1 minus 3")
    ax[1].legend(fontsize=7)
    ax[1].set(
        title="b   Common and difference signals",
        xlabel="Time (s)",
        ylabel="Residual (10⁻⁶ m³ s⁻²)",
    )
    save(6)
    f, ax = pair(2.8)
    for j, key in enumerate(["q", "v"]):
        for name, color, line, label in [
            (key, ink, "-", "SWMM"),
            ("Point", teal, "--", "Point"),
            ("Weak", blue, ":", "Weak"),
            ("Two", red, "-.", "Two levels"),
        ]:
            col = ("v_" if j and name != key else "") + name
            ax[j].plot(
                p["t"],
                p[col][:, 8] * (1 if j else 1000),
                color=color,
                ls=line,
                label=label,
            )
        ax[j].set(
            title=["a   Midpoint discharge", "b   Midpoint velocity"][j],
            xlabel="Time from pulse onset (s)",
            ylabel=["Discharge (L/s)", "Velocity (m/s)"][j],
        )
        ax[j].legend(ncol=2, fontsize=7, loc="best")
    save(7)
    f, ax = pair(2.7)
    for j, b in enumerate(a):
        i = b.h.idxmax()
        c = b.loc[i - pd.Timedelta("3h") : i + pd.Timedelta("3h")]
        c = c.reindex(pd.date_range(c.index[0], c.index[-1], freq=["min", "3min"][j]))
        ax[j].plot(c.index, c.h, color=blue, label="Depth (m)")
        ax[j].plot(c.index, c.v, color=red, label="Velocity (m/s)")
        ax[j].xaxis.set_major_formatter(md.DateFormatter("%H:%M"))
        ax[j].set(
            title="ab"[j] + "   " + sites[j],
            xlabel=i.strftime("%d %b %Y") + "  ·  local time",
            ylabel="Recorded value",
        )
        ax[j].legend(fontsize=7)
    save(8)
    for ii, key in enumerate(["v", "q"]):
        f, ax = pair(3.1)
        for j, b in enumerate(a):
            y = b[key]
            v = b[key + "_Omega"]
            lim = max(y.max(), v.max()) * 1.03
            im = ax[j].hexbin(
                y,
                v,
                mincnt=1,
                gridsize=55,
                cmap="viridis",
                bins="log",
                linewidths=0,
                rasterized=True,
            )
            ax[j].plot([0, lim], [0, lim], ls="--", color=red, lw=1)
            unit = ["m/s", "L/s"][ii]
            ax[j].set(
                title="ab"[j] + "   " + sites[j],
                xlabel="Recorded (" + unit + ")",
                ylabel="Selected model (" + unit + ")",
                xlim=(0, lim),
                ylim=(0, lim),
            )
            ax[j].set_aspect("equal")
        f.colorbar(im, ax=ax, shrink=0.7, label="Samples per bin")
        save(ii + 9)
    f, ax = pair()
    for j, k in enumerate("EG"):
        b = pd.read_csv(R / f"selection_{k}.csv")
        u = b.groupby("size").loss.min().cummin()
        ax[j].step(u.index, u.values, where="post", color=teal, alpha=0.8)
        ax[j].scatter(b["size"], b.loss, s=25, color=blue)
        ax[j].scatter(
            b[b.selected]["size"],
            b[b.selected].loss,
            s=90,
            marker="*",
            color=red,
            label="Selected",
            zorder=3,
        )
        ax[j].set(
            title="ab"[j] + "   " + sites[j],
            xlabel="Coefficients",
            ylabel="Validation loss",
            xticks=[1, 4, 7, 10, 13, 16],
        )
        ax[j].legend()
    save(11)
    f, ax = pair()
    for j, b in enumerate(a):
        x = b.filter(like="effect_") * 1000
        u = np.arange(4)
        ax[j].barh(u - 0.17, x.abs().mean(), 0.32, color=blue, label="Mean absolute")
        ax[j].barh(u + 0.17, x.mean(), 0.32, color=teal, label="Signed mean")
        ax[j].axvline(0, color=ink, lw=0.7)
        ax[j].set_yticks(u, ["Shape", "Trend", "Event", "Route"])
        ax[j].set(title="ab"[j] + "   " + sites[j], xlabel="Refit difference (mm/s)")
        ax[j].legend(fontsize=7, loc="upper right")
    save(12)
    f, ax = pair()
    for j, b in enumerate(a):
        c = ((b.v >= b.v_lo) & (b.v <= b.v_hi)).resample("D").mean()
        ax[j].plot(c.index, c, color=teal)
        ax[j].axhline(0.9, color=red, ls="--")
        ax[j].set(
            title="ab"[j] + "   " + sites[j],
            ylabel="Daily coverage",
            ylim=(-0.02, 1.04),
            xlabel="Test date",
        )
        ax[j].xaxis.set_major_locator(md.AutoDateLocator(minticks=3, maxticks=5))
        ax[j].xaxis.set_major_formatter(md.DateFormatter("%d %b"))
    save(13)
    f, ax = pair()
    for j, fn in enumerate(["inverse", "pipe_noise"]):
        b = pd.read_csv(R / (fn + ".csv"))
        b = b[(b.noise > 0) & (b.contrast == 1)]
        for i, (w, ad, name) in enumerate(
            [(False, False, "Point"), (True, False, "Weak"), (True, True, "Adaptive")]
        ):
            u = b[(b.weak == w) & (b.adaptive == ad)].groupby("noise").v_rmse
            ax[j].bar(
                np.arange(2) + (i - 1) * 0.25,
                u.mean(),
                0.23,
                yerr=u.std(),
                color=[grey, teal, blue][i],
                label=name,
                capsize=2,
            )
        ax[j].set_xticks([0, 1], ["0.5", "2.0"])
        ax[j].set(
            title=["a   Manufactured wave", "b   SWMM reach"][j],
            xlabel="Depth noise SD (mm)",
            ylabel="Velocity RMSE (m/s)",
            ylim=(0, ax[j].get_ylim()[1] * 1.28),
        )
        ax[j].legend(ncol=3, fontsize=7)
    save(14)
    f, ax = pair()
    tr = pd.read_csv(R / "transfer.csv")
    for j, key in enumerate(["v", "q"]):
        for l, nm in enumerate(["Local", "Transferred"]):
            v = (
                [np.sqrt(np.mean((b[key] - b[key + "_Omega"]) ** 2)) for b in a]
                if not l
                else [
                    tr[
                        (tr.target == k) & (tr.quantity == key) & (tr.method == "Omega")
                    ].RMSE.iloc[0]
                    for k in "EG"
                ]
            )
            ax[j].bar(
                np.arange(2) + (l - 0.5) * 0.35, v, 0.33, color=[teal, red][l], label=nm
            )
        ax[j].set_xticks([0, 1], sites)
        ax[j].set(
            title=["a   Velocity", "b   Discharge"][j],
            ylabel=["RMSE (m/s)", "RMSE (L/s)"][j],
            ylim=(0, ax[j].get_ylim()[1] * 1.25),
        )
        ax[j].legend(ncol=2, fontsize=7)
    save(15)
