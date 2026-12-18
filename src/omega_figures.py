"""Statistics, connectome analysis and figures for the motif-correction model."""

from __future__ import annotations

import json
import os
import pathlib

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
from scipy.stats import wilcoxon

from . import data as d
from . import connectome as cn
from .analysis import metrics

R = d.R
FIG = pathlib.Path("figures_omega")
SITE = {"E": "Dübendorf", "G": "Graz"}
NAMES = {
    "OmegaXAI": "SewerFlowPat-Ω XAI",
    "OmegaTeacher": "Ω teacher (all motifs)",
    "OmegaGeometryOnly": "Ω geometry only",
    "OmegaUnweighted": "Ω distilled, unweighted",
    "ForestMotif": "Random forest, motif inputs",
    "BoostMotifNoAnchor": "Boosting, motif inputs, no anchor",
    "Manning": "Reference Manning",
    "CalM": "Calibrated Manning",
    "Chezy_DW": "Chézy",
    "Rating": "Power rating curve",
    "RegNLS": "Regularized power law",
    "Kalman": "Filtered Manning",
    "Omega": "Scalar Ω",
    "Full": "Linear motif Ω",
    "Forest": "Random forest, depth lags",
    "Boost": "Gradient boosting, depth lags",
    "MLP": "Multilayer perceptron",
    "GRU": "Gated recurrent unit*",
    "FrictionNN": "Friction-penalized network*",
}


def panel_letter(ax, l, **kwargs):
    ax.text(-0.15,1.04,l,transform=ax.transAxes,fontweight="bold",fontsize=10)


def style():
    """Use local Matplotlib defaults without optional third-party plugins."""
    plt.rcParams.update({"font.size":9,"axes.spines.top":False,"axes.spines.right":False,
                         "savefig.dpi":600,"savefig.bbox":"tight","font.family":"DejaVu Sans"})


def save(fig, name):
    FIG.mkdir(exist_ok=True)
    fig.savefig(FIG / f"{name}.png", dpi=600)
    rc = globals().get("render_check")
    if rc is not None:
        try:
            found = rc(fig, final_width_in=7.2, min_pt=6)
            found = {k: v for k, v in found.items() if v}
            print("layout check", name, found if found else "nothing found", flush=True)
        except Exception as e:  # the check is advisory
            print("layout check failed", name, e)
    plt.close(fig)


# ----------------------------------------------------------------------------------------------
# Statistics
# ----------------------------------------------------------------------------------------------

def table(k: str) -> pd.DataFrame:
    """One row per held-out record with every method's velocity estimate."""
    new = pd.read_csv(R / f"omega_predictions_{k}.csv.gz", index_col=0, parse_dates=True)
    old = pd.read_csv(R / f"predictions_{k}.csv.gz", index_col=0, parse_dates=True)
    arch = pd.read_csv(pathlib.Path("archived/results") / f"predictions_{k}.csv.gz", index_col=0,
                       parse_dates=True)
    assert new.index.equals(old.index) and new.index.equals(arch.index)
    assert np.allclose(new.v.values, old.v.values)
    for m in ["Manning", "CalM", "Chezy_DW", "Rating", "RegNLS", "Kalman", "Omega", "Full",
              "Forest", "Boost", "MLP"]:
        new["v_" + m] = old["v_" + m].values
    for m in ["GRU", "FrictionNN"]:
        new["v_" + m] = arch["v_" + m].values
    return new


def all_metrics(k: str, a: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for c in [c for c in a.columns if c.startswith("v_") and c not in ("v_lo", "v_hi")]:
        m = c[2:]
        p = a[c].values
        rows.append(dict(site=k, method=m, name=NAMES.get(m, m), **{
            "v_" + s: x for s, x in metrics(a.v.values, p).items() if s in ("RMSE", "MAE", "NSE", "KGE", "bias", "MedAE")},
            **{"q_" + s: x for s, x in metrics(a.q.values, p * a.A.values * 1000).items()
               if s in ("RMSE", "MAE", "NSE", "KGE")}))
    df = pd.DataFrame(rows).sort_values("v_RMSE")
    df.to_csv(R / f"omega_all_metrics_{k}.csv", index=False)
    return df


def paired(k: str, a: pd.DataFrame, seed: int = 2026) -> pd.DataFrame:
    """Daily MAE differences (Ω XAI minus comparator), day-block bootstrap, signed-rank, Holm."""
    rng = np.random.default_rng(seed)
    day = a.index.normalize()
    rows = []
    for target in ["v", "q"]:
        obs = a[target].values
        loss = {}
        for c in [c for c in a.columns if c.startswith("v_") and c not in ("v_lo", "v_hi")]:
            p = a[c].values * (a.A.values * 1000 if target == "q" else 1)
            loss[c[2:]] = np.abs(obs - p)
        L = pd.DataFrame(loss, index=a.index).groupby(day).mean()
        idx = rng.integers(len(L), size=(5000, len(L)))
        for m in L.columns:
            if m == "OmegaXAI":
                continue
            diff = (L.OmegaXAI - L[m]).to_numpy()
            b = diff[idx].mean(1)
            rows.append(dict(site=k, target=target, comparator=m, days=len(diff), delta_MAE=diff.mean(),
                             lo=np.quantile(b, 0.025), hi=np.quantile(b, 0.975), win=np.mean(diff < 0),
                             p=wilcoxon(diff).pvalue if np.any(diff) else 1.0))
    df = pd.DataFrame(rows)
    out = []
    for _, g in df.groupby("target"):
        g = g.sort_values("p").copy()
        g["Holm"] = (g.p * np.arange(len(g), 0, -1)).cummax().clip(upper=1)
        out.append(g)
    df = pd.concat(out)
    df.to_csv(R / f"omega_paired_{k}.csv", index=False)
    return df


def ci_rmse(k: str, a: pd.DataFrame, seed: int = 2026) -> pd.DataFrame:
    """Day-block bootstrap 95 % intervals of test velocity RMSE for the main methods."""
    rng = np.random.default_rng(seed)
    day = a.index.normalize()
    days = np.unique(day)
    groups = [np.flatnonzero(day == u) for u in days]
    rows = []
    for m in ["OmegaXAI", "CalM", "Forest", "Boost", "FrictionNN", "Omega"]:
        e2 = (a["v_" + m].values - a.v.values) ** 2
        s = np.array([e2[g].sum() for g in groups])
        n = np.array([len(g) for g in groups])
        b = rng.integers(len(days), size=(5000, len(days)))
        boot = np.sqrt(s[b].sum(1) / n[b].sum(1))
        rows.append(dict(site=k, method=m, RMSE=np.sqrt(e2.mean()), lo=np.quantile(boot, 0.025),
                         hi=np.quantile(boot, 0.975)))
    df = pd.DataFrame(rows)
    df.to_csv(R / f"omega_rmse_ci_{k}.csv", index=False)
    return df


def extrapolation(k: str, a: pd.DataFrame) -> pd.DataFrame:
    """Errors for test depths above the largest training depth (shape preservation check)."""
    split = pd.read_csv(R / f"split_{k}.csv")
    hmax = split.loc[0, "max_h"]
    if k=="E":
        hmax=round(float(hmax),3)
    m = (a.h.values.round(3) if k=="E" else a.h.values) > hmax
    rows = []
    for meth in ["OmegaXAI", "CalM", "Forest", "Boost", "ForestMotif", "BoostMotifNoAnchor", "FrictionNN", "OmegaGeometryOnly"]:
        if m.sum() < 2:
            break
        rows.append(dict(site=k, method=meth, n=int(m.sum()), h_train_max=hmax,
                         **{s: x for s, x in metrics(a.v.values[m], a["v_" + meth].values[m]).items()
                            if s in ("RMSE", "MAE", "bias")}))
    df = pd.DataFrame(rows)
    df.to_csv(R / f"omega_extrapolation_{k}.csv", index=False)
    return df


# ----------------------------------------------------------------------------------------------
# Connectome
# ----------------------------------------------------------------------------------------------

def gauge_fields(k: str, a: pd.DataFrame) -> dict:
    """Five gauge fields on the held-out rows (contiguous grid not required for routes)."""
    params = json.loads((R / f"omega_params_{k}.json").read_text())
    n_eff = params["effective_n"]
    v = a.v_OmegaXAI.values
    Rh = d.geo(a.h.values, k)[1]
    f = {"H": a.h.values, "M": a.f_mass_15.values, "C": v ** 2 / (2 * 9.81),
         "F": n_eff ** 2 * v ** 2 / Rh ** (4 / 3)}
    if "f_diamond_h_minus_chamber" in a and a.f_diamond_h_minus_chamber.notna().mean() > 0.9:
        f["P"] = a.f_diamond_h_minus_chamber.ffill().bfill().values * d.D[k]
    return f


def connectome_analysis(k: str, a: pd.DataFrame) -> tuple:
    lag = 5 if k == "E" else 2  # five and six minutes
    f = gauge_fields(k, a)
    # break the chain where the held-out rows are not consecutive on the grid
    step = pd.Timedelta("1min" if k == "E" else "3min")
    gap = np.r_[True, np.diff(a.index.values) != step.to_timedelta64()]
    scales = {}
    for key, x in f.items():
        inc = np.abs(x - np.r_[np.full(lag, x[0]), x[:-lag]])
        scales[key] = max(np.median(inc[inc > 0]) if np.any(inc > 0) else 1e-6, 1e-9)
    states = cn.codon_states(f, lag, scales)
    run_start = np.maximum.accumulate(np.where(gap, np.arange(len(gap)), 0))
    valid = (np.arange(len(gap)) - run_start) >= 2 * lag
    g = a.g.values
    # discovery split: recorded velocity relative to the scaled Manning anchor (more than 5 %)
    y = np.log(a.v.values / a.vM.values)
    up = valid & (y > np.log(1.05))
    dn = valid & (y < np.log(1 / 1.05))
    W_up, act_up = cn.route_matrix(states, up)
    W_dn, act_dn = cn.route_matrix(states, dn)
    W_all, act_all = cn.route_matrix(states, valid)
    rows = []
    for name, W, mask in [("faster", W_up, up), ("slower", W_dn, dn)]:
        tot = W.sum()
        for i in range(25):
            for j in range(25):
                if W[i, j] > 0:
                    rows.append(dict(site=k, regime=name, source=cn.CODONS[i], target=cn.CODONS[j],
                                     count=int(W[i, j]), share=W[i, j] / tot,
                                     lift=(W[i, j] / tot) / (W_all[i, j] / W_all.sum())))
    routes = pd.DataFrame(rows).sort_values(["regime", "count"], ascending=[True, False])
    routes.to_csv(R / f"omega_routes_{k}.csv", index=False)
    # codon activity and mean correction when active
    stat = []
    for j, fld in enumerate(cn.FIELDS):
        for o in range(5):
            on = valid & (states[:, j] == o + 1)
            stat.append(dict(site=k, codon=fld + cn.OPS[o], observable=bool(states[0, j] >= 0),
                             frequency=on.sum() / valid.sum(), mean_g=float(g[on].mean()) if on.any() else np.nan,
                             mean_log_ratio_recorded=float(y[on].mean()) if on.any() else np.nan,
                             share_faster=float(up[on].mean()) if on.any() else np.nan,
                             share_slower=float(dn[on].mean()) if on.any() else np.nan,
                             mean_velocity_change=float(np.mean(a.v_OmegaXAI.values[on] - a.vM.values[on]))
                             if on.any() else np.nan))
    pd.DataFrame(stat).to_csv(R / f"omega_codons_{k}.csv", index=False)
    np.save(R / f"omega_states_{k}.npy", states)
    obs = {fld: fld in f for fld in cn.FIELDS}
    base = W_all / max(W_all.sum(), 1)
    with np.errstate(all="ignore"):
        L_up = np.where(base > 0, (W_up / max(W_up.sum(), 1)) / base, 0)
        L_dn = np.where(base > 0, (W_dn / max(W_dn.sum(), 1)) / base, 0)
    return (W_up, act_up, L_up), (W_dn, act_dn, L_dn), obs, int(up.sum()), int(dn.sum()), states


def fig_connectome(k: str, res: tuple):
    (W_up, act_up, L_up), (W_dn, act_dn, L_dn), obs, n_up, n_dn, _ = res
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 4.0))
    cn.draw(axes[0], W_up, act_up, f"Velocity ratio > 1.05\n(n = {n_up:,} records)", obs, lift=L_up)
    cn.draw(axes[1], W_dn, act_dn, f"Velocity ratio < 1/1.05\n(n = {n_dn:,} records)", obs, lift=L_dn)
    for ax, l in zip(axes, "ab"):
        ax.text(-0.02, 1.0, l, transform=ax.transAxes, fontweight="bold", fontsize=10, va="top")
    handles = [plt.Line2D([], [], color=cn.COLORS[f], lw=2.5, label=f"{f}  {cn.FIELD_NAMES[f]}"
                          + ("" if obs[f] else " (not observed)")) for f in cn.FIELDS]
    fig.legend(handles=handles, loc="lower center", ncol=5, frameon=False, fontsize=7,
               bbox_to_anchor=(0.5, 0.01), handlelength=1.2, columnspacing=0.9)
    fig.subplots_adjust(bottom=0.115,top=0.83,left=0.02,right=0.98,wspace=0.06)
    save(fig, f"fig_connectome_{k}")


# ----------------------------------------------------------------------------------------------
# Other figures
# ----------------------------------------------------------------------------------------------

def fig_pipeline():
    """Separate prediction from checks that require paired reference observations."""
    fig,ax=plt.subplots(figsize=(7.2,2.72))
    fig.subplots_adjust(left=.005,right=.995,top=.98,bottom=.02)
    ax.set(xlim=(0,100),ylim=(0,39))
    ax.axis("off")
    def box(x,y,w,h,title,detail,fill,fg):
        ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle="round,pad=0.1,rounding_size=1.0",
                                    fc=fill,ec=fg,lw=.68))
        ax.text(x+w/2,y+h-3.3,title,ha="center",va="center",color=fg,fontsize=8.4,fontweight="bold")
        ax.text(x+w/2,y+(h-5)/2,detail,ha="center",va="center",color="#182D40",fontsize=7.8,linespacing=1.3)
    navy="#153B5C"
    green="#00685F"
    box(.6,21.5,20.8,16,"Observations","Depth series\nCross-section and slope\nAuxiliary levels at Graz","#F1F6FA",navy)
    box(26,21.5,20.8,16,"Reference", "Wetted area $A(h)$\nHydraulic radius $R(h)$\nScaled velocity $s v_M$","#EAF5F4",green)
    box(51.4,21.5,21.6,16,"Correction","Selected input families\nBoosted regression trees\n"+r"$-1.2 \leq g \leq 1.2$","#EAF5F4",green)
    box(77.6,21.5,21.8,16,"Estimates",r"$\hat{v}=s v_M\exp(g)$"+"\n"+r"$\hat{Q}=A(h)\hat{v}$","#F1F6FA",navy)
    for x in (21.4,46.8,73):
        ax.add_patch(FancyArrowPatch((x,29.5),(x+4.6,29.5),arrowstyle="-|>",lw=1.0,mutation_scale=8,color=navy))
    ax.text(0.6,17.3,"Checks with reference observations",fontsize=8.4,va="center",fontweight="bold",color=navy)
    ax.plot([33,99.4],[17.3]*2,color="#B1C5D2",lw=.8)
    box(.6,0.7,30.8,12.5,"Selection","Compare added inputs with\nthe geometry-only correction","#F5F7FA",navy)
    box(34.6,0.7,30.8,12.5,"Interval calibration","Use held-out residuals to obtain\nnominal 90% limits by regime","#F5F7FA",navy)
    box(68.6,0.7,30.8,12.5,"Retrospective evaluation","Check errors, coverage, state\ntransitions and event volumes","#F5F7FA",navy)
    save(fig,"fig_pipeline")


def fig_sites():
    from PIL import Image
    fig = plt.figure(figsize=(7.2, 3.3))
    gs = fig.add_gridspec(1, 3, width_ratios=[0.8, 0.9, 1.9], wspace=0.35)
    ax = fig.add_subplot(gs[0])
    t = np.linspace(0, 2 * np.pi, 400)
    ax.plot(0.5 * np.cos(t), 0.5 + 0.5 * np.sin(t), color="#1F2A36", lw=1.2)
    h = 0.32
    xs = np.linspace(-0.5, 0.5, 400)
    yb = 0.5 - np.sqrt(np.clip(0.25 - xs ** 2, 0, None))
    ax.fill_between(xs, yb, np.minimum(h, 0.5 + np.sqrt(np.clip(0.25 - xs ** 2, 0, None))),
                    where=yb <= h, color="#9AD7CF")
    ax.set_aspect("equal")
    ax.set_xlabel("Width (m)")
    ax.set_ylabel("Depth (m)")
    ax.set_title("Dübendorf, D = 1 m", fontsize=8)
    ax2 = fig.add_subplot(gs[1])
    z, w, *_ = d.profile
    ax2.plot(w / 2, z, color="#1F2A36", lw=1.2)
    ax2.plot(-w / 2, z, color="#1F2A36", lw=1.2)
    m = z <= 0.67
    ax2.fill_betweenx(z[m], -w[m] / 2, w[m] / 2, color="#9AD7CF")
    ax2.set_aspect("equal")
    ax2.set_xlabel("Width (m)")
    ax2.set_title("Graz inlet, 2.1 m", fontsize=8)
    ax3 = fig.add_subplot(gs[2])
    img = Image.open("assets/graz_network_map.png")
    ax3.imshow(img)
    ax3.axis("off")
    ax3.set_title("Graz-West R05 network", fontsize=8)
    for a_, l in zip([ax, ax2, ax3], "abc"):
        a_.text(-0.25 if l != "c" else -0.04, 1.1, l, transform=a_.transAxes, fontweight="bold", fontsize=10)
    save(fig, "fig_sites")


def fig_distill():
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.9))
    for ax, k, l in zip(axes, "EG", "ab"):
        p = pd.read_csv(R / f"omega_distillation_{k}.csv")
        base = p.loc[p.step == 0, "loss"].iloc[0]
        q = p[p.step > 0]
        for s_, g in q.groupby("step"):
            acc = g.accepted.astype(bool).values
            ax.scatter(np.full(len(g), s_), (g.loss / base - 1) * 100, s=16,
                       c=np.where(acc, "#0072B2", "#B0B0B0"), zorder=3)
            for _, r in g.iterrows():
                if r.accepted:
                    ax.annotate("+ " + r.added, (s_, (r.loss / base - 1) * 100), xytext=(6, -3),
                                textcoords="offset points", fontsize=7, color="#0B4F7C")
        t = p[p.step == -1]
        ax.axhline((t.loss.iloc[0] / base - 1) * 100, color="#D55E00", lw=0.8, ls=":")
        if k == "E":
            ax.text(0.98, 0.80, "blue: admitted family   grey: rejected\ndashed: 1 % gain needed   dotted: teacher",
                    transform=ax.transAxes, ha="right", va="center", fontsize=6.5, color="#4A4A4A")
        ax.axhline(0.0, color="#6B6B6B", lw=0.6)
        ax.axhline(-1.0, color="#6B6B6B", lw=0.8, ls="--")
        ax.set_xlabel("Forward step (families added)")
        ax.set_ylabel("Validation loss vs anchor (%)")
        ax.set_title(f"{SITE[k]}", fontsize=8, loc="left")
        ax.text(-0.2, 1.06, l, transform=ax.transAxes, fontweight="bold", fontsize=10)
        ax.set_xlim(0.5, q.step.max() + 1.2)
        ax.margins(y=0.12)
    fig.tight_layout()
    save(fig, "fig_distill")


def fig_scatter(tabs):
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.2))
    for ax, k, l in zip(axes, "EG", "ab"):
        a = tabs[k]
        hb = ax.hexbin(a.v, a.v_OmegaXAI, gridsize=55, bins="log", cmap="viridis", mincnt=1, linewidths=0)
        lo_, hi_ = min(a.v.min(), a.v_OmegaXAI.min()), max(a.v.max(), a.v_OmegaXAI.max())
        pad = 0.03 * (hi_ - lo_)
        lim = [lo_ - pad, hi_ + pad]
        ax.plot(lim, lim, color="#D55E00", lw=0.9, ls="--")
        ax.set_xlim(lim)
        ax.set_ylim(lim)
        ax.set_xlabel("Recorded velocity (m/s)")
        ax.set_ylabel("Estimated velocity (m/s)")
        mm = metrics(a.v.values, a.v_OmegaXAI.values)
        ax.set_title(f"{SITE[k]}: RMSE {mm['RMSE']:.4f} m/s, n = {len(a):,}", fontsize=8, loc="left")
        cb = fig.colorbar(hb, ax=ax, fraction=0.046, pad=0.03)
        cb.set_label("Records per cell", fontsize=7)
        ax.text(-0.2, 1.06, l, transform=ax.transAxes, fontweight="bold", fontsize=10)
    fig.tight_layout()
    save(fig, "fig_scatter")


def fig_storm(a: pd.DataFrame, states: np.ndarray, k: str = "G"):
    """Hydraulic Motif Atlas for the test day with the largest depth range."""
    day = a.index.normalize()
    rng = a.groupby(day).h.agg(lambda s: s.max() - s.min())
    dmax = rng.idxmax()
    m = (a.index >= dmax - pd.Timedelta("6h")) & (a.index < dmax + pd.Timedelta("30h"))
    b = a[m]
    sb = states[m]
    peak = b.h.idxmax()
    w = (b.index >= peak - pd.Timedelta("6h")) & (b.index <= peak + pd.Timedelta("8h"))
    b, sb = b[w], sb[w]
    fig, axes = plt.subplots(3, 1, figsize=(7.2, 7.4), sharex=True,
                             gridspec_kw=dict(height_ratios=[1, 1.3, 3.0], hspace=0.1))
    axes[0].plot(b.index, b.h, color="#0072B2", lw=1)
    axes[0].set_ylabel("Depth (m)")
    axes[1].fill_between(b.index, b.v_lo, b.v_hi, color="#9AD7CF", lw=0, label="90 % interval")
    axes[1].plot(b.index, b.v, color="#1F2A36", lw=1, label="Recorded")
    axes[1].plot(b.index, b.v_OmegaXAI, color="#D55E00", lw=1, label="SewerFlowPat-Ω XAI")
    axes[1].plot(b.index, b.vM, color="#7A7A7A", lw=0.8, ls="--", label="Manning anchor")
    axes[1].set_ylabel("Velocity (m/s)")
    axes[1].legend(frameon=False, fontsize=7, ncol=4, loc="upper left")
    ax = axes[2]
    for j, f in enumerate(cn.FIELDS):
        for o in range(5):
            row = j * 5 + o
            on = sb[:, j] == o + 1
            if sb[0, j] < 0:
                ax.axhspan(row - 0.5, row + 0.5, color="#F0F0F0", lw=0)
                continue
            ax.scatter(b.index[on], np.full(on.sum(), row), s=3, marker="s", color=cn.COLORS[f], lw=0)
    ax.set_yticks(range(25))
    ax.set_yticklabels(cn.CODONS, fontsize=6)
    ax.set_ylim(24.6, -0.6)
    ax.set_ylabel("Active codon")
    for i, l in enumerate("abc"):
        axes[i].text(-0.13, 1.0, l, transform=axes[i].transAxes, fontweight="bold", fontsize=10, va="top")
    axes[0].set_title(f"{SITE[k]} storm of {peak:%d %B %Y}: depth, velocity and the active motif codons",
                      fontsize=8, loc="left")
    fig.autofmt_xdate()
    save(fig, f"fig_atlas_{k}")
    return str(peak)


def fig_importance():
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.6))
    for ax, k, l in zip(axes, "EG", "ab"):
        p = pd.read_csv(R / f"omega_family_importance_{k}.csv")
        p["delta"] = (p.rmse_without - p.rmse_with) * 1000
        p = p.sort_values("delta")
        col = np.where(p.get("note", pd.Series([np.nan] * len(p))).isna(), "#0072B2", "#B0B0B0")
        ax.barh(p.family, p.delta, color=col)
        ax.axvline(0, color="#3A3A3A", lw=0.6)
        ax.set_xlabel("Test RMSE reduction by the family (mm/s)")
        ax.set_title(SITE[k] + ("   (blue: retained, grey: not retained)" if k == "E" else ""), fontsize=8, loc="left")
        ax.text(-0.3, 1.06, l, transform=ax.transAxes, fontweight="bold", fontsize=10)
    fig.tight_layout()
    save(fig, "fig_importance")


def make():
    style()
    tabs = {}
    summary = {}
    for k in "EG":
        a = table(k)
        tabs[k] = a
        all_metrics(k, a)
        paired(k, a)
        ci_rmse(k, a)
        extrapolation(k, a)
        res = connectome_analysis(k, a)
        fig_connectome(k, res)
        if k == "G":
            summary["atlas_peak"] = fig_storm(a, res[5])
    fig_pipeline()
    fig_sites()
    fig_distill()
    fig_scatter(tabs)
    fig_importance()
    (R / "omega_figure_summary.json").write_text(json.dumps(summary, indent=2))
