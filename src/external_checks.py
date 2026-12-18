"""External checks: general configuration on three archives and sensor-health screening (Norway)."""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import sewerflowpat_general as sg
from src import norway as nw
from src import omega_field as o
from src import washtreet as wt

RES = Path("results")


def general_check(hyd_root: Path, wash_root: Path) -> pd.DataFrame:
    """Fit the general configuration with the command-line tool on each archive."""
    z = np.load("data_manifest/SHP_66.npz")
    secs = {"E": (sg.Section(diameter=1.0), 0.00155, 0.017),
            "G": (sg.Section(depth_table=z["z"], width_table=z["w"]), 0.09 / 72.5, 0.013)}
    rows = []
    for k, (sec, sl, n) in secs.items():
        a = pd.read_csv(RES / f"omega_predictions_{k}.csv.gz", index_col=0, parse_dates=True).dropna(subset=["h", "v"])
        cut = int(0.8 * len(a))
        tr, te = a.iloc[:cut], a.iloc[cut:]
        m = sg.fit(tr.index, tr.h.values, tr.v.values, sec, sl, n)
        p = m.predict(te.index, te.h.values)
        f = tr.iloc[: int(0.6 * cut)]
        vm = sg.manning_velocity(sec, f.h.values, sl, n)
        s = np.sum(vm * f.v.values) / np.sum(vm * vm)
        cal = s * sg.manning_velocity(sec, te.h.values, sl, n)
        rm = lambda x: float(np.sqrt(np.mean((x - te.v.values) ** 2)))
        rows.append(dict(data=k, held_out=len(te), rmse_calibrated_manning=rm(cal), rmse_general=rm(p.v_hat.values),
                         coverage=float(np.mean((te.v.values >= p.v_lo) & (te.v.values <= p.v_hi))), **m.summary))
    sec = sg.Section(diameter=0.19)
    find = lambda root, name: [p for p in Path(root).rglob(name) if p.is_dir()][0]
    parts = []
    for i, t in enumerate(["HY02_30_O", "HY04_50_O", "HY06_80_O"]):
        x = wt.read_test(find(hyd_root, t)).dropna(subset=["s6", "q"])
        x = x[(x.s6 >= 0.005) & (x.q > 0)]
        A, _, _ = sec.props(x.s6.values)
        x["v"] = x.q / 1000 / A
        x["time"] = pd.Timestamp("2020-01-01") + pd.Timedelta(days=i) + x.index
        parts.append(x)
    tr = pd.concat(parts)
    m = sg.fit(tr.time, tr.s6.values, tr.v.values, sec, 0.0052, 0.010)
    ref = pd.read_csv(RES / "washtreet/external_predictions.csv.gz")
    ref = ref[ref.method == "SewerFlowPat-Ω XAI"]
    out = []
    for t in ref.test.unique():
        r = ref[ref.test == t]
        x = wt.read_test(find(wash_root, t)).reindex(pd.to_timedelta(r.t_s.values, unit="s"))
        p = m.predict(pd.Timestamp("2021-01-01") + x.index, x.s6.values)
        out.append(pd.DataFrame({"test": t, "q": r.q.values, "qhat": p.q_hat_Ls.values,
                                 "lo": p.q_lo_Ls.values, "hi": p.q_hi_Ls.values}))
    q = pd.concat(out)
    nse = lambda d: float(1 - np.sum((d.qhat - d.q) ** 2) / np.sum((d.q - d.q.mean()) ** 2))
    rows.append(dict(data="WASHTREET", held_out=len(q), nse=nse(q), nse_without_ST22=nse(q[q.test != "ST22_80_D1_O"]),
                     coverage=float(np.mean((q.q >= q.lo) & (q.q <= q.hi))), **m.summary))
    df = pd.DataFrame(rows)
    df.to_csv(RES / "general_check.csv", index=False)
    return df


def norway_screening(norway_dir: Path, fig_dir=Path("figures_omega")) -> pd.DataFrame:
    """Ratio of recorded velocity to the scaled Manning anchor at the Norwegian inflow meter."""
    nw.install()
    x = nw.read(Path(norway_dir))
    m = x.h.between(0.005, 0.9 * nw.D_IN) & x.v.notna()
    xm = x[m].copy()
    vm = o.manning(xm.h.values, "N")[3]
    fit = (xm.index < "2023-09-01") & (xm.v > 0.02)
    s = np.dot(vm[fit], xm.v.values[fit]) / np.dot(vm[fit], vm[fit])
    xm["ratio"] = xm.v / (s * vm)
    mon = xm.groupby(xm.index.to_period("M")).agg(n=("v", "size"), h=("h", "median"), v=("v", "median"),
                                                  ratio=("ratio", "median"))
    (RES / "norway").mkdir(parents=True, exist_ok=True)
    mon.to_csv(RES / "norway/monthly_ratio.csv")
    dr = xm.ratio.groupby(xm.index.normalize()).median()
    fig, ax = plt.subplots(figsize=(7.2, 2.6))
    ax.plot(dr.index, dr.values, color="#0072B2", lw=1)
    ax.axhline(1, color="#555555", lw=0.8)
    for y in (0.75, 1.25):
        ax.axhline(y, color="#999999", lw=0.7, ls="--")
    ax.axvspan(pd.Timestamp("2023-01-01"), pd.Timestamp("2023-09-01"), color="#E8EEF6", lw=0, zorder=0)
    ax.text(pd.Timestamp("2023-01-10"), 1.85, "anchor fitted", fontsize=7, color="#335")
    ax.set_ylabel("Recorded / anchor velocity")
    ax.set_ylim(0, 2.0)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    ax.set_title("Norwegian inflow meter: daily median ratio of recorded velocity to the scaled Manning anchor",
                 fontsize=8, loc="left")
    fig.savefig(Path(fig_dir) / "fig_norway_health.png", dpi=600, bbox_inches="tight")
    plt.close(fig)
    return mon
