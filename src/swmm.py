import numpy as np, pandas as pd, re
from swmm.toolkit import solver, output, shared_enum as se
from . import data as d


def simulate() -> pd.DataFrame:
    """Replay a wet 72 h period with the three measured rainfall series."""
    start = pd.Timestamp("2011-07-27")
    end = start + pd.Timedelta("3D")
    s = d.inp
    for key, val in [
        ("START_DATE", "07/27/2011"),
        ("REPORT_START_DATE", "07/27/2011"),
        ("END_DATE", "07/30/2011"),
        ("END_TIME", "00:00:00"),
    ]:
        s = re.sub("^" + key + r"\s+\S+", key + " " + val, s, flags=re.M)
    ts = []
    for f in sorted((d.raw / "g/precipitation data").glob("*.csv")):
        x = pd.read_csv(f, index_col=0, parse_dates=True).iloc[:, 0]
        x.index = x.index.tz_localize(None)
        y = (
            x.loc[start:end]
            .resample("min")
            .sum()
            .reindex(pd.date_range(start, end, freq="min"), fill_value=0)
        )
        ts.extend(
            "TS_" + f.stem + " " + t.strftime("%m/%d/%Y %H:%M") + " " + str(v)
            for t, v in y.items()
        )
    s = (
        s[: s.index("[TIMESERIES]")]
        + "[TIMESERIES]\n"
        + "\n".join(ts)
        + "\n"
        + s[s.index("[PATTERNS]") :]
    )
    s = re.sub(r"\[REPORT\][\s\S]*?(?=\[|$)", "", s)
    s += "\n[REPORT]\nSUBCATCHMENTS NONE\nNODES NONE\nLINKS C_6500050\n"
    p = d.raw / "replay.inp"
    p.write_text(s)
    rpt = d.R / "SWMM.rpt"
    solver.swmm_run(str(p), str(rpt), str(p.with_suffix(".out")))
    h = output.init()
    output.open(h, str(p.with_suffix(".out")))
    n = output.get_times(h, se.Time.NUM_PERIODS)
    assert output.get_elem_name(h, se.ElementType.LINK, 0) == "C_6500050"
    df = pd.DataFrame(
        {
            a: output.get_link_series(h, 0, se.LinkAttribute(i), 0, n - 1)
            for i, a in enumerate(["q", "h", "v"])
        },
        index=pd.date_range(start, periods=n + 1, freq="5min")[1:],
    )
    output.close(h)
    df.to_csv(d.R / "swmm.csv")
    return df


def pipe() -> None:
    """Independent, unforced dynamic-wave single pipe experiment with a prescribed tail stage."""
    from .inverse import inverse
    from .data import circle

    head = """[TITLE]
Test reach
[OPTIONS]
FLOW_UNITS CMS
FLOW_ROUTING DYNWAVE
START_DATE 01/01/2020
REPORT_START_DATE 01/01/2020
REPORT_START_TIME 00:20:00
END_DATE 01/01/2020
END_TIME 00:25:00
ROUTING_STEP 0.1
REPORT_STEP 00:00:02
INERTIAL_DAMPING NONE
NORMAL_FLOW_LIMITED FROUDE
LENGTHENING_STEP 0
MIN_SURFAREA 0.01
VARIABLE_STEP 0
[INFLOWS]
J0 FLOW TS FLOW 1 1
[TIMESERIES]
TS 00:00 0.080
TS 00:20 0.080
TS 00:21 0.165
TS 00:22 0.165
TS 00:24 0.080
TS 00:25 0.080
[REPORT]
LINKS ALL
NODES NONE
[OUTFALLS]
J17 0 FIXED 0.39 NO
[JUNCTIONS]
"""
    s = head + "".join(f"J{i} {(17 - i) * 0.0075:.6f} 1.2 0\n" for i in range(17))
    s += "[CONDUITS]\n" + "".join(
        f"L{i} J{i} J{i + 1} 5 0.015 0 0 0\n" for i in range(17)
    )
    s += "[XSECTIONS]\n" + "".join(f"L{i} CIRCULAR 1 0 0 0 1\n" for i in range(17))
    p = d.R / "pipe.inp"
    p.write_text(s)
    path = str(d.raw / "pipe.out")
    solver.swmm_run(str(p), str(d.R / "pipe.rpt"), path)
    h = output.init()
    output.open(h, path)
    n = output.get_times(h, se.Time.NUM_PERIODS)
    assert all(
        output.get_elem_name(h, se.ElementType.LINK, i) == f"L{i}" for i in range(17)
    )
    q, H, v = [
        np.array(
            [
                output.get_link_series(h, i, se.LinkAttribute(j), 0, n - 1)
                for i in range(17)
            ]
        ).T
        for j in range(3)
    ]
    output.close(h)
    x = np.arange(17) * 5.0
    t = np.arange(n) * 2.0
    ext = x, t, H, q, v
    rows = []
    out = {}
    A, r, *_ = circle(H)
    man = r ** (2 / 3) * np.sqrt(0.0015) / 0.015
    rows.append(
        dict(
            method="Uniform",
            rmse=np.mean((man * A - q) ** 2) ** 0.5,
            v_rmse=np.mean((man - v) ** 2) ** 0.5,
        )
    )
    for nm, kw in [
        ("Weak", {}),
        ("Adaptive", dict(adaptive=True)),
        ("Point", dict(weak=False)),
        ("PointEven", dict(weak=False, even=True)),
        ("WeakEven", dict(even=True)),
        ("Two", dict(sensors=2)),
        ("Five", dict(sensors=5)),
        ("Noise1mm", dict(noise=0.001)),
        ("Free_n", dict(unknown=True)),
    ]:
        holder = []
        rows.append(dict(method=nm, **inverse(external=ext, export=holder, **kw)))
        out[nm] = holder[0][0]
        out["v_" + nm] = holder[0][1]
    pd.DataFrame(rows).to_csv(d.R / "pipe.csv", index=False)
    np.savez_compressed(
        d.R / "pipe.npz", x=x, t=t, h=H, q=q, v=v, uniform=man * A, **out
    )
