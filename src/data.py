from pathlib import Path
import numpy as np, pandas as pd, hashlib, zipfile
from scipy.integrate import cumulative_trapezoid

R = Path("results")
D = {"E": 1.0, "G": 2.1}
slope = {"E": 0.00155, "G": 0.09 / 72.5}
rough = {"E": 0.017, "G": 0.013}


def load(root: Path) -> None:
    """Discover, hash and unpack archive members under a private cache."""
    global raw, profile, inp
    raw = Path("cache")
    files = []
    for f in sorted(root.rglob("*")):
        if (
            not f.is_file()
            or f.suffix.lower()
            not in ".zip .csv .xlsx .mat .hdf5 .h5 .json .txt .parquet .inp".split()
        ):
            continue
        files.append(
            [
                f.name,
                f.stat().st_size,
                hashlib.file_digest(f.open("rb"), "sha256").hexdigest(),
            ]
        )
        if f.suffix.lower() == ".zip":
            with zipfile.ZipFile(f) as z:
                folder = (
                    "g"
                    if "sewer model/model.inp" in z.namelist()
                    else "e"
                    if "docs/Readme_NIVUS.md" in z.namelist()
                    else None
                )
                if not folder:
                    continue
                for m in z.infolist():
                    if m.is_dir():
                        continue
                    p = raw / folder / m.filename
                    if not p.resolve().is_relative_to((raw / folder).resolve()):
                        raise ValueError("archive path")
                    buf = z.read(m)
                    files.append(
                        [
                            folder + "/" + m.filename,
                            len(buf),
                            hashlib.sha256(buf).hexdigest(),
                        ]
                    )
                    p.parent.mkdir(parents=True, exist_ok=True)
                    p.write_bytes(buf)
    pd.DataFrame(files, columns=["path", "bytes", "sha256"]).to_csv(
        "data_manifest/sha256.csv", index=False
    )
    inp = (raw / "g/sewer model/model.inp").read_text()
    z, w = (
        2.1
        * np.array(
            [l.split()[-2:] for l in inp.splitlines() if l.startswith("SHP_66 ")], float
        ).T
    )
    profile = (
        z,
        w,
        cumulative_trapezoid(w, z, initial=0),
        np.r_[0, np.cumsum(np.hypot(np.diff(w), 2 * np.diff(z)))],
    )


def read_any(p: Path):
    """Optional reader for extra standalone data. Hydraulic mappings require units."""
    import scipy.io

    s = p.suffix.lower()
    if s == ".mat":
        return scipy.io.loadmat(p)
    if s in [".h5", ".hdf5"]:
        import h5py

        return h5py.File(p, "r")
    if s == ".xlsx":
        return pd.read_excel(p, sheet_name=None)
    if s == ".parquet":
        return pd.read_parquet(p)
    if s == ".json":
        import json

        return json.loads(p.read_text())
    if s == ".csv":
        return pd.read_csv(p, sep=None, engine="python")
    return p.read_text()


def circle(h: np.ndarray, d: float = 1.0) -> tuple:
    """Stable segment geometry. At endpoints derivatives may be undefined."""
    h = np.asarray(h, float)
    if d <= 0 or np.any((h < 0) | (h > d)):
        raise ValueError("outside section")
    t = 4 * np.arcsin(np.sqrt(h / d))
    p = t * d / 2
    a = (
        d
        * d
        / 8
        * np.where(
            t < 0.03,
            t**3 * (1 / 6 - t**2 / 120 + t**4 / 5040 - t**6 / 362880),
            t - np.sin(t),
        )
    )
    T = 2 * np.sqrt(h * (d - h))
    with np.errstate(all="ignore"):
        r = np.where(p > 0, a / p, 0)
        dr = np.where(h == 0, 2 / 3, (T - r * 2 * d / T) / p)
        return a, r, T, p, dr, np.where(h == 0, 0, a / T)


def geo(h: np.ndarray, k: str) -> tuple:
    """Evaluate A,R,T in SI units using exact linear-width integration."""
    if k == "E":
        return circle(h)[:3]
    z, w, a, p = profile
    if np.any((h < 0) | (h > z[-1])):
        raise ValueError("outside SHP_66")
    i = np.searchsorted(z, h).clip(1, len(z) - 1) - 1
    T = np.interp(h, z, w)
    A = a[i] + (h - z[i]) * (w[i] + T) / 2
    return A, A / np.maximum(np.interp(h, z, p), 1e-30), T


def audit() -> None:
    """Inspect native records before timestamp selection."""
    rows = []
    for f in sorted(
        list((raw / "e/data").glob("*.csv"))
        + list((raw / "g/hydraulic data").glob("*"))
        + list((raw / "g/precipitation data").glob("*"))
    ):
        big = f.name.startswith("nivus")
        x = pd.read_csv(f, sep=";" if big else ",", usecols=range(4) if big else None)
        t = pd.to_datetime(x.Timestamp if "Timestamp" in x else x.iloc[:, 0])
        for c in x.select_dtypes("number"):
            rows.append(
                [
                    f.name,
                    len(x),
                    str(t.min()),
                    str(t.max()),
                    t.duplicated().sum(),
                    t.diff().dt.total_seconds().mode()[0],
                    c,
                    x[c].isna().mean(),
                    (x[c] == 0).sum(),
                    x[c].min(),
                    x[c].max(),
                ]
            )
    pd.DataFrame(
        rows,
        columns="file n first last dup modal_s column missing_fraction zeros min max".split(),
    ).to_csv("data_manifest/audit.csv", index=False)


def series(k: str) -> pd.DataFrame:
    """Use raw depths for inputs, never condition history on label availability."""
    if k == "E":
        e = raw / "e/data"
        d = pd.read_csv(
            next(e.glob("nivus*04*.csv")),
            sep=";",
            usecols=range(4),
            index_col=0,
            parse_dates=True,
        )
        d.columns = ["h", "vr", "qr"]
        c = pd.read_csv(next(e.glob("000C*")), index_col="Timestamp", parse_dates=True)
        d[["v", "q"]] = c.iloc[:, [2, 3]].reindex(d.index).values
        assert np.allclose(d.dropna().v, d.dropna().vr)
        d.index.name = "time"
    else:
        f = raw / "g/hydraulic data"
        d = pd.read_csv(f / "inflow-analogue.csv", parse_dates=True, index_col=0)
        d.columns = ["q", "v", "h"]
        for nm, col in [("chamber", "c"), ("overflow", "o")]:
            d[col] = pd.read_csv(
                f / (nm + ".csv"), parse_dates=True, index_col=0
            ).water_level
        d.index = d.index.tz_localize(None)
    step = 1 if k == "E" else 3
    a = d.reindex(
        pd.date_range(
            d.index.min().ceil(str(step) + "min"),
            d.index.max().floor(str(step) + "min"),
            freq=str(step) + "min",
        )
    )
    a.loc[~a.h.between(0.001, D[k] - 0.001), "h"] = np.nan
    return a
