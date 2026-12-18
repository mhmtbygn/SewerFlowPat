"""Estimate sewer velocity and discharge from a level record with a stored SewerFlowPat-Omega XAI model.

Usage
-----
    python predict.py --site G --input my_levels.csv --output estimates.csv

The input CSV needs a time column and a depth column `h` in metres on a regular grid (1 min for the
Dübendorf model, 3 min for the Graz model). The Graz model also uses the chamber level `c` and the
overflow level `o`; optional rain_60 is the preceding hour in mm. The output holds, for every record, the velocity (m/s), the
discharge (L/s), the 90 % interval and the active HydroDNA codons of depth and storage.

The stored models are site-specific. For another gauge, refit with `python sewerflowpat_general.py fit` on its data
(section geometry, slope and roughness in src/data.py) before trusting the numbers.
"""
from __future__ import annotations

import argparse
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from src import data as d  # noqa: E402
from src import omega_field as o  # noqa: E402
from src.local_xai import explain
from src.flowcert import calibrate, interval


def load_geometry() -> None:
    """Load the Graz section profile shipped with the package (no raw archive needed)."""
    z = np.load(ROOT / "data_manifest" / "SHP_66.npz")
    keys = list(z.keys())
    d.profile = tuple(z[k] for k in keys[:4])
    d.raw = ROOT / "cache"


def stream_labels(h, mass, lag):
    """Expanding scales for new streams. Historical atlas scales are retrospective."""
    labels=[]
    for values,letter in ((h,"H"),(mass,"M")):
        x=pd.Series(np.asarray(values,float))
        dx=x.diff(lag)
        scale=dx.abs().where(dx.abs()>0).expanding(min_periods=1).median().clip(lower=1e-9)
        # Both increments use the same scale, available by the current time.
        a=(dx/scale).to_numpy()
        b=(dx.shift(lag)/scale).to_numpy()
        ramp=lambda z: np.clip((z-1)/3,0,1)
        P,N,p,n=ramp(a),ramp(-a),ramp(b),ramp(-b)
        mu=np.nan_to_num(np.stack([P*p,N*n,p*N,n*P,np.clip((np.abs(a)-5)/4,0,1)],axis=-1))
        history=x.rolling(2*lag+1).count().eq(2*lag+1).to_numpy()
        labels.append(np.where(history & (mu.max(1)>=0.5),letter+np.array(list("UDPVB"))[mu.argmax(1)],""))
    return labels


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--site", choices=["E", "G"], required=True, help="E = Dübendorf model, G = Graz model")
    ap.add_argument("--input", required=True, help="CSV with columns time, h (m) [, c, o for Graz]")
    ap.add_argument("--output", default="estimates.csv")
    ap.add_argument("--explain", action="store_true", help="Exact grouped log-correction attributions using the first valid input row as reference")
    ap.add_argument("--calibration", help="Earlier paired CSV: time, v, q, v_hat, q_hat; all times must precede prediction")
    a = ap.parse_args()
    load_geometry()
    x = pd.read_csv(a.input, index_col=0, parse_dates=True).sort_index()
    if "h" not in x:
        raise SystemExit("input needs a depth column named h (metres)")
    step = "1min" if a.site == "E" else "3min"
    if x.empty or not isinstance(x.index,pd.DatetimeIndex) or x.index.has_duplicates or x.index.hasnans:
        raise ValueError("unique time and at least one depth record required")
    if not x.index.equals(x.index.floor(step)):
        raise ValueError(f"align timestamps on the {step} grid before prediction")
    x = x.reindex(pd.date_range(x.index.min().ceil(step), x.index.max().floor(step), freq=step))
    for col in ("c", "o"):
        if col not in x:
            x[col] = np.nan
    bad = x.h.notna() & ~x.h.between(0.001, d.D[a.site] - 0.001)
    if bad.any():
        print(f"{bad.sum()} records outside the free-surface range were set to missing")
    x.loc[bad, "h"] = np.nan
    pack = pickle.load(open(ROOT / "results" / f"omega_model_{a.site}.pkl", "rb"))
    model = pack["model"]
    F, fam = o.motif_table(x, a.site)
    if a.site=="G" and "rain_60" in x:
        if (x.rain_60.dropna()<0).any():
            raise ValueError("rain_60 must be nonnegative")
        F["rain_60"]=x.rain_60
    ok = F["h_D"].notna().values & x.h.notna().values
    out = pd.DataFrame(index=x.index)
    out["h_m"] = x.h
    v = np.full(len(x), np.nan)
    if ok.any():
        v[ok] = model.predict(F[ok])
    A = np.full(len(x), np.nan)
    A[ok] = d.geo(x.h.values[ok], a.site)[0]
    cells = np.full(len(x), -1)
    cells[ok] = o.regime(F[ok], a.site, pack["threshold"])
    q = np.full(len(x), pack["q_global"])
    for c in pack["q_cells"]:
        q[cells == c["cell"]] = c["q"]
    out["interval_source"]=np.where(ok,pack.get("rank_rule","archived"),"unavailable")
    if a.site=="G":
        # A missing rain gauge is not evidence for a dry hour.
        missing_rain=ok & F["rain_60"].isna().to_numpy()
        q[missing_rain]=pack["q_global"]
        out.loc[missing_rain,"interval_source"]="pooled_missing_rain"
        out["secondary_level_missing"]=F[["chamber_D","overflow_level"]].isna().any(axis=1)
    out["velocity_m_s"] = v
    out["velocity_low_m_s"] = v * np.exp(-q)
    out["velocity_high_m_s"] = v * np.exp(q)
    out["discharge_L_s"] = 1000 * A * v
    out["discharge_low_L_s"] = 1000*A*out["velocity_low_m_s"]
    out["discharge_high_L_s"] = 1000*A*out["velocity_high_m_s"]
    if a.calibration:
        cal = pd.read_csv(a.calibration, parse_dates=["time"]).sort_values("time")
        if cal.time.max() >= x.index.min(): raise ValueError("Calibration must precede prediction")
        out.loc[ok,"interval_source"]="earlier_blocks"
        for target, pred, low, high in [("v", v, "velocity_low_m_s", "velocity_high_m_s"), ("q", out["discharge_L_s"], "discharge_low_L_s", "discharge_high_L_s")]:
            cert = calibrate(cal.time, cal[target], cal[target+"_hat"])
            out[low], out[high] = interval(pred, cert)
    if a.explain and ok.any():
        attr = explain(model, F[ok], fam, F.loc[ok, model.cols].iloc[0])
        out = out.join(attr)
    out["anchor_velocity_m_s"] = np.where(ok, model.scale * o.manning(np.nan_to_num(x.h.values, nan=0.1), a.site)[3], np.nan)
    out["depth_codon"],out["storage_codon"] = stream_labels(x.h,F["mass_15"],5 if a.site=="E" else 2)
    out.index.name = "time"
    out.to_csv(a.output, float_format="%.5f")
    print(f"wrote {a.output}: {ok.sum()} estimates from {len(x)} grid records")


if __name__ == "__main__":
    main()
