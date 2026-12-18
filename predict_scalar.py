"""Depth-only inference for the two selected local fits. No training archives required."""

from __future__ import annotations
from pathlib import Path
import argparse, json
import numpy as np
from src import data as d


def estimate(site: str, depth_m: float) -> dict:
    """Return the conditional field estimate and a domain flag. No pressurized extension."""
    if site not in d.D:
        raise ValueError("Supported site codes are E and G")
    if not np.isfinite(depth_m) or depth_m < 0:
        raise ValueError("Depth must be finite and nonnegative")
    if depth_m == 0:
        return dict(status="dry", v_mps=None, Q_lps=0.0)
    if depth_m >= d.D[site]:
        return dict(status="full or pressurized", v_mps=None, Q_lps=None)
    root = Path(__file__).resolve().parent
    pars = json.loads((root / "results" / f"params_{site}.json").read_text())
    if pars["mask"] != 0:
        raise RuntimeError("This fit requires history. Use src.models.omega")
    if site == "G":
        with np.load(root / "data_manifest/SHP_66.npz") as f:
            d.profile = tuple(f[name] for name in ["z", "w", "a", "p"])
    A, R, T = d.geo(np.array([depth_m]), site)
    n = d.rough[site] * np.exp(-pars["beta"]["0"][0])
    v = R[0] ** (2 / 3) * np.sqrt(d.slope[site]) / n
    low, high = {"E": (0.147, 0.454), "G": (0.099, 1.687)}[site]
    flag = (
        "conditional on site calibration"
        if low <= depth_m <= high
        else "extrapolation beyond training depths"
    )
    return dict(
        site=site,
        h_m=depth_m,
        status=flag,
        identifiability="Velocity not uniquely identifiable from stage alone",
        A_m2=float(A[0]),
        n_eff=float(n),
        v_mps=float(v),
        Q_lps=float(1000 * A[0] * v),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("site", choices=["E", "G"])
    p.add_argument("h", type=float)
    a = p.parse_args()
    print(json.dumps(estimate(a.site, a.h), indent=2))
