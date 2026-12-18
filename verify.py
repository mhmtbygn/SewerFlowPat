"""Recompute test errors, check chronology, validate kernels and compare frozen predictions."""

from pathlib import Path
import numpy as np, pandas as pd, json
from predict_scalar import estimate

R = Path("results")
for k in "EG":
    a = pd.read_csv(R / f"predictions_{k}.csv.gz", index_col=0, parse_dates=True)
    assert a.index.is_unique and a.index.is_monotonic_increasing
    tab = pd.read_csv(R / f"metrics_{k}.csv")
    s = pd.read_csv(R / f"split_{k}.csv")
    assert (s["last"][:-1].values < s["first"][1:].values).all()
    assert len(a) == s.n.iloc[-1]
    n = 0
    for row in tab.query("site==@k").itertuples():
        if row.method.startswith("Levels"):
            continue
        err = a[row.target + "_" + row.method] - a[row.target]
        np.testing.assert_allclose(
            [abs(err).mean(), np.mean(err**2) ** 0.5], [row.MAE, row.RMSE], rtol=1e-6
        )
        n += 1
    for _, row in a.iloc[::2500].iterrows():
        y = estimate(k, row.h)
        np.testing.assert_allclose(
            [y["v_mps"], y["Q_lps"]], [row.v_Omega, row.q_Omega], rtol=1e-7
        )
    assert estimate(k, 0)["Q_lps"] == 0 and estimate(k, 3)["v_mps"] is None
    print(k, len(a), "rows;", n, "MAE and RMSE pairs reproduced")
z = np.load(R / "atlas.npz")
m = z["motifs"]
assert m.shape == (161, 65, 16) and z["routes"].shape == (161, 65, 5, 4)
assert np.isnan(m[:, :, [5, 6]]).all()
for j in set(range(16)) - {5, 6}:
    assert (
        np.isfinite(m[:, :, j]).any()
        and np.nanmin(m[:, :, j]) >= 0
        and np.nanmax(m[:, :, j]) <= 1
    )
p = pd.read_csv(R / "pipe_roots.csv")
counts = p.groupby(["time", "i", "j"]).feasible.sum().value_counts()
assert counts.to_dict() == {1: 395, 2: 50, 0: 8}
for ext in ["png", "pdf"]:
    assert len(list(Path("figures").glob("F*." + ext))) == 15
print(
    "Conditional estimates, candidate counts, atlas ranges and 15 figure pairs verified."
)

# SewerFlowPat-Omega XAI : recompute every reported test error from the stored predictions
for k in "EG":
    a = pd.read_csv(R / f"omega_predictions_{k}.csv.gz", index_col=0, parse_dates=True)
    m = pd.read_csv(R / f"omega_metrics_{k}.csv")
    for row in m[m.target == "v"].itertuples():
        err = a["v_" + row.method] - a.v
        np.testing.assert_allclose([abs(err).mean(), np.mean(err**2) ** 0.5], [row.MAE, row.RMSE], rtol=1e-5)
    r = a.v_OmegaXAI / a.vM
    assert (r <= np.exp(1.2) + 1e-6).all() and (r >= np.exp(-1.2) - 1e-6).all()
    print(k, "motif-correction test errors reproduced and correction bound respected")
