"""Record-level decomposition of the deployed adaptive estimate at Graz.

For three scored records of blocks where the state gate was deployed, the script lists the Manning
anchor, the five bounded expert corrections g_j, the gate weights w_j of the record's cell, the local
offset b, the combined log correction b + sum_j w_j g_j, the velocity estimate, the area factor kappa(h),
the analogue output limit and the discharge estimate. Records are chosen by fixed rules:
  dry weather    : no rain in the preceding hour, depth inside the refit range, record closest to the
                   median depth of such records in the last scored block;
  storm peak     : the record with the largest recorded discharge in the gate-deployed blocks;
  outside range  : in the first gate-deployed block, the record above the refit depth range whose depth
                   is closest to the median depth of such records.
"""
from pathlib import Path
import numpy as np, pandas as pd
import sys; sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.adaptive import CLIP

ROOT = Path(__file__).resolve().parents[1]
P = pd.read_csv(ROOT / "results/adaptive/predictions.csv.gz", parse_dates=["time"])
EXP = ["Geometry only", "Selected motifs", "All motifs", "Refit geometry", "Refit motifs"]
QMAX = 2500.0
g = P[(P.site == "G") & (P.deployed == "State gate")].copy()
rain = g.regime >= 3
dry = g[(~rain) & g.refit_inside & (g.fold == g.fold.max())]
pick = {
    "dry weather": dry.index[np.argmin(np.abs(dry.h - dry.h.median()))],
    "storm peak": g.q.idxmax(),
    "outside refit depth range": None,
}
up = g[(~g.refit_inside) & (g.fold == g.fold.min()) & (g.h > g[g.refit_inside & (g.fold == g.fold.min())].h.max())]
pick["outside refit depth range"] = up.index[np.argmin(np.abs(up.h - up.h.median()))]
rows = []
for name, i in pick.items():
    r = P.loc[i]
    anchor = r["v_Calibrated Manning"]
    comb = r.gate_offset + sum(r["w_" + e] * r["g_" + e] for e in EXP)
    v_hat = anchor * np.exp(np.clip(comb, -CLIP, CLIP))
    q_raw = 1000 * r.kappa * r.A * v_hat
    rec = dict(example=name, time=str(r.time), fold=int(r.fold), depth_m=r.h, rain_cell=bool(r.regime >= 3),
               inside_refit_range=bool(r.refit_inside), gate_cell=int(r.gate_cell), anchor_v=anchor)
    for e in EXP:
        rec["g_" + e], rec["w_" + e] = r["g_" + e], r["w_" + e]
    rec.update(offset=r.gate_offset, log_correction=comb, v_hat=v_hat, v_reported=r["v_Adaptive"], v_obs=r.v,
               area_m2=r.A, kappa=r.kappa, q_before_limit=q_raw, q_hat=min(q_raw, QMAX),
               q_reported=r["qc_Adaptive"], q_obs=r.q)
    rows.append(rec)
out = pd.DataFrame(rows)
assert np.allclose(out.v_hat, out.v_reported, rtol=1e-6) and np.allclose(out.q_hat, out.q_reported, rtol=1e-6)
(ROOT / "results/analysis").mkdir(parents=True, exist_ok=True)
out.to_csv(ROOT / "results/analysis/xai_adaptive_examples.csv", index=False)
print(out.T.to_string())
