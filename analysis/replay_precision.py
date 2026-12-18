"""Enumerate tree decisions possible inside seven-digit input rounding cells.

Only the nine large archived Graz replay residuals are examined. The intervals
are separate by feature and do not enforce hydraulic or temporal dependence.
The calculation establishes numerical compatibility, not the original inputs.
"""
import os
import pickle
import sys
from itertools import product
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS","2")
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
RESULTS = ROOT/"results"


def choices(value, thresholds):
    if not np.isfinite(value):
        if np.isnan(value):
            return [value]
        raise ValueError("Infinite feature")
    if value == 0:
        return [value]
    # The interval below is an outer bound even at a power of ten. Keep only
    # witnesses whose actual %.7g serialization matches the archived value.
    step = 10.**(np.floor(np.log10(abs(value)))-6)
    low,high = value-.5*step, value+.5*step
    cuts = np.unique(thresholds[(thresholds>=low)&(thresholds<=high)])
    trial = [value]
    # Include both sides of every threshold. Midpoints provide interior
    # representatives. At powers of ten the two adjacent decimal grids differ.
    for cut in cuts:
        trial.extend([cut,np.nextafter(cut,-np.inf),np.nextafter(cut,np.inf)])
    edges = np.r_[low,cuts,high]
    trial.extend((edges[:-1]+edges[1:])/2)
    representatives = {}
    for x in trial:
        if "%.7g" % x == "%.7g" % value:
            representatives.setdefault(np.searchsorted(cuts,x,side="left"),float(x))
    return list(representatives.values())


def run():
    a = pd.read_csv(RESULTS/"omega_predictions_G.csv.gz",index_col=0)
    replay = pd.read_csv(RESULTS/"block_audit/local_xai_G.csv.gz",index_col=0)
    pd.testing.assert_index_equal(a.index,replay.index)
    rows = replay[(replay.v_reconstructed-replay.v_archived).abs()>.1]
    assert len(rows)==9
    with (RESULTS/"omega_model_G.pkl").open("rb") as f:
        model=pickle.load(f)["model"]
    trees=model.model._predictors
    if getattr(model,"_best_stage",None):
        trees=trees[:model._best_stage]
    nodes=np.concatenate([stage[0].nodes for stage in trees])
    branches=nodes[nodes["is_leaf"]==0]
    assert not branches["is_categorical"].any()
    thresholds=[branches["num_threshold"][branches["feature_idx"]==i] for i in range(len(model.cols))]
    outcomes, witnesses=[],[]
    for timestamp,row in rows.iterrows():
        original=a.loc[timestamp]
        center=np.array([original["f_"+name] for name in model.cols],float)
        grids=[choices(value,t) for value,t in zip(center,thresholds)]
        cases=pd.DataFrame(product(*grids),columns=model.cols)
        estimates=model.correction(cases)
        recomputed = model.correction(pd.DataFrame([center],columns=model.cols))[0]
        assert np.isclose(recomputed,row.log_correction,rtol=0,atol=1e-10)
        archived=original.g
        best=int(np.argmin(abs(estimates-archived)))
        # Target is the logged correction printed with the same seven digits.
        feasible=("%.7g"%estimates[best])==("%.7g"%archived)
        outcomes.append(dict(time=timestamp,archived_v=original.v_OmegaXAI,replayed_v=row.v_reconstructed,
                abs_v_difference=abs(row.v_reconstructed-original.v_OmegaXAI),archived_g=archived,
                replayed_g=recomputed,compatible=feasible,closest_g=estimates[best],
                minimum_g=min(estimates),maximum_g=max(estimates),closest_abs_g_error=abs(estimates[best]-archived),
                combinations=len(cases),ambiguous_inputs="|".join(c for c,g in zip(model.cols,grids) if len(g)>1)))
        witness=cases.iloc[best].to_dict()
        assert all("%.7g"%witness[col]=="%.7g"%val for col,val in zip(model.cols,center))
        witnesses.append(dict(time=timestamp,**witness))
    out=RESULTS/"quebec"
    out.mkdir(parents=True,exist_ok=True)
    pd.DataFrame(outcomes).to_csv(out/"graz_precision.csv",index=False)
    pd.DataFrame(witnesses).to_csv(out/"graz_precision_witnesses.csv",index=False,float_format="%.17g")
    return pd.DataFrame(outcomes)


if __name__=="__main__":
    result=run()
    print(result[["time","compatible","combinations","closest_abs_g_error","ambiguous_inputs"]].to_string(index=False))
