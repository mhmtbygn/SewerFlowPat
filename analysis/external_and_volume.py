"""Reproduce the Québec steady-condition assessment and the Graz volume audit.

Run from any directory with the package's dependencies. No external data request,
random split, model fitting on test cases, or interpolation is needed.
"""
import os
import pickle
import sys
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "2")
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from sewerflowpat_general import Section
from analysis.field_diagnostics import load

SOURCE = ROOT / "external_quebec"
OUT = ROOT / "results" / "quebec"
DIAMETER = 1.059


def models_for_depth(depth):
    section = Section(diameter=DIAMETER)
    area, radius, width = section.props(depth)
    features = pd.DataFrame(dict(h_D=depth / DIAMETER, R_D=radius / DIAMETER,
                                 T_D=width / DIAMETER, break_max_15=0., break_std_60=0.))
    with (ROOT / "results" / "omega_model_E.pkl").open("rb") as handle:
        frozen = pickle.load(handle)["model"]
    if set(frozen.cols) != set(features):
        raise ValueError("Stored Dübendorf feature definitions differ")
    correction = frozen.correction(features)
    shape = 1000 * area * radius**(2/3)
    return {"Manning": shape, "Frozen": shape * np.exp(correction)}, correction


def evaluate(frame, shapes, train, test, label):
    if (train & test).any() or not train.any() or not test.any():
        raise ValueError("Invalid calibration and evaluation groups")
    target = frame.reference_Q_Ls.to_numpy()
    rows, predictions = [], []
    for name, values in shapes.items():
        x, y = values[train], target[train]
        scale = np.dot(x, y) / np.dot(x, x)
        assert scale > 0
        predicted = scale * values[test]
        errors = predicted - target[test]
        rows.append(dict(analysis=label, model=name, held_setpoints="|".join(map(str,sorted(frame.loc[test,"nominal_Ls"].unique()))),
                         n_train=int(train.sum()), n_test=int(test.sum()), scale=scale,
                         q_min=target[test].min(), q_max=target[test].max(),
                         rmse=np.sqrt(np.mean(errors**2)), mae=np.mean(abs(errors)), bias=np.mean(errors)))
        for ident, truth, estimate in zip(frame.loc[test, "id"],target[test],predicted):
            predictions.append(dict(analysis=label,model=name,id=ident,reference_Ls=truth,estimate_Ls=estimate))
    return rows, predictions


def quebec():
    inventory = pd.read_csv(SOURCE / "quebec_plateaus.csv")
    assert inventory.id.is_unique and len(inventory) == 45
    a = inventory.loc[inventory.status.eq("eligible")].reset_index(drop=True).copy()
    assert (a.flow_start.map(clock) == a.level_start.map(clock)).all()
    assert (a.flow_end.map(clock) == a.level_end.map(clock)).all()
    a["depth_m"] = (a.reference_level_mm - a.reference_minus_ADS_mm) / 1000
    assert a.depth_m.between(0, DIAMETER, inclusive="neither").all()
    shapes, a["log_correction"] = models_for_depth(a.depth_m.to_numpy())
    setpoints = list(dict.fromkeys(a.nominal_Ls))
    held = a.nominal_Ls.isin(setpoints[2::3]).to_numpy()
    a["allocation"] = np.where(held, "evaluation", "calibration")
    a.to_csv(OUT / "quebec_eligible.csv",index=False)
    scores, pred = evaluate(a, shapes, ~held, held, "primary")
    sensitivities = [("fit_free_only", (~held)&a.gate.eq("none").to_numpy(), held)]
    for setpoint in setpoints:
        test = a.nominal_Ls.eq(setpoint).to_numpy()
        sensitivities.append(("hold_"+str(setpoint), ~test, test))
    for label, train, test in sensitivities:
        sc, pr = evaluate(a,shapes,train,test,label)
        scores.extend(sc)
        pred.extend(pr)
    pd.DataFrame(scores).to_csv(OUT / "quebec_scores.csv",index=False)
    pd.DataFrame(pred).to_csv(OUT / "quebec_predictions.csv",index=False)
    b = a[a.replicate.str.startswith("B")]
    b.groupby("step",as_index=False).agg(gate=("gate","first"),n=("id","size"),
            mean_depth_m=("depth_m","mean"),mean_q_Ls=("reference_Q_Ls","mean")).to_csv(
                OUT / "quebec_backwater.csv",index=False)


def clock(value):
    h,m = map(int,value.split(":"))
    return 60*h+m


def graz():
    a = load("G")
    peaks = pd.read_csv(ROOT / "results/storms/storm_events_G.csv",parse_dates=["peak"]).peak.sort_values()
    assert len(peaks) == 10 and peaks.diff().dropna().min() > pd.Timedelta("14h")
    rows = []
    for peak in peaks:
        w = a.loc[peak-pd.Timedelta("6h"):peak+pd.Timedelta("8h")]
        consecutive = np.diff(w.index) == pd.Timedelta("3min").to_timedelta64()
        q = w.q.to_numpy()
        series = np.column_stack([q, w.A * w.v * 1000, w.q_OmegaXAI])
        assert np.isfinite(series).all()
        for label, cap in [("all",np.inf),("below_2450",2450),("below_2000",2000)]:
            mask = consecutive & (q[1:]<cap) & (q[:-1]<cap)
            volumes = .09*(series[:-1]+series[1:])[mask].sum(axis=0)
            logged, measured, predicted = volumes
            rows.append(dict(peak=peak,subset=label,intervals=int(mask.sum()),
                             logged_m3=logged,Av_measured_m3=measured,Av_predicted_m3=predicted,
                             closure_m3=measured-logged,velocity_m3=predicted-measured,
                             total_error_m3=predicted-logged))
    events = pd.DataFrame(rows)
    events.to_csv(OUT / "graz_event_components.csv",index=False)
    sums = events.drop(columns="peak").groupby("subset",sort=False).sum()
    for key in ["closure","velocity","total_error"]:
        sums[key+"_pct"] = 100*sums[key+"_m3"]/sums.logged_m3
    sums["retained_pct"] = 100*sums.intervals/sums.loc["all","intervals"]
    np.testing.assert_allclose(sums.total_error_m3,sums.closure_m3+sums.velocity_m3,atol=1.e-8)
    sums.to_csv(OUT / "graz_volume_summary.csv")


if __name__ == "__main__":
    OUT.mkdir(parents=True,exist_ok=True)
    quebec()
    graz()
