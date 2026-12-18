"""Reconstruct fixed Graz predictions from the source archive and assess published rain windows.

The inlet instrument's fixed UTC+01:00 clock is retained. The target is its logged flow.
Run from any location with the Python versions documented in the accompanying README.
"""
import argparse
import hashlib
import json
import math
import pickle
import sys
import tempfile
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src import data, omega_causal as omega

OUT = ROOT / "results/graz_events"
CUTS = ["2010-03-01", "2010-09-01", "2011-01-01"]
STEP = pd.Timedelta(minutes=3)
METHODS = ["Manning", "Geometry", "Selected"]


def rank_radius(scores):
    scores = np.asarray(scores, dtype=float)
    if not np.isfinite(scores).all():
        raise ValueError("Nonfinite calibration score")
    rank = math.ceil(0.90 * (len(scores) + 1))
    return float(np.partition(scores, rank - 1)[rank - 1]) if rank <= len(scores) else math.inf


def merged_windows(source):
    starts = pd.to_datetime(source.start, utc=True).dt.tz_convert("Etc/GMT-1").dt.tz_localize(None)
    ends = pd.to_datetime(source.end, utc=True).dt.tz_convert("Etc/GMT-1").dt.tz_localize(None)
    merged = []
    for a, b in sorted(zip(starts, ends + pd.Timedelta(hours=6))):
        if b < a:
            raise ValueError("Invalid rain window")
        if merged and a <= merged[-1][1]:
            prev, latest, n = merged[-1]
            merged[-1] = (prev, max(b, latest), n + 1)
        else:
            merged.append((a, b, 1))
    return merged


def evaluate_windows(windows, frames, bounds):
    audit, scores, residuals, test_windows = [], [], [], []
    for a, b, n in windows:
        if b < bounds["calibration"][0] or a > bounds["test"][1]:
            continue
        containing = [s for s, (l, r) in bounds.items() if a >= l and b <= r]
        row = dict(start_fixed_CET=a, end_fixed_CET=b, source_windows=n, partition="boundary",
                   expected_intervals=0, matched_intervals=0, support=np.nan, eligible=False)
        audit.append(row)
        if not containing:
            row["reason"] = "boundary"
            continue
        name = containing[0]
        first, last = a.ceil("3min"), b.floor("3min")
        row.update(partition=name, expected_intervals=int((last-first)/STEP))
        s = frames[name].loc[first:last].dropna()
        ii = np.diff(s.index.as_unit("s").asi8) == 180
        count = int(ii.sum())
        row.update(matched_intervals=count, support=count/max(1, row["expected_intervals"]))
        if len(s) < 2 or s.index[0] != first or s.index[-1] != last:
            row["reason"] = "missing endpoint"
            continue
        if row["support"] < .90:
            row["reason"] = "interval coverage below 90%"
            continue
        row.update(eligible=True, reason="eligible")
        errs = (s.Selected - s.q).abs()
        if name == "calibration":
            residuals.append(float(errs.max()))
            continue
        test_windows.append(s)
        def volume(series):
            rates = series.to_numpy()
            return float(((rates[:-1]+rates[1:])[ii]*.09).sum())
        refvol = volume(s.q)
        base = dict(start_fixed_CET=a, end_fixed_CET=b, matched_intervals=count,
                    support=row["support"], recorded_volume_m3=refvol, recorded_peak_Ls=s.q.max())
        # A published rain onset is common to all three models; no separate response-onset
        # threshold is assumed. Peak delay is relative to the first recorded maximum.
        for method in METHODS:
            v = volume(s[method])
            tq = s.q.idxmax()
            tp = s[method].idxmax()
            scores.append(dict(**base, method=method, estimated_volume_m3=v,
                volume_error_m3=v-refvol, volume_error_pct=100*(v/refvol-1),
                estimated_peak_Ls=s[method].max(), peak_error_Ls=s[method].max()-s.q.max(),
                peak_error_pct=100*(s[method].max()/s.q.max()-1),
                recorded_peak_time=tq, estimated_peak_time=tp,
                recorded_onset_to_peak_min=(tq-a).total_seconds()/60,
                estimated_onset_to_peak_min=(tp-a).total_seconds()/60,
                peak_delay_min=(tp-tq).total_seconds()/60))
    return pd.DataFrame(audit), pd.DataFrame(scores), residuals, test_windows


def band_summary(label, cal_count, test, windows, radius=None):
    def bounds(s):
        if radius is None:
            return s.archive_low, s.archive_high
        return (s.Selected-radius).clip(lower=0), s.Selected+radius
    lo, hi = bounds(test)
    def simultaneous(s):
        l, u = bounds(s)
        return s.q.between(l, u).all()
    return dict(interval=label, calibration_count=cal_count, half_width_Ls=radius,
                n_points=len(test), point_coverage=test.q.between(lo,hi).mean(),
                mean_point_width_Ls=(hi-lo).mean(), n_events=len(windows),
                covered_events=sum(simultaneous(s) for s in windows))


def main(path):
    OUT.mkdir(exist_ok=True, parents=True)
    with path.open("rb") as fh:
        if hashlib.file_digest(fh, "md5").hexdigest() != "307525c96633e977e144357e014acfc8":
            raise ValueError("Graz source edition mismatch")
    with tempfile.TemporaryDirectory() as tmp, zipfile.ZipFile(path) as z:
        data.raw = Path(tmp)
        members = ["hydraulic data/"+s+".csv" for s in ["inflow-analogue","chamber","overflow"]]
        members += ["precipitation data/"+s+".csv" for s in ["0033900601","0033901401","0033901601"]]
        for name in members:
            dest = data.raw/"g"/name
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_bytes(z.read(name))
        with np.load(ROOT/"data_manifest/SHP_66.npz") as shape:
            data.profile = tuple(shape[k] for k in ("z","w","a","p"))
        x, ids, rows = omega.partitions("G", {"cuts":{"G":CUTS}})
        features, _ = omega.motif_table(x, "G")
        with z.open("evaluations/precipitation_events.csv") as f:
            source = pd.read_csv(f)
    with (ROOT/"results/omega_model_G.pkl").open("rb") as f:
        model = pickle.load(f)["model"]
    archived = pd.read_csv(ROOT/"results/omega_predictions_G.csv.gz", index_col=0, parse_dates=True)
    anchor = pd.read_csv(ROOT/"results/predictions_G.csv.gz", usecols=["Unnamed: 0","q_CalM"], index_col=0, parse_dates=True)
    frames = {}
    for name, part in [("calibration",2), ("test",3)]:
        idx = rows[part]
        fi = features.loc[idx]
        area = data.geo(x.h.loc[idx].to_numpy(), "G")[0]
        vp = model.predict(fi)
        frames[name] = pd.DataFrame(dict(q=x.q.loc[idx], Selected=vp*area*1000), index=idx)
        if name == "test":
            assert idx.equals(archived.index) and idx.equals(anchor.index)
            er = np.abs(vp - archived.v_OmegaXAI)
            rep = pd.read_csv(ROOT/"results/quebec/graz_precision.csv", index_col="time", parse_dates=True)
            grp = pd.DataFrame(dict(raw_input_velocity=vp, raw_input_log=model.correction(fi),
                                    abs_difference=er), index=idx)
            rep.join(grp).to_csv(OUT/"graz_precision_nine.csv")
            # Test all records, including those outside the historical nine.
            meta = dict(n=len(idx), rmse_m_s=float(np.sqrt(np.mean(er**2))),
                        max_error_m_s=float(er.max()), greater_0p10=int((er>.1).sum()),
                        greater_0p0001=int((er>.0001).sum()),
                        max_error_prior_nine_m_s=float(grp.abs_difference.loc[rep.index].max()))
            (OUT/"graz_precision_summary.json").write_text(json.dumps(meta,indent=2)+"\n")
            fr = frames[name]
            fr["Manning"] = anchor.q_CalM
            fr["Geometry"] = archived.v_OmegaGeometryOnly * archived.A * 1000
            fr["archive_low"] = archived.v_lo*archived.A*1000
            fr["archive_high"] = archived.v_hi*archived.A*1000
    bounds = {"calibration":(pd.Timestamp(CUTS[1]), pd.Timestamp(CUTS[2])-pd.Timedelta(seconds=1)),
              "test":(pd.Timestamp(CUTS[2]),x.index.max())}
    audit, scores, maxres, events = evaluate_windows(merged_windows(source), frames, bounds)
    audit.to_csv(OUT/"graz_rain_eligibility.csv",index=False)
    scores.to_csv(OUT/"graz_rain_event_scores.csv",index=False)
    ar = []
    for name, g in scores.groupby("method", sort=False):
        ar.append(dict(method=name,n=len(g),median_signed_volume_pct=g.volume_error_pct.median(),
                       median_abs_volume_pct=g.volume_error_pct.abs().median(),
                       median_abs_peak_pct=g.peak_error_pct.abs().median(),
                       median_abs_timing_min=g.peak_delay_min.abs().median(),
                       median_signed_timing_min=g.peak_delay_min.median()))
    table = pd.DataFrame(ar)
    table.to_csv(OUT/"graz_rain_summary.csv",index=False)
    cal, test = frames["calibration"], frames["test"]
    pt = rank_radius((cal.Selected-cal.q).abs())
    ev = rank_radius(maxres)
    bands = pd.DataFrame([band_summary("archived velocity-derived",len(cal),test,events),
                          band_summary("direct point Q",len(cal),test,events,pt),
                          band_summary("direct event maximum Q",len(maxres),test,events,ev)])
    bands.to_csv(OUT/"graz_Q_bands.csv",index=False)
    print(meta, "\n",table.to_string(index=False),"\n",bands.to_string(index=False))
    print(audit.groupby(["partition","reason"]).size().to_string())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("graz_zip", type=Path)
    main(parser.parse_args().graz_zip)
