"""Independent endpoint-weight integration of all accepted Graz windows from source CSVs."""
import argparse
import json
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results/graz_events"


def series(z, member, columns):
    with z.open(member) as f:
        df = pd.read_csv(f, usecols=["time", *columns])
    df.index = pd.to_datetime(df.pop("time"), utc=True, format="mixed")
    return df.rename(columns=columns)


def direct(window, crest):
    # Each supported endpoint receives half of each adjacent supported interval in seconds.
    seconds = window.index.to_series().diff().dt.total_seconds().to_numpy()[1:]
    good = (window.head_m.between(0,2.5) & window.head_m.gt(crest)
            & window.sensor_depth.between(0,1.6) & window.flow.ge(0))
    valid = good & window.cod.ge(0) & np.isfinite(window.cod)
    pair = valid.to_numpy()[:-1] & valid.to_numpy()[1:] & (seconds > 0) & (seconds <= 180)
    seconds = np.where(pair, seconds, 0)
    weights = np.pad(seconds, (1,0))/2 + np.pad(seconds, (0,1))/2
    keep = weights > 0
    endpoint_volumes = weights[keep] * window.flow.to_numpy()[keep] / 1000
    kg = np.dot(endpoint_volumes, window.cod.to_numpy()[keep]) / 1000
    return endpoint_volumes.sum(), kg


def main(archive):
    with zipfile.ZipFile(archive) as z:
        discharge = series(z, "hydraulic data/overflow.csv", {"flow_rate":"flow","water_level":"sensor_depth"})
        chamber = series(z, "hydraulic data/chamber.csv", {"water_level":"head_m"})
        cod = series(z, "pollutant data/calibrated.csv", {"COD":"cod"})
    frame = pd.concat([discharge,chamber], axis=1).sort_index().join(cod)
    rows = pd.read_csv(OUT/"graz_spill_events.csv").query("eligible").copy()
    for r in rows.itertuples():
        vol, kg = direct(frame.loc[r.start_utc:r.end_utc], r.crest_m)
        rows.loc[r.Index,["check_m3","check_kg"]] = [vol, kg]
    assert np.allclose(rows.check_m3, rows.matched_m3, rtol=1e-12, atol=1e-8)
    assert np.allclose(rows.check_kg, rows.cod_local_kg, rtol=1e-12, atol=1e-9)
    out = []
    for crest, group in rows.groupby("crest_m"):
        strict = group[group.hydraulic_support >= .90]
        out.append(dict(crest_m=crest, n=len(group), max_abs_difference_kg=float(
            (group.check_kg-group.cod_local_kg).abs().max()), stringent_n=len(strict),
            stringent_local_kg=strict.check_kg.sum(), stringent_m3=strict.check_m3.sum(),
            stringent_factory_common_kg=strict.cod_factory_common_kg.sum()))
    (OUT/"graz_endpoint_check.json").write_text(json.dumps(out, indent=2)+"\n")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("graz_zip",type=Path)
    main(p.parse_args().graz_zip)
