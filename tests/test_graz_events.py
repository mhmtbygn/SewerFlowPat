import csv
import contextlib
import gzip
import io
import sqlite3
import tempfile
from pathlib import Path
import numpy as np
import pandas as pd
from analysis.check_spill import direct
from analysis.export_uwo_subset import main as subset
from analysis.graz_rain_replay import merged_windows, rank_radius
from analysis.spill_load import assess, groups


def test_spill_mass_unit_and_missing_chemistry():
    # Two minutes at 5 L/s and 100 mg/L carry 0.060 kg in 0.6 m³.
    clock=pd.date_range("2009-01-01",periods=5,freq="min",tz="UTC")
    inlet=pd.DataFrame(dict(h=1.,q=5.,h_out=.2,local=[100.,100.,100.,np.nan,100.],
                            factory=110.),index=clock)
    event=assess(inlet,.9).iloc[0]
    assert np.isclose(event.cod_local_kg,.06) and np.isclose(event.matched_m3,.6)
    assert np.isclose(event.concentration_volume_support,.5) and not event.eligible
    w=inlet.rename(columns={"h":"head_m","q":"flow","h_out":"sensor_depth","local":"cod"})
    np.testing.assert_allclose(direct(w,.90),[.6,.06])


def test_observed_dry_shoulders_and_time_gap():
    n=601; t=np.arange(n)*180; valid=np.ones(n,bool)
    active=np.zeros(n,bool);active[200:204]=True
    assert list(groups(t,valid,active))==[(200,203,True,True)]
    valid[174]=False
    assert list(groups(t,valid,active))==[(200,203,False,True)]


def test_no_cross_crest_interpolation():
    t=pd.date_range("2009-01-01",periods=4,freq="min",tz="UTC")
    data=pd.DataFrame(dict(h=[.9,1.1,1.2,.9],q=10.,h_out=.2,local=100.,factory=100.),index=t)
    row=assess(data,.9).iloc[0]
    assert row.matched_pairs==1 and np.isclose(row.cod_local_kg,.06)


def test_event_rank_small_sample():
    assert np.isinf(rank_radius(np.arange(8)))
    assert rank_radius(np.arange(1,10))==9


def test_merge_fixed_clock_and_recession():
    src=pd.DataFrame(dict(start=["2011-06-01 01:00+01:00","2011-06-01 07:30+01:00"],
                          end=["2011-06-01 02:00+01:00","2011-06-01 09:00+01:00"]))
    assert merged_windows(src)==[(pd.Timestamp("2011-06-01 01:00"),pd.Timestamp("2011-06-01 15:00"),2)]


def test_small_readonly_uwo_export():
    with tempfile.TemporaryDirectory() as tmp:
        src=Path(tmp)/"uwo.sqlite"; dst=Path(tmp)/"subset.csv.gz"
        with sqlite3.connect(src) as db:
            db.executescript("""
                CREATE TABLE source(source_id INTEGER, name TEXT);
                CREATE TABLE variable(variable_id INTEGER, name TEXT, unit TEXT);
                CREATE TABLE signal(timestamp TEXT, value REAL, site_id INTEGER, source_id INTEGER, variable_id INTEGER);
                INSERT INTO source VALUES(5,'bl_ceb60_138a_venturi'),(8,'other');
                INSERT INTO variable VALUES(3,'water_level','mm');
                INSERT INTO signal VALUES('2019-04-01',123,8,5,3),('2019-04-01',444,9,8,3);
            """)
        with contextlib.redirect_stdout(io.StringIO()):
            subset(src,dst)
        with gzip.open(dst,"rt") as f:
            rows=list(csv.DictReader(f))
        assert len(rows)==1 and rows[0]["unit"]=="mm" and rows[0]["value"]=="123.0"
