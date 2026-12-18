from pathlib import Path
import hashlib
import numpy as np
import pandas as pd

from analysis.external_and_volume import clock, models_for_depth
from analysis.replay_precision import choices

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT/"results/quebec"


def test_source_inventory_and_group_allocation():
    a=pd.read_csv(ROOT/"external_quebec/quebec_plateaus.csv")
    b=pd.read_csv(OUT/"quebec_eligible.csv")
    assert a.status.value_counts().to_dict()==dict(eligible=33,pooled_surcharge=9,clock_mismatch=3)
    assert set(a.loc[a.status=="clock_mismatch","id"])=={"C1-6","D1-6","D2-6"}
    assert a.loc[a.status=="pooled_surcharge","reference_level_mm"].isna().all()
    assert set(b.id)==set(a.loc[a.status=="eligible","id"])
    assert (b.flow_start.map(clock)==b.level_start.map(clock)).all()
    assert (b.flow_end.map(clock)==b.level_end.map(clock)).all()
    assert b.groupby("nominal_Ls").allocation.nunique().eq(1).all()
    test=b[b.allocation=="evaluation"]
    assert len(test)==9 and set(test.nominal_Ls)=={375}
    assert set(b.loc[b.allocation=="calibration","nominal_Ls"])=={75,750,1300}
    expected=(ROOT/"external_quebec/PROTOCOL.sha256").read_text().split()[0]
    assert hashlib.sha256((ROOT/"external_quebec/PROTOCOL.md").read_bytes()).hexdigest()==expected


def test_reconstruct_primary_reference_and_errors():
    a=pd.read_csv(OUT/"quebec_eligible.csv")
    expected=(a.reference_level_mm-a.reference_minus_ADS_mm)/1000
    np.testing.assert_allclose(a.depth_m,expected,atol=1e-13)
    # Independent circular-geometry expression using the wetted central angle.
    angle=2*np.arccos(1-2*expected/1.059)
    area=1.059**2/8*(angle-np.sin(angle))
    radius=area/(1.059*angle/2)
    shapes,_=models_for_depth(a.depth_m.to_numpy())
    np.testing.assert_allclose(shapes["Manning"],1000*area*radius**(2/3),rtol=1e-11)
    targets=a.reference_Q_Ls.to_numpy()
    cal=a.allocation.eq("calibration").to_numpy()
    truth=pd.read_csv(OUT/"quebec_scores.csv").query('analysis=="primary"').set_index("model")
    for name,v in shapes.items():
        scale=np.linalg.lstsq(v[cal,None],targets[cal],rcond=None)[0][0]
        errors=(v[~cal]*scale)-targets[~cal]
        np.testing.assert_allclose([np.sqrt((errors**2).mean()),abs(errors).mean(),errors.mean()],
                truth.loc[name,["rmse","mae","bias"]].astype(float),atol=1e-8)
        assert np.all(errors<0)


def test_volume_closure_and_cutoff_support():
    a=pd.read_csv(OUT/"graz_event_components.csv")
    b=pd.read_csv(OUT/"graz_volume_summary.csv").set_index("subset")
    assert len(a)==30 and a.peak.nunique()==10
    np.testing.assert_allclose(a.total_error_m3,a.closure_m3+a.velocity_m3,atol=1e-8)
    sums=a.groupby("subset").sum(numeric_only=True).reindex(b.index)
    np.testing.assert_allclose(sums[b.columns[:7]],b.iloc[:,:7],atol=1e-8)
    assert list(b.intervals)==[2377,2365,2343]
    assert (b.closure_pct < -20).all() and (b.velocity_pct > 0).all()


def test_decimal_cells_and_archived_compatibility():
    candidates=choices(1.,np.array([.99999975,.99999999,1.,1.0000001]))
    assert all("%.7g"%v=="1" for v in candidates) and any(v<1 for v in candidates)
    assert choices(0.,np.array([0.]))==[0.]
    a=pd.read_csv(OUT/"graz_precision.csv")
    assert len(a)==9 and a.compatible.all() and (a.abs_v_difference>.10).all()
    assert all("%.7g"%x=="%.7g"%y for x,y in zip(a.closest_g,a.archived_g))
