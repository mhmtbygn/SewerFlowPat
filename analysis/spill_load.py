"""Estimate COD-equivalent transported past the R05 overflow during supported intervals.

Usage: python analysis/spill_load.py path/to/data-set.zip
All clock comparisons use UTC. All timestamps printed in the event CSV use UTC.
No filling, peak extrapolation or inlet-model discharge is used.
"""
import argparse
import hashlib
import zipfile
from pathlib import Path
import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/"results/graz_events"
ARCHIVE_MD5="307525c96633e977e144357e014acfc8"
SIX_HOURS=21600

def read_frame(archive, member):
    with archive.open(member) as f:
        frame=pd.read_csv(f,encoding="utf-8-sig")
    frame.index=pd.to_datetime(frame.pop("time"),utc=True,format="mixed")
    if frame.index.has_duplicates or not frame.index.is_monotonic_increasing:
        raise ValueError(f"Clock ordering or duplication in {member}")
    return frame.apply(pd.to_numeric,errors="coerce")

def groups(clock,good,wet):
    """Continuous stretches of valid readings; two six-hour observed dry shoulders."""
    idx=np.flatnonzero(good)
    if not idx.size:return
    partitions=np.flatnonzero((np.diff(idx)!=1)|(np.diff(clock[idx])>180))+1
    for block in np.split(idx,partitions):
        active=block[wet[block]]
        if not len(active):continue
        dry_gaps=np.flatnonzero((np.diff(active)>1)&((clock[active[1:]-1]-clock[active[:-1]+1])>=SIX_HOURS))+1
        parts=np.split(active,dry_gaps)
        for i,part in enumerate(parts):
            first,last=part[0],part[-1]
            lo=block[0] if i==0 else parts[i-1][-1]+1
            hi=block[-1] if i+1==len(parts) else parts[i+1][0]-1
            left=first>lo and (clock[first-1]-clock[lo]>=SIX_HOURS)
            right=last<hi and (clock[hi]-clock[last+1]>=SIX_HOURS)
            yield first,last,bool(left),bool(right)

def longest_zero(clock,valid,flow):
    idx=np.flatnonzero(valid&(flow==0))
    if not len(idx):return 0
    breaks=np.flatnonzero((np.diff(idx)>1)|(np.diff(clock[idx])>180))+1
    return max(clock[r[-1]]-clock[r[0]] for r in np.split(idx,breaks))

def assess(frame,crest):
    times=frame.index
    clock=times.as_unit("s").asi8
    dt=np.diff(clock)
    h=frame.h.to_numpy()
    q=frame.q.to_numpy()
    depth=frame.h_out.to_numpy()
    c=frame.local.to_numpy()
    g=frame.factory.to_numpy()
    hv=np.isfinite(h)&(h>=0)&(h<=2.5)
    wet=hv&(h>crest)
    qvalid=np.isfinite(q)&(q>=0)&np.isfinite(depth)&(depth>=0)&(depth<=1.6)
    def both(mask):return mask[:-1]&mask[1:]
    stage=both(wet)&(dt>0)&(dt<=180)
    hyd=stage&both(qvalid)
    cv=hyd&both(np.isfinite(c)&(c>=0))
    gv=cv&both(np.isfinite(g)&(g>=0))
    v=(q[:-1]+q[1:])*dt/2000
    m=(q[:-1]*c[:-1]+q[1:]*c[1:])*dt/2e6
    factory=(q[:-1]*g[:-1]+q[1:]*g[1:])*dt/2e6
    records=[]
    for start,end,left,right in groups(clock,hv,wet):
        sl=slice(start,end)
        hydvol=v[sl][hyd[sl]].sum()
        pairvol=v[sl][cv[sl]].sum()
        kg=m[sl][cv[sl]].sum()
        matchv=v[sl][gv[sl]].sum()
        local_common=m[sl][gv[sl]].sum()
        factory_common=factory[sl][gv[sl]].sum()
        duration=dt[sl][stage[sl]].sum()
        hyd_seconds=dt[sl][hyd[sl]].sum()
        support=pairvol/hydvol if hydvol>0 else np.nan
        records.append(dict(crest_m=crest,start_utc=times[start],end_utc=times[end],
            left_six_hours=left,right_six_hours=right,stage_minutes=duration/60,
            hydraulic_minutes=hyd_seconds/60,paired_minutes=dt[sl][cv[sl]].sum()/60,
            hydraulic_support=hyd_seconds/duration if duration else np.nan,
            matched_pairs=int(cv[sl].sum()),hyd_m3=hydvol,matched_m3=pairvol,
            concentration_volume_support=support,cod_local_kg=kg,
            common_m3=matchv,cod_local_common_kg=local_common,cod_factory_common_kg=factory_common,
            flow_weighted_local_mgL=kg*1000/pairvol if pairvol>0 else np.nan,
            eligible=left and right and pairvol>0 and support>=.90))
    return pd.DataFrame(records)

def sample_check(lab,concs):
    cod=lab[["COD1","COD2","COD3"]]
    valid=cod.gt(0)&np.isfinite(cod)
    x=pd.DataFrame(dict(lab_mean=cod.where(valid).mean(axis=1),n_lab=valid.sum(axis=1)),index=lab.index)
    x=x[x.n_lab>0].reset_index(names="grab_utc")
    series=concs.dropna().reset_index(names="probe_utc")
    x=pd.merge_asof(x.sort_values("grab_utc"),series.sort_values("probe_utc"),
            left_on="grab_utc",right_on="probe_utc",direction="nearest",tolerance=pd.Timedelta("90s"))
    x["difference_seconds"]=(x.probe_utc-x.grab_utc).dt.total_seconds()
    x["local_residual_mgL"]=x.local-x.lab_mean
    x["factory_residual_mgL"]=x.factory-x.lab_mean
    return x

def main(path):
    OUT.mkdir(exist_ok=True,parents=True)
    with path.open("rb") as f: checksum=hashlib.file_digest(f,"md5").hexdigest()
    if checksum!=ARCHIVE_MD5: raise ValueError("Unexpected edition of the Graz archive")
    with zipfile.ZipFile(path) as z:
        flow=read_frame(z,"hydraulic data/overflow.csv").rename(columns={"flow_rate":"q","water_level":"h_out"})
        h=read_frame(z,"hydraulic data/chamber.csv").water_level.rename("h")
        c=read_frame(z,"pollutant data/calibrated.csv").COD.rename("local")
        g=read_frame(z,"pollutant data/spectrometer.csv").COD.rename("factory")
        lab=read_frame(z,"lab data/samples.csv")
    # Hydraulic observation clocks, not chemistry-only timestamps, define consecutive intervals.
    a=flow.join(h,how="outer").sort_index().join(c).join(g)
    raw_clock=flow.index.as_unit("s").asi8
    q=flow.q.to_numpy()
    valid=np.isfinite(q)&(q>=0)
    primary=list(groups(raw_clock,valid,valid&(q>0)))
    summary=dict(total=len(q),finite=int(valid.sum()),zeros=int((q==0).sum()),positive=int((q>0).sum()),
                 longest_zero_minutes=longest_zero(raw_clock,valid,q)/60,
                 primary_closed_events=sum(l and r for _,_,l,r in primary))
    pd.DataFrame([summary]).to_csv(OUT/"graz_literal_zero.csv",index=False)
    events=pd.concat([assess(a,.90),assess(a,.95)],ignore_index=True)
    events.to_csv(OUT/"graz_spill_events.csv",index=False)
    samples=sample_check(lab,pd.concat([c,g],axis=1))
    samples.to_csv(OUT/"graz_grab_pairs.csv",index=False)
    rows=[]
    for crest,df in events.groupby("crest_m"):
        ev=df[df.eligible].sort_values(["cod_local_kg","start_utc"])
        if not len(ev):continue
        median=ev.iloc[(len(ev)-1)//2]
        extreme=ev.iloc[-1]
        rows.append(dict(crest_m=crest,candidate=len(df),paired_shoulders=int((df.left_six_hours&df.right_six_hours).sum()),
            eligible=len(ev),min_support=ev.concentration_volume_support.min(),min_hydraulic_support=ev.hydraulic_support.min(),
            matched_m3=ev.matched_m3.sum(),local_kg=ev.cod_local_kg.sum(),local_common_kg=ev.cod_local_common_kg.sum(),
            factory_common_kg=ev.cod_factory_common_kg.sum(),median_kg=ev.cod_local_kg.median(),
            median_rank_start=median.start_utc,median_rank_end=median.end_utc,median_rank_kg=median.cod_local_kg,
            median_rank_m3=median.matched_m3,median_rank_c=median.flow_weighted_local_mgL,
            maximum_start=extreme.start_utc,maximum_end=extreme.end_utc,maximum_kg=extreme.cod_local_kg,
            maximum_m3=extreme.matched_m3))
    pd.DataFrame(rows).to_csv(OUT/"graz_spill_summary.csv",index=False)
    print(summary)
    print(pd.DataFrame(rows).to_string(index=False))
    for col in ["local_residual_mgL","factory_residual_mgL"]:
        e=samples[col].dropna()
        print(col,"n",len(e),"bias",e.mean(),"MAE",e.abs().mean(),"RMSE",np.sqrt((e**2).mean()))

if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("graz_zip",type=Path)
    main(parser.parse_args().graz_zip)
