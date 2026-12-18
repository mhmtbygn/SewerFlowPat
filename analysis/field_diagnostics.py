"""Rebuild the field tables from matched test records; no raw refits.

The four area/velocity/discharge series share instrumentation. Differences
from the archived Q are consistency diagnostics, not independent validation.
Event windows follow storm_and_ceiling_analysis.py. No bridging or imputation.
"""
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
R = ROOT / "results"
OUT = R / "hydraulics"
METHODS = ["OmegaXAI", "OmegaGeometryOnly", "Forest", "CalM"]
STORM = pd.Timestamp("2011-05-01 18:57")

def load(k):
    def read(path):
        return pd.read_csv(path, index_col=0, parse_dates=True)
    a = read(R / f"omega_predictions_{k}.csv.gz")
    b = read(R / f"predictions_{k}.csv.gz")
    c = read(ROOT / "archived" / "results" / f"predictions_{k}.csv.gz")
    assert a.index.is_unique and a.index.is_monotonic_increasing
    for df in (b, c):
        assert df.index.equals(a.index)
        np.testing.assert_allclose(a[["v", "q"]], df[["v", "q"]], rtol=0, atol=1e-9)
    a = a.join(b[["v_CalM", "v_Forest", "v_Boost"]]).join(c[["v_FrictionNN"]])
    for model in METHODS:
        a["q_"+model] = a.A * a["v_"+model] * 1000
    return a

def rmse(x):
    return np.sqrt(np.mean(np.asarray(x)**2))

def scores(a, label, methods):
    rows = []
    for method in methods:
        dv = a["v_"+method] - a.v
        dq = 1000*a.A*a["v_"+method] - a.q
        rows.append(dict(subset=label, method=method, n=len(a), v_rmse=rmse(dv),
                         v_bias=dv.mean(), q_rmse=rmse(dq), q_bias=dq.mean()))
    return rows

def paired_volume(w, dt):
    """Trapezoids over adjacent observed grid points only. Q in L/s, V in m³."""
    adjacent = np.diff(w.index) == pd.Timedelta(seconds=dt).to_timedelta64()
    Q = w[["q"]+["q_"+m for m in METHODS]].to_numpy()
    assert np.isfinite(Q).all()
    volume = (Q[1:]+Q[:-1])[adjacent].sum(axis=0)*dt/2000
    return int(adjacent.sum()), volume

def hydraulics(a, k, label):
    height, n = {"E":(1.,0.017), "G":(2.1,0.013)}[k]
    R_h = height*a.f_R_D
    T = height*a.f_T_D
    Fr = a.v / np.sqrt(9.81*a.A/T)
    Re = 4*R_h*a.v/1.e-6
    tau = 1000*9.81*n**2*a.v_OmegaXAI**2/R_h**(1/3)
    eps = a.q-1000*a.A*a.v
    assert (a.A>0).all() and (T>0).all() and (R_h>0).all()
    z = dict(site=k, subset=label, n=len(a), closure_mae=eps.abs().mean(),
             closure_bias=eps.mean(), fr_ge1=int((Fr>=1).sum()),clip=int((a.g.abs()>=1.2).sum()),
             v_rmse=rmse(a.v_OmegaXAI-a.v), q_rmse=rmse(a.q_OmegaXAI-a.q),
             q_cov=a.q.between(1000*a.A*a.v_lo,1000*a.A*a.v_hi).mean(),
             v_cov=a.v.between(a.v_lo,a.v_hi).mean())
    for var, y in dict(relative_depth=a.h/height, R_m=R_h, Fr=Fr, Re=Re, tau_Pa=tau, closure_Ls=eps).items():
        for j in (5,50,95):
            z[f"{var}_p{j}"] = y.quantile(j/100)
    return z

def main():
    OUT.mkdir(exist_ok=True)
    e,g = load("E"),load("G")
    row = pd.read_csv(R/"split_E.csv").iloc[0]
    cutoff = round(float(row.max_h),3)
    assert cutoff == 0.454
    s = e.loc[e.h.round(3)>cutoff]
    window = g.loc[STORM-pd.Timedelta("6h"):STORM+pd.Timedelta("8h")]
    assert len(window)==255 and len(s)==591 and g.h.idxmax()==STORM
    assert g.f_rain_60.notna().all()
    wet = g.f_rain_60>0
    table = scores(s,"E_above",["OmegaXAI","CalM","Forest","Boost","ForestMotif","BoostMotifNoAnchor","FrictionNN","OmegaGeometryOnly"])
    table += scores(window,"G_storm",["OmegaXAI","Forest","Boost","FrictionNN","CalM","OmegaGeometryOnly"])
    table += scores(g[wet],"G_rain",["OmegaXAI","Forest","CalM","OmegaGeometryOnly"])
    pd.DataFrame(table).to_csv(OUT/"table7.csv",index=False)
    diag = [hydraulics(e,"E","all"),hydraulics(g,"G","all")]
    for mask,lab in [(wet,"rain_60_gt_0"),(~wet,"rain_60_eq_0"),(g.q<2450,"q_below_2450"),
                     (g.q>=2450,"q_at_least_2450"),(g.h<.4,"h_below_0.4"),(g.h>=.4,"h_at_least_0.4")]:
        diag.append(hydraulics(g.loc[mask],"G",lab))
    diag.append(hydraulics(window,"G","May1"))
    pd.DataFrame(diag).to_csv(OUT/"hydraulics.csv",index=False)
    events = pd.read_csv(R/"storms"/"storm_events_G.csv",parse_dates=["peak"]).sort_values("peak")
    assert len(events)==10
    rows=[]
    for ev in events.itertuples():
        w=g.loc[ev.peak-pd.Timedelta("6h"):ev.peak+pd.Timedelta("8h")]
        assert len(w)==ev.n
        n,vol=paired_volume(w,180)
        # Exact additive volume identity on the same supported intervals.
        # The A*v term uses recorded, not independently surveyed, velocity.
        qgeom = (w.A*w.v*1000).to_numpy()
        keep = np.diff(w.index)==pd.Timedelta("3min").to_timedelta64()
        vgeom = ((qgeom[:-1]+qgeom[1:])[keep]).sum()*0.09
        for i,m in enumerate(METHODS):
            q=w["q_"+m]
            rows.append(dict(peak=ev.peak,method=m,n=len(w),pairs=n,grid_fraction=n/280,
                             V_geom_m3=vgeom,closure_pct=100*(vgeom-vol[0])/vol[0],velocity_pct=100*(vol[i+1]-vgeom)/vol[0],
                             V_obs_m3=vol[0],V_pred_m3=vol[i+1],Ev_pct=100*(vol[i+1]/vol[0]-1),
                             Qp_obs_Ls=w.q.max(),Qp_pred_Ls=q.max(),Ep_pct=100*(q.max()/w.q.max()-1),
                             dt_peak_min=(q.idxmax()-w.q.idxmax()).total_seconds()/60,
                             near_limit=int((w.q>=2450).sum()),v_rmse=rmse(w["v_"+m]-w.v),
                             q_rmse=rmse(q-w.q)))
            assert abs(getattr(ev,"v_"+m)-rows[-1]["v_rmse"])<1.e-9
    z=pd.DataFrame(rows)
    np.testing.assert_allclose(z.closure_pct+z.velocity_pct,z.Ev_pct,atol=1.e-9)
    z.to_csv(OUT/"event_water_balance.csv",index=False)
    rows=[]
    for k,a,lag,step in [("E",e,5,1),("G",g,2,3)]:
        states=np.load(R/f"omega_states_{k}.npy")
        gap=a.index.to_series().diff().ne(pd.Timedelta(minutes=step)).to_numpy()
        i=np.arange(len(a))
        run=i-np.maximum.accumulate(np.where(gap,i,0))
        field,code,label=(4,4,"FV") if k=="E" else (0,2,"HD")
        active=states[:,field]==code
        for stride in (1,lag):
            for strict in (False,True):
                valid=run >= 2*lag+(stride if strict else 0)
                fast=valid & (a.v/a.vM>1.05).to_numpy()
                rows.append(dict(site=k,codon=label,lag_min=step*lag,step_min=step*stride,
                                 history_both=strict,valid=int(valid.sum()),fast=int(fast.sum()),
                                 count=int((fast&active&np.roll(active,stride)).sum())))
    pd.DataFrame(rows).to_csv(OUT/"route_sensitivity.csv",index=False)
    print("Wrote field diagnostics to results/hydraulics")
if __name__=="__main__":
    main()
