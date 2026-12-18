"""Read-only audit of archived predictions. Run from the package root. No refitting."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
from src import omega_field as o
R=Path('results')
report={}
for k in 'EG':
    a=pd.read_csv(R/f'omega_predictions_{k}.csv.gz',index_col=0,parse_dates=True)
    m=pd.read_csv(R/f'omega_metrics_{k}.csv')
    s=pd.read_csv(R/f'split_{k}.csv')
    assert a.index.is_unique and a.index.is_monotonic_increasing
    assert len(a)==int(s.n.iloc[-1])
    assert (s['last'].iloc[:-1].values<s['first'].iloc[1:].values).all()
    p=a.v_OmegaXAI.to_numpy(); area=a.A.to_numpy()
    np.testing.assert_allclose(p,a.vM*np.exp(a.g),rtol=3e-6)
    assert np.max(np.abs(a.g))<=1.2+1e-6
    assert (a.v_lo<=p).all() and (p<=a.v_hi).all()
    for r in m.itertuples():
        pred=a['v_'+r.method].to_numpy()
        if r.target=='q': pred=pred*area*1000
        err=pred-a[r.target].to_numpy()
        np.testing.assert_allclose([np.abs(err).mean(),np.sqrt(np.mean(err**2))],[r.MAE,r.RMSE],rtol=2e-5)
    qpred=p*area*1000
    cov_v=float(a.v.between(a.v_lo,a.v_hi).mean())
    cov_q=float(a.q.between(a.v_lo*area*1000,a.v_hi*area*1000).mean())
    rec={'rows':len(a),'MAE_RMSE_pairs':len(m),'v_RMSE':float(np.sqrt(np.mean((p-a.v)**2))), 'q_RMSE':float(np.sqrt(np.mean((qpred-a.q)**2))), 'coverage_v':cov_v,'coverage_q':cov_q,'nominal':0.9,'closure_MAE_L_s':float(np.abs(a.q-a.v*area*1000).mean())}
    if k=='G':
        rec['worked_examples']={}
        for t in ['2011-01-01 10:36','2011-05-01 18:57']:
            z=a.loc[t]
            rec['worked_examples'][t]={c:float(z[c]) for c in ['h','A','v','q','vM','g','v_OmegaXAI','v_lo','v_hi']}
            rec['worked_examples'][t]['q_est']=float(z.A*z.v_OmegaXAI*1000)
    report[k]=rec
# Prefix invariance: future depths must not alter features at a fixed preceding timestamp.
i=pd.date_range('2020-01-01',periods=140,freq='min')
x=pd.DataFrame({'h':np.r_[np.repeat(.2,10),np.repeat(np.nan,35),np.repeat(.3,95)]},index=i)
y=x.copy();y.loc[i[60]:,'h']=.8
f,_=o.motif_table(x,'E');g,_=o.motif_table(y,'E')
cols=['break_max_15','break_std_60','edge_60']
changed=~np.isclose(f.loc[i[:60],cols],g.loc[i[:60],cols],equal_nan=True)
report['prefix_invariance']={'pass':not bool(changed.any()),'changed_feature_cells':int(changed.sum()),'test':'synthetic future perturbation after a long depth gap'}
report['scope']='Frozen prediction checks only; raw archives, independent velocity, full refit, reference DOI verification and deployment not certified.'
Path('VERIFIER_RESULTS.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
print(json.dumps(report,indent=2))
