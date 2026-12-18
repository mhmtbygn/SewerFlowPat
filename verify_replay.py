"""Independent post-run checks using written replay outputs, not in-memory fit objects."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
R=Path('results/replay'); x=pd.read_csv(R/'predictions_attributions.csv.gz',parse_dates=['timestamp']); f=pd.read_csv(R/'fold_metrics.csv'); checks=json.loads((R/'verification.json').read_text())
assert len(x)==51775 and not x.duplicated(['site','timestamp']).any()
assert len(f)==6 and len(checks)==6
phi=x.filter(regex='^phi_').fillna(0).sum(axis=1)
np.testing.assert_allclose(x.base_log+phi,x.log_correction,atol=1e-12)
np.testing.assert_allclose(x.v_anchor*np.exp(x.log_correction),x.v_hat,atol=1e-12)
np.testing.assert_allclose(1000*x.A*x.v_hat,x.q_hat,atol=1e-9)
assert (x.log_correction.abs()<=1.2+1e-12).all()
assert ((x.v_lo<=x.v_hat)&(x.v_hat<=x.v_hi)&(x.q_lo<=x.q_hat)&(x.q_hat<=x.q_hi)).all()
for c in checks:
    assert c['fit_end']<c['selection_end']<c['calibration_end']<c['evaluation_start']
    z=x[(x.site==c['site'])&(x.fold==c['fold'])]; assert len(z)==c['evaluation'] and str(z.timestamp.min())==c['evaluation_start']
    r=f[(f.site==c['site'])&(f.fold==c['fold'])].iloc[0]
    for a,b in [('v','v_hat'),('q','q_hat')]:
        np.testing.assert_allclose(np.sqrt(np.mean((z[a]-z[b])**2)),r[a+'_RMSE'],atol=1e-12)
        np.testing.assert_allclose(z[a].between(z[a+'_lo'],z[a+'_hi']).mean(),r[a+'_coverage'],atol=1e-12)
summary=[]
for site,z in x.groupby('site'):
    summary.append(dict(site=site,n=len(z),v_RMSE=float(np.sqrt(np.mean((z.v-z.v_hat)**2))),anchor_v_RMSE=float(np.sqrt(np.mean((z.v-z.v_anchor)**2))),q_RMSE=float(np.sqrt(np.mean((z.q-z.q_hat)**2))),anchor_q_RMSE=float(np.sqrt(np.mean((z.q-1000*z.A*z.v_anchor)**2))),v_coverage=float(z.v.between(z.v_lo,z.v_hi).mean()),q_coverage=float(z.q.between(z.q_lo,z.q_hi).mean())))
report=dict(status='PASS: output consistency',scope='Retrospective scored-record replay only. No independent data, raw archive reconstruction or operational coverage guarantee.',rows=len(x),folds=len(f),max_log_reconstruction_error=float(np.max(abs(x.base_log+phi-x.log_correction))),max_velocity_reconstruction_error=float(np.max(abs(x.v_anchor*np.exp(x.log_correction)-x.v_hat))),summary=summary,blocked=['Raw archive refit','Independent velocity reference','Prospective blind evaluation','Author declarations and external reference audit'])
(R/'verifier_report.json').write_text(json.dumps(report,indent=2)); print(json.dumps(report,indent=2))
