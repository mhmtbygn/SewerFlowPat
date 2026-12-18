"""Retrospective extension on frozen scored rows, not independent validation."""
import os
os.environ['OMP_NUM_THREADS']='2'
import json,pickle
from pathlib import Path
import pandas as pd
import numpy as np
from src.flowcert import calibrate,interval
from src.local_xai import explain
from src import data as d
from src.omega_field import motif_table
R=Path('results'); O=R/'block_audit'; O.mkdir(exist_ok=True)
with np.load('data_manifest/SHP_66.npz') as z: d.profile=tuple(z[k] for k in ['z','w','a','p'])
rows=[]; xrows=[]
for site in 'EG':
    a=pd.read_csv(R/f'omega_predictions_{site}.csv.gz',index_col=0,parse_dates=True).sort_index()
    p=a.v_OmegaXAI.to_numpy(); q=1000*a.A.to_numpy()*p; n=len(a)
    for fold,(start,stop) in enumerate(zip([n//2,2*n//3,5*n//6],[2*n//3,5*n//6,n]),1):
        cal=slice(start//2,start); test=slice(start,stop)
        for name,y,pred in [('v',a.v.to_numpy(),p),('q',a.q.to_numpy(),q)]:
            c=calibrate(a.index[cal],y[cal],pred[cal]); lo,hi=interval(pred[test],c); w=c['point_width']; pl=np.maximum(0,pred[test]-w); ph=pred[test]+w
            rows.append(dict(site=site,fold=fold,target=name,n=stop-start,**c,coverage=np.mean((y[test]>=lo)&(y[test]<=hi)),mean_width=np.mean(hi-lo),point_coverage=np.mean((y[test]>=pl)&(y[test]<=ph)),point_mean_width=np.mean(ph-pl)))
    try:
        model=pickle.load(open(R/f'omega_model_{site}.pkl','rb'))['model']; F=a.filter(regex='^f_').rename(columns=lambda c:c[2:]); _,fam=motif_table(pd.DataFrame({'h':[.2,.2],'c':[.1,.1],'o':[0.,0.]},index=pd.date_range('2020',periods=2,freq='1min' if site=='E' else '3min')),site)
        ref=F[model.cols].iloc[0]; phi=explain(model,F,fam,ref); err=float(np.max(np.abs(phi.base_log+phi.filter(regex='^phi_').sum(axis=1)-phi.log_correction))); match=float(np.max(np.abs(phi.log_correction-a.g)))
        assert err<1e-10,err
        phi['archived_log_correction']=a.g; phi['v_reconstructed']=a.vM*np.exp(phi.log_correction); phi['v_archived']=a.v_OmegaXAI
        phi.to_csv(O/f'local_xai_{site}.csv.gz'); xrows.append(dict(site=site,n=n,additivity_error=err,archived_log_error=match,reference=ref.to_dict(), archived_exact=bool(match<1e-7), fraction_log_diff_gt_1e_6=float(np.mean(abs(phi.log_correction-a.g)>1e-6)), velocity_rmse_vs_archive=float(np.sqrt(np.mean((phi.v_reconstructed-phi.v_archived)**2)))))
    except Exception as e: xrows.append(dict(site=site,error=str(e)))
pd.DataFrame(rows).to_csv(O/'flowcert_blocks.csv',index=False)
(O/'local_xai.json').write_text(json.dumps(xrows,indent=2))
print(pd.DataFrame(rows).to_string(index=False)); print(xrows)
