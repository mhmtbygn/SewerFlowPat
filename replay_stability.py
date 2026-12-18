"""Retrospective expanding-window replay on previously exposed scored records only.
Not a raw-data reproduction, new site, or independent blind test.
"""
import os
os.environ.setdefault('OMP_NUM_THREADS','2')
os.environ.setdefault('OPENBLAS_NUM_THREADS','2')
import itertools, math, json
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from src import data as d
from src.omega_causal import motif_table, manning
R=Path('results'); OUT=R/'stability'; OUT.mkdir(exist_ok=True)
with np.load('data_manifest/SHP_66.npz') as p: d.profile=tuple(p[k] for k in ['z','w','a','p'])

def quantile(scores, alpha=.1):
    s=np.sort(np.asarray(scores)); k=math.ceil((len(s)+1)*(1-alpha))
    return float(s[k-1]) if k<=len(s) else float('inf')

def group_shapley(model, X, groups, reference):
    """Exact finite-game Shapley of clipped log correction, with fixed training median baseline."""
    K=len(groups); n=len(X); vals={}; names=list(groups)
    for mask in range(1<<K):
        Z=np.broadcast_to(reference,X.shape).copy()
        for i,g in enumerate(names):
            if mask>>i&1: Z[:,groups[g]]=X[:,groups[g]]
        vals[mask]=np.clip(model.predict(Z),-1.2,1.2) if model is not None else np.zeros(n)
    phi=np.zeros((n,K))
    for i in range(K):
        for mask in range(1<<K):
            if mask>>i&1: continue
            j=mask.bit_count(); w=1/(K*math.comb(K-1,j))
            phi[:,i]+=w*(vals[mask|1<<i]-vals[mask])
    return vals[0],phi,vals[(1<<K)-1]

def load(site):
    a=pd.read_csv(R/f'omega_predictions_{site}.csv.gz',index_col=0,parse_dates=True).sort_index()
    assert a.index.is_unique
    step='1min' if site=='E' else '3min'
    grid=a[['h']].asfreq(step)
    if site=='G':
        grid['c']=(a.f_chamber_D*d.D[site]).reindex(grid.index)
        grid['o']=a.f_overflow_level.reindex(grid.index)
    F,fam=motif_table(grid,site); F=F.loc[a.index]
    # Validate strict prefix invariance under a future perturbation of the available inputs.
    cut=len(grid)//2; b=grid.copy(); b.iloc[cut:,:]*=1.1
    f2,_=motif_table(b,site); prefix=F.index[F.index<grid.index[cut]]
    np.testing.assert_allclose(F.loc[prefix],f2.loc[prefix],equal_nan=True,rtol=0,atol=0)
    A,_,_,m=manning(a.h.to_numpy(),site)
    assert np.all(a.v>0) and np.all(a.q>0) and np.all(m>0)
    np.testing.assert_allclose(A,a.A,rtol=2e-5,atol=1e-6)
    return a,F,fam,A,m

def main():
    rows=[]; attributions=[]; choices=[]; checks=[]
    for site in 'EG':
        a,F,fam,A,m=load(site); n=len(a); y=a.v.to_numpy(); q=a.q.to_numpy()
        # calendar-ordered nonoverlapping outer blocks, first half is development
        ends=[n//2,2*n//3,5*n//6,n]
        for fold,(end,stop) in enumerate(zip(ends[:-1],ends[1:]),1):
            fit=int(end*.6); sel=int(end*.8); mid=fit+(sel-fit)//3; mid2=fit+2*(sel-fit)//3
            assert 0<fit<mid<mid2<sel<end<stop
            scale=np.dot(m[:fit],y[:fit])/np.dot(m[:fit],m[:fit]); anchor=scale*m
            target=np.log(y[:fit]/anchor[:fit]); weight=(y[:fit]/y[:fit].mean())**2
            def train(gs):
                cols=[c for g in gs for c in fam[g]]; X=F[cols].to_numpy()
                model=HistGradientBoostingRegressor(max_iter=60,max_depth=3,min_samples_leaf=100,learning_rate=.05,l2_regularization=1,early_stopping=False,random_state=2026).fit(X[:fit],target,sample_weight=weight) if gs else None
                pred=anchor*np.exp(np.clip(model.predict(X),-1.2,1.2)) if model else anchor.copy()
                # normalization fixed from fit only, equal v and discharge RMSE weights
                def loss(s,t):
                    return np.sqrt(np.mean((pred[s:t]-y[s:t])**2))/y[:fit].mean()+np.sqrt(np.mean((1000*A[s:t]*pred[s:t]-q[s:t])**2))/q[:fit].mean()
                return model,cols,pred,np.array([loss(fit,mid),loss(mid,mid2),loss(mid2,sel)])
            gs=[]; model,cols,pred,loss=train(gs)
            candidates=['geometry','break']+(['diamond'] if site=='G' else [])
            while candidates:
                trials=[(g,train(gs+[g])) for g in candidates]
                eligible=[]
                for g,res in trials:
                    improve=1-res[3]/loss
                    choices.append(dict(site=site,fold=fold,current='+'.join(gs) or 'anchor',candidate=g,improvement_1=improve[0],improvement_2=improve[1],improvement_3=improve[2],eligible=bool(np.all(improve>=.01))))
                    if np.all(improve>=.01): eligible.append((g,res))
                if not eligible: break
                g,(model,cols,pred,loss)=min(eligible,key=lambda z:z[1][3].mean());gs.append(g);candidates.remove(g)
            sl=slice(end,stop); cal=slice(sel,end); pv=pred[sl]; pq=1000*A[sl]*pv
            # Independent endpoint calibration: absolute residuals in native units.
            # Calibration scores only, no test feedback; intervals clipped at zero.
            qv=quantile(abs(y[cal]-pred[cal])); qq=quantile(abs(q[cal]-1000*A[cal]*pred[cal]));
            vlow=np.maximum(0,pv-qv); vhigh=pv+qv; qlow=np.maximum(0,pq-qq); qhigh=pq+qq
            X=F[cols].to_numpy(); groups={g:[cols.index(c) for c in fam[g]] for g in gs}; ref=np.nanmedian(X[:fit],axis=0) if cols else np.empty(0)
            base,phi,total=group_shapley(model,X[sl],groups,ref)
            err=float(np.max(abs(base+phi.sum(axis=1)-total))); rec=float(np.max(abs(anchor[sl]*np.exp(base+phi.sum(axis=1))-pv)))
            assert err<1e-10 and rec<1e-10 and np.max(abs(total))<=1.2+1e-12
            checks.append(dict(site=site,fold=fold,fit=fit,selection=sel-fit,calibration=end-sel,evaluation=stop-end,fit_end=str(a.index[fit-1]),selection_end=str(a.index[sel-1]),calibration_end=str(a.index[end-1]),evaluation_start=str(a.index[end]),max_log_additivity_error=err,max_velocity_reconstruction_error=rec,prefix_invariance=True))
            rows.append(dict(site=site,fold=fold,n=stop-end,families='+'.join(gs) or 'anchor',v_RMSE=np.sqrt(np.mean((pv-y[sl])**2)),anchor_v_RMSE=np.sqrt(np.mean((anchor[sl]-y[sl])**2)),q_RMSE=np.sqrt(np.mean((pq-q[sl])**2)),anchor_q_RMSE=np.sqrt(np.mean((1000*A[sl]*anchor[sl]-q[sl])**2)),v_coverage=np.mean((y[sl]>=vlow)&(y[sl]<=vhigh)),q_coverage=np.mean((q[sl]>=qlow)&(q[sl]<=qhigh)),v_width=np.mean(vhigh-vlow),q_width=np.mean(qhigh-qlow)))
            out=pd.DataFrame(dict(timestamp=a.index[sl],site=site,fold=fold,v=y[sl],q=q[sl],A=A[sl],v_anchor=anchor[sl],v_hat=pv,q_hat=pq,v_lo=vlow,v_hi=vhigh,q_lo=qlow,q_hi=qhigh,base_log=base,log_correction=total))
            for i,g in enumerate(gs):out['phi_'+g]=phi[:,i]
            attributions.append(out); print(rows[-1],flush=True)
    pd.DataFrame(rows).to_csv(OUT/'fold_metrics.csv',index=False)
    pd.DataFrame(choices).to_csv(OUT/'selection.csv',index=False)
    pd.concat(attributions).to_csv(OUT/'predictions_attributions.csv.gz',index=False)
    (OUT/'verification.json').write_text(json.dumps(checks,indent=2))
if __name__=='__main__':main()
