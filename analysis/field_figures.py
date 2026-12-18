"""Draw the workflow and transition diagrams without modifying the stored state arrays."""
from pathlib import Path
import os,sys,shutil
import numpy as np
import pandas as pd
root=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(root))
os.chdir(root)
from src import omega_figures as v
from src import connectome as cn

def diagrams():
    v.style()
    v.fig_pipeline()
    for k,lag,step in [('E',5,1),('G',2,3)]:
        a=pd.read_csv(v.R/f'omega_predictions_{k}.csv.gz',index_col=0,parse_dates=True)
        st=np.load(v.R/f'omega_states_{k}.npy')
        i=np.arange(len(st))
        gap=a.index.to_series().diff().ne(pd.Timedelta(minutes=step)).to_numpy()
        valid=i-np.maximum.accumulate(np.where(gap,i,0))>=2*lag
        ratio=(a.v/a.vM).to_numpy()
        W,_=cn.route_matrix(st,valid)
        def group(mask):
            mask &= valid
            w,act=cn.route_matrix(st,mask)
            lift=np.divide(w/w.sum(),W/W.sum(),out=np.zeros_like(W),where=W!=0)
            return (w,act,lift), int(mask.sum())
        up,nup=group(ratio>1.05)
        dn,ndn=group(ratio<1/1.05)
        obs={f:bool(st[0,j]>=0) for j,f in enumerate(cn.FIELDS)}
        v.fig_connectome(k,(up,dn,obs,nup,ndn,st))
        print(k,nup,ndn)
if __name__=='__main__':
    diagrams()
