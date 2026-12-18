"""Repeat the separate general-profile check on historical field records."""
from pathlib import Path
import sys
import numpy as np
import pandas as pd
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
import sewerflowpat_general as sg
from sklearn import __version__ as sklearn_version

def main():
    z=np.load(ROOT/"data_manifest/SHP_66.npz")
    secs={"E":(sg.Section(diameter=1.),.00155,.017),"G":(sg.Section(depth_table=z["z"],width_table=z["w"]),.09/72.5,.013)}
    out=[]
    for k,(sec,slope,n) in secs.items():
        a=pd.read_csv(ROOT/f"results/omega_predictions_{k}.csv.gz",index_col=0,parse_dates=True).dropna(subset=["h","v"])
        cut=int(.8*len(a))
        tr,te=a.iloc[:cut],a.iloc[cut:]
        m=sg.fit(tr.index,tr.h.values,tr.v.values,sec,slope,n)
        p=m.predict(te.index,te.h.values)
        assert p.status.eq("ok").all()
        obs=te.v.values
        base=tr.iloc[:int(.6*cut)]
        vm=sg.manning_velocity(sec,base.h.values,slope,n)
        s=np.sum(vm*base.v.values)/np.sum(vm*vm)
        ref=s*sg.manning_velocity(sec,te.h.values,slope,n)
        out.append(dict(site=k,sklearn=sklearn_version,n=len(te),reference=np.sqrt(np.mean((ref-obs)**2)),
                 RMSE=np.sqrt(np.mean((p.v_hat.values-obs)**2)),coverage=((p.v_lo.values<=obs)&(obs<=p.v_hi.values)).mean(),**m.summary))
    pd.DataFrame(out).to_csv(ROOT/"results/hydraulics/general_field.csv",index=False)
if __name__=="__main__":
    main()
