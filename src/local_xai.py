"""Exact group Shapley for clipped correction with explicit fixed reference."""
import math
import pandas as pd

def explain(model, features, families, reference):
    cols=list(model.cols); names=list(model.families); k=len(names)
    X=features[cols].copy(); ref=pd.Series(reference,index=cols); values={}
    for mask in range(1<<k):
        Z=X.copy()
        for i,name in enumerate(names):
            if not (mask>>i&1):
                for c in families[name]:
                    if c in cols: Z[c]=ref[c]
        values[mask]=model.correction(Z)
    out=pd.DataFrame({'base_log':values[0],'log_correction':values[(1<<k)-1]},index=X.index)
    for i,name in enumerate(names):
        out['phi_'+name]=sum((values[m|1<<i]-values[m])/(k*math.comb(k-1,m.bit_count())) for m in values if not m>>i&1)
    return out
