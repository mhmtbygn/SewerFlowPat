"""Separate endpoint uncertainty using past chronological block scores."""
import numpy as np
import pandas as pd

def quantile(a, alpha=.1):
    a=np.sort(np.asarray(a,float)); a=a[np.isfinite(a)]
    if not len(a): raise ValueError('No calibration scores')
    return float(a[min(int(np.ceil((len(a)+1)*(1-alpha))),len(a))-1])

def calibrate(time, observed, predicted, block='6h', alpha=.1):
    s=pd.Series(np.abs(np.asarray(observed)-np.asarray(predicted)),index=pd.to_datetime(time)).dropna()
    maxima=s.groupby(s.index.floor(block)).max()
    return {'width':quantile(maxima,alpha),'point_width':quantile(s,alpha),'blocks':len(maxima),'finite_rank':int(np.ceil((len(maxima)+1)*(1-alpha)))<=len(maxima)}

def interval(predicted, calibration):
    p=np.asarray(predicted,float); w=calibration['width']; return np.maximum(0,p-w),p+w
