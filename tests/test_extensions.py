import numpy as np
import pandas as pd
from src.flowcert import calibrate, interval
from src.local_xai import explain

def test_block_calibration_and_endpoints():
    t=pd.date_range('2020',periods=60,freq='h'); y=np.arange(60)%7; p=np.ones(60)
    c=calibrate(t,y,p); assert c['blocks']==10 and c['width']>=c['point_width']
    lo,hi=interval([1,2],c); assert np.all(lo>=0) and np.all(hi>=2)

def test_exact_groups():
    class Model:
        cols=['a','b']; families=['one','two']
        def correction(self,F): return np.clip(F.a+F.b+F.a*F.b,-1.2,1.2).to_numpy()
    x=pd.DataFrame({'a':[.1,.4],'b':[.2,.5]}); a=explain(Model(),x,{'one':['a'],'two':['b']},[0,0]); np.testing.assert_allclose(a.base_log+a.phi_one+a.phi_two,a.log_correction)
