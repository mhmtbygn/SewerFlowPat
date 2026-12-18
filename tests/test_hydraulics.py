"""Regression checks for the field tables and the archived field diagnostics."""
import unittest
from pathlib import Path
import numpy as np
import pandas as pd
from predict import stream_labels
from src import omega_field, data
from sewerflowpat_general import Section, GeneralModel
from analysis.field_diagnostics import paired_volume, METHODS

R=Path(__file__).resolve().parents[1]
class Regression(unittest.TestCase):
    def test_triangle(self):
        A,r,t=Section(depth_table=[0,1],width_table=[0,2]).props([.5])
        np.testing.assert_allclose((A[0],r[0],t[0]),(.25,.25/np.sqrt(2),1))
    def test_width_derivative(self):
        sec=Section(depth_table=[0,.3,1],width_table=[.4,1,.1])
        h=np.array([.2,.4,.9])
        derivative=(sec.props(h+1.e-6)[0]-sec.props(h-1.e-6)[0])/2.e-6
        np.testing.assert_allclose(derivative,sec.props(h)[2],atol=1.e-8)
    def test_profile(self):
        z=np.load(R/"data_manifest/SHP_66.npz")
        old=getattr(data,"profile",None)
        try:
            data.profile=tuple(z[x] for x in z.files[:4])
            sec=Section(depth_table=z["z"],width_table=z["w"])
            h=np.linspace(.001,2.099,1000)
            np.testing.assert_allclose(sec.props(h),data.geo(h,"G"),atol=1e-12)
        finally:
            data.profile=old
    def test_bad_profile(self):
        for d,w in [([0,0,1],[0,1,2]),([0,1],[-.1,1]),([1,2],[1,1]),([0,1],[0,np.nan])]:
            with self.assertRaises(ValueError):
                Section(depth_table=d,width_table=w)
    def test_invalid_observations(self):
        m=GeneralModel(Section(diameter=1.),.01,.013,quantiles={0:.1,1:.2,2:.3})
        x=m.predict(pd.date_range("2024",periods=6,freq="min"),[-.1,0,.3,1.,1.2,np.nan])
        self.assertEqual(x.status.tolist(),["nonpositive","nonpositive","ok","full_or_surcharged","full_or_surcharged","missing"])
        self.assertTrue(x.loc[x.status!="ok",["v_hat","q_hat_Ls","v_lo","v_hi","factor"]].isna().all().all())
    def test_order_statistic(self):
        for n in [788,5014,803,2888,33744,3539,1269,4303,1374]:
            self.assertEqual(omega_field.conformal_rank(np.arange(1,n+1)[::-1]),np.ceil(.9*(n+1)))
        self.assertTrue(np.isinf(omega_field.conformal_rank([1,2])))
    def test_field_quantile(self):
        n=788
        *_,cells=omega_field.conformal(pd.DataFrame({"edge_15":np.zeros(n)}),np.exp(np.arange(1,n+1)/n),np.ones(n),
                               pd.DataFrame({"edge_15":[0.]}),np.ones(1),"E",1.)
        self.assertAlmostEqual(cells[0]["q"],711/788)
    def test_stream_prefix(self):
        a=np.sin(np.arange(300)/11)
        b=a.copy()
        b[100:]=np.arange(200)**2
        for lag in [2,5]:
            for x,y in zip(stream_labels(a,a**2,lag),stream_labels(b,b**2,lag)):
                np.testing.assert_array_equal(x[:100],y[:100])
    def test_missing_history(self):
        a=np.sin(np.arange(300)/11)
        a[30]=np.nan
        for labels in stream_labels(a,a,5):
            self.assertTrue((labels[30:41]=="").all())
    def test_no_gap_volume(self):
        t=pd.to_datetime(["2024-01-01 00:00","2024-01-01 00:03","2024-01-01 00:12"])
        z=pd.DataFrame({k:[100.,200.,900.] for k in ["q"]+["q_"+m for m in METHODS]},index=t)
        n,v=paired_volume(z,180)
        self.assertEqual(n,1)
        np.testing.assert_allclose(v,27.)
    def test_event_identity(self):
        z=pd.read_csv(R/"results/hydraulics/event_water_balance.csv")
        self.assertEqual(len(z),40)
        np.testing.assert_allclose(z.closure_pct+z.velocity_pct,z.Ev_pct,atol=1e-9)
    def test_slices(self):
        z=pd.read_csv(R/"results/hydraulics/table7.csv")
        self.assertEqual(z.groupby("subset").n.first().to_dict(),dict(E_above=591,G_storm=255,G_rain=7881))
