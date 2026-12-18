"""Figure of the external Québec check from the distributed Québec tables."""
import sys
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from analysis.external_and_volume import models_for_depth


def main():
    path=ROOT/"results/quebec"
    data=pd.read_csv(path/"quebec_eligible.csv")
    scores=pd.read_csv(path/"quebec_scores.csv").query('analysis=="primary"').set_index("model")
    pred=pd.read_csv(path/"quebec_predictions.csv").query('analysis=="primary"')
    fig,ax=plt.subplots(2,1,figsize=(6.4,4.8),gridspec_kw={"height_ratios":[1.22,1]},layout="constrained")
    plt.rcParams.update({"font.size":9})
    a,b=ax
    for axis in ax:
        axis.spines[["top","right"]].set_visible(False)
        axis.grid(axis="y",color="#d5dce0",lw=.55)
        axis.set_axisbelow(True)
        axis.tick_params(labelsize=8)
        axis.set_ylabel("Discharge (L/s)",fontsize=9)
    palette={"Manning":"#305d83","Frozen":"#b15924"}
    depth=np.linspace(data.depth_m.min(),data.depth_m.max(),450)
    shapes,_=models_for_depth(depth)
    for name,ls in [("Manning","-"),("Frozen","--")]:
        a.plot(depth,shapes[name]*scores.loc[name,"scale"],ls,lw=1.5,color=palette[name],
               label="Scaled Manning" if name=="Manning" else "Transferred correction")
    for gate,lab,marker,c in [("none","No backwater","o","#4e6c66"),("18_in","18 in. backwater","s","#725189"),
                              ("36_in","36 in. backwater","D","#a7394a")]:
        g=data[data.gate==gate]
        a.scatter(g.depth_m,g.reference_Q_Ls,s=22,marker=marker,color=c,edgecolors="white",lw=.45,label=lab,zorder=3)
    a.set(xlabel="Upstream mean water depth (m)",ylim=(0,1350),xlim=(.14,.91))
    a.legend(loc="upper left",ncol=2,fontsize=7,frameon=False)
    a.set_title("(a) All 33 matched free-surface periods",loc="left",fontsize=10,fontweight="bold")
    tab=pred.pivot(index="id",columns="model",values="estimate_Ls")
    ids=data.loc[data.allocation=="evaluation","id"].tolist()
    truth=data.set_index("id").loc[ids,"reference_Q_Ls"].to_numpy()
    idx=np.arange(len(ids))
    b.scatter(idx-.18,truth,label="Reference",color="#172527",marker="o",s=23)
    b.scatter(idx,tab.loc[ids,"Manning"],label="Scaled Manning",color=palette["Manning"],marker="s",s=24)
    b.scatter(idx+.18,tab.loc[ids,"Frozen"],label="Transferred correction",color=palette["Frozen"],marker="^",s=28)
    b.set_xticks(idx,[k.replace("-","·") for k in ids])
    b.set(xlabel="Replicate and step in the published test",ylim=(100,470))
    b.legend(loc="lower right",ncol=3,frameon=False,fontsize=7)
    b.set_title("(b) Nine periods at the held-out nominal setting of 375 L/s",loc="left",fontsize=10,fontweight="bold")
    fig.savefig(path/"quebec_external.png",dpi=650,facecolor="white")
    plt.close(fig)


if __name__=="__main__":
    main()
