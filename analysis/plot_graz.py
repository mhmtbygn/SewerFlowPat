"""Figure with event loads and the original calibration grabs."""
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import pandas as pd

root = Path(__file__).resolve().parents[1]/"results/graz_events"
spill = pd.read_csv(root/"graz_spill_events.csv").query("eligible and crest_m==0.90")
pairs = pd.read_csv(root/"graz_grab_pairs.csv").dropna(subset=["probe_utc"])
fig, ax = plt.subplots(2,1,figsize=(6.35,5.95), constrained_layout=True)
plt.rcParams.update({"font.size":9})
dark, teal, rust = "#173847", "#14796d", "#ae542d"
for a in ax:
    a.spines[["right","top"]].set_visible(False)
    a.grid(axis="y",color="#dfe5e5",linewidth=.6)
    a.set_axisbelow(True)
for keep, name, color, marker in [(True,"Hydraulic time coverage ≥90%",teal,"o"),
                                  (False,"Hydraulic time coverage <90%",rust,"^")]:
    sample = spill[spill.hydraulic_support.ge(.90).eq(keep)]
    ax[0].scatter(pd.to_datetime(sample.start_utc, utc=True),sample.cod_local_kg,
                  label=name,s=23,marker=marker,c=color,linewidth=0)
ax[0].set(title="(a)  Overtopping at the 0.90 m crest",ylabel="COD-equivalent mass (kg)",ylim=(0,1490))
ax[0].xaxis.set_major_locator(mdates.MonthLocator(bymonth=[1,7]))
ax[0].xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))
ax[0].legend(loc="upper right",frameon=False,fontsize=8)
ax[1].scatter(pairs.lab_mean,pairs.factory,s=20,facecolors="none",edgecolors=rust,
              linewidth=.8,label="Factory calibration")
ax[1].scatter(pairs.lab_mean,pairs.local,s=14,c=teal,alpha=.78,label="Local calibration")
upper = max(pairs[["lab_mean","factory","local"]].max())*1.08
ax[1].plot([0,upper],[0,upper],"--",linewidth=.8,c=dark,label="1:1")
ax[1].set(xlim=(0,upper),ylim=(0,upper),xlabel="Grab-sample mean COD (mg/L)",
          ylabel="Probe COD equivalent (mg/L)",title="(b)  Paired grab samples and probe readings")
ax[1].legend(loc="upper left",frameon=False,fontsize=8)
for a in ax:
    a.title.set_fontsize(10)
    a.title.set_fontweight("bold")
fig.savefig(root/"graz_overflow.png",dpi=650,facecolor="white")
