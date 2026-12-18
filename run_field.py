"""Refit the single-gauge model with past-only gap handling and regenerate its outputs."""
import os, json, time
for s in ["OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS"]:
    os.environ[s] = "2"
from pathlib import Path
import yaml, pandas as pd
from src import data as d, omega_field, omega_figures
cfg = yaml.safe_load(open("config.yaml"))
d.load(Path(cfg["input"]))
t = time.time()
pd.concat([omega_field.hyper_search(k, cfg) for k in "EG"]).to_csv("results/omega_hyper_validation.csv", index=False)
for k in "EG":
    info = omega_field.run_site(k, cfg)
    print(k, json.dumps({a: info[a] for a in ["hyper", "families", "n_trees", "effective_n"]}), flush=True)
omega_figures.make()
print("done", round(time.time() - t, 1))
