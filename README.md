# SewerFlowPat-Ω XAI

An open, physics-anchored and explainable soft sensor that turns a sewer **level record** into
**section-mean velocity**, **discharge**, a **nominal 90% interval** and a **model explanation**.

The estimate is a calibrated Manning velocity of the measured cross-section multiplied by a bounded,
learned correction:

    v_hat = s · v_Manning(h) · exp(clip(g, −1.2, 1.2)),     Q_hat = A(h) · v_hat

for valid free-surface observations. The learned velocity factor lies between exp(−1.2) and exp(1.2).
A state-gated configuration combines several bounded corrections with convex, state-dependent
weights, a local scale and an instrument-consistent area factor (Section 4 below).

Authors: Sengul Dogan, Mustafa Yegin, Neslihan Canakci Durmus, Barbaros Durmus, Ozge Hanay,
Mehmet Baygin, Turker Tuncer. Contact: turkertuncer@firat.edu.tr

This repository holds source code only. Stored outputs (`results/`), figures and fitted model files
are not part of it: the scripts below write them into the working copy.

| Item | Value |
|---|---|
| Language | Python ≥ 3.11 |
| Dependencies | NumPy, pandas, SciPy, scikit-learn, Matplotlib (see requirements.txt; exact versions in requirements-lock.txt) |
| Hardware | any 64-bit computer; results produced on 2 CPU cores, no GPU, 8 GB RAM |
| Licence | MIT (see LICENSE) |
| Citation | CITATION.cff |
| Repository | https://github.com/mhmtbygn/SewerFlowPat |

Run every command from the package root with the root on the import path
(`export PYTHONPATH=$PWD`).

## 1. Use it at your own sewer (general configuration)

The general configuration needs a depth record, the section shape, the slope, a reference Manning n
and a short calibration period with reference velocity (or discharge).

```bash
python -m pip install -r requirements.txt
# exact environment (Python 3.13.18):
# python -m pip install -r requirements-lock.txt

# calibration file: columns time, h (m) and v (m/s) or q (L/s)
python sewerflowpat_general.py fit --input calib.csv --diameter 1.0 --slope 0.0015 \
       --manning-n 0.013 --model my_site.pkl
#   non-circular section:  --section section.csv   (columns depth_m, width_m)

# new level data: columns time, h (m)
python sewerflowpat_general.py predict --input levels.csv --model my_site.pkl --output estimates.csv
```

Output columns include `v_hat, v_lo, v_hi, q_hat_Ls, q_lo_Ls, q_hi_Ls, anchor_v, factor, regime, status`.
Input depths must be in metres. A tabulated profile starts at zero depth and gives nonnegative
widths. The perimeter calculation assumes a centred, symmetric cross-section. Missing, nonpositive
and full or surcharged depths receive status flags and missing estimates. The correction is kept
only if it beats the scaled Manning anchor by at least 1% on a chronological selection block.
Calibrate on several events if possible: a single-event calibration gives poor interval coverage.

## 2. Use the field models (Dübendorf, Graz)

The field models are produced by `run_field.py` from the source archives of Section 6.

```bash
python predict.py --site G --input my_levels.csv --output estimates.csv   # columns time, h [, c, o, rain_60]
python predict.py --site G --input my_levels.csv --output estimates.csv --explain
```

The stored calibrations are specific to their gauges. Use timestamps on the native 1 min (E) or
3 min (G) grid. At Graz, c and o are secondary levels in metres and rain_60 is the rainfall of the
preceding hour in mm. `--explain` adds exact grouped log-correction contributions. Load only
estimator files that you produced yourself.

## 3. Tests and checks

The `verify*.py` checks read the outputs written by the runs of Sections 4–6.

```bash
python run_tests.py            # unit and regression tests (regression tests are skipped until results/ exists)
python verify.py               # stored errors, conditional estimates and figure pairs
python verify_field.py         # bound, coverage, worked examples, prefix invariance
python verify_replay.py        # temporal replay and grouped attributions
```

## 4. Adaptive calibration and commissioning replay

`src/adaptive.py` holds the gate, the area factor and three interval calibrations.
`adaptive_replay.py` evaluates them on the later half of the scored field records. Everything used
in a scored block (tuned learners, gate weights, area factor, acceptance decision, interval
calibration) is estimated on records that precede the block. Five learners are tuned with the same
budget of 20 random configurations.

```bash
python adaptive_replay.py                 # 466 s on two cores with stage-1 tuning (430 s of it for 600 tuning trials)
python adaptive_replay.py --dry-run       # the same procedure inside the first half only
python analysis/adaptive_summary.py       # summary tables of the replay
python analysis/plot_adaptive.py          # replay figure
python analysis/motif_conditions.py       # conditions under which the input families help
python analysis/xai_adaptive_examples.py  # decomposition of three deployed estimates
python analysis/shapley_reference.py      # reference sensitivity of grouped Shapley values
python analysis/gate_vs_pooled.py         # state-dependent versus pooled weights, day level
```

`adaptive/PROTOCOL.md` is the analysis plan and `adaptive/PROTOCOL.sha256` holds the digests of the
plan and of the two code files as distributed. The replay writes to `results/adaptive/`: the scored estimates
(`predictions.csv.gz`), pooled and block scores, acceptance decisions, gate weights, area-factor
nodes, interval scores, day-level paired comparisons, Graz event scores and the complete tuning log
(`hpo.csv`, `chosen.csv`). A repeated run reproduces the same estimates.

The replay is a retrospective temporal analysis, not an independent site.

## 5. Other analyses on the field records

```bash
python analysis/storm_and_ceiling_analysis.py   # high-variation windows and output-limit check
python analysis/field_diagnostics.py            # hydraulics, coverage, volume and state transitions
python analysis/general_field_check.py          # general configuration on the field records
python analysis/field_figures.py
python analysis/external_and_volume.py          # Québec interceptor and Graz volume components
python analysis/replay_precision.py
python analysis/plot_quebec.py
python temporal_replay.py                       # expanding-window replay with attributions
python block_audit.py                           # block calibration and local explanations
python replay_stability.py                      # three-window selection sensitivity
```

Outputs are written to `results/hydraulics/`, `results/quebec/`, `results/storms/`,
`results/replay/`, `results/block_audit/` and `results/stability/`. The Québec plateau means,
the split rule and the transcription check are in `external_quebec/`.

## 6. Analyses that need the source archives

- Dübendorf field records, [Rieckermann et al.](https://doi.org/10.5281/zenodo.15285007)
- Graz-West R05 archive, [Pichler et al.](https://doi.org/10.5281/zenodo.15783832)
- WASHTREET, [Naves et al.](https://doi.org/10.5281/zenodo.3935914)
- Norwegian sewer records, [Mohan Doss et al.](https://doi.org/10.5281/zenodo.14001028)

Place the Dübendorf and Graz ZIPs under `data_raw/` or change the input directory in `config.yaml`.
File lists and checksums of the source data are in `data_manifest/sha256.csv`.

```bash
python run_refit.py --washtreet-hydraulic "/path/5_Hydraulic_tests" \
                    --washtreet-washoff "/path/7_Wash-off_tests" \
                    --norway "/path/Sewer Network Data"

export GRAZ_ZIP=/path/to/data-set.zip      # MD5 307525c96633e977e144357e014acfc8
python analysis/spill_load.py "$GRAZ_ZIP"         # COD-equivalent mass at the R05 overflow
python analysis/check_spill.py "$GRAZ_ZIP"
python analysis/graz_rain_replay.py "$GRAZ_ZIP"   # published rain windows at the inlet
python analysis/plot_graz.py
```

The refit writes fitted models and results into the working copy. `external_graz/` holds the analysis plans for the Graz
overflow and rain-window analyses, the Fehraltorf station screening and a selective export routine
for an existing local database of that observatory.

## 7. Limits

The field velocities were reported by the instruments themselves. No independent site with a
surveyed section and a separate reference flow has been scored. The area factor reproduces the
discharge conversion of the meter and cannot detect an error in it. Overflow mass is calculated
from logged overflow discharge, not from estimated discharge.
