# WASHTREET external test: protocol fixed before any wash-off test was scored

Written 2026-12-14, before any model output was computed on the wash-off tests. Only the six
hydraulic tests (HY01–HY06) were opened for model building. The wash-off tests (ST01–ST30) are read
only by the final evaluation script, once.

## Data
WASHTREET (Naves et al., Zenodo 10.5281/zenodo.3935914, CC BY 4.0), CITEEC, Universidade da Coruña.
Full-scale 36 m² street with rainfall simulator, two gully pots and five pipes.
Trunk: pipe 4 (D = 190 mm, L = 1.23 m, slope 0.58 %) and pipe 5 (D = 190 mm, L = 2.93 m, slope 0.52 %).
Depth sensors S5 (pipe 4, 0.63 m) and S6 (pipe 5, 1.00 m), 5 Hz; outlet discharge Q_Outlet, 2 Hz,
measured by a separate ultrasonic instrument at the pipe-system outlet.

## Scope decision (from the hydraulic tests only)
In the "GP" configuration the trunk carried at most about 0.03 L/s on the plateau and the trunk
depths stayed within a few millimetres of the sensor noise; in the "O" configuration the trunk carried
0.12–0.24 L/s. The external test therefore uses the "O" configuration:
training = HY02_30_O, HY04_50_O, HY06_80_O; test = the 15 wash-off tests whose names end in "_O".
GP tests are excluded by design, for every method.

## Target and gauge
Primary gauge S6 (pipe 5). Target: outlet discharge (L/s), the independent reference.
Secondary: implied section-mean velocity v = Q / A(h), reported only where h ≥ 5 mm.

## Preprocessing (identical for all methods)
1 s means of depth and flow; depth smoothed by a causal 10 s moving average; negative depths set to 0;
records with h < 1 mm or missing flow are not scored. No future value is used.

## Methods
1. Reference Manning, n = 0.010 (assumed smooth pipe; the facility description gives no n).
2. Calibrated Manning: one scale fitted by least squares on discharge in the training tests.
3. Power-law rating Q = a h^b fitted on the training tests.
4. Random forest on the causal S6 depth history (current depth and lags 1–16 s).
5. Boosting on the motif inputs without the anchor.
6. SewerFlowPat-Ω XAI: scaled Manning anchor times exp(clip(g, −1.2, 1.2)); g = boosted trees,
   depth 3, learning rate 0.05, at least 50 records per leaf, weights Q² (Lemma 2 for discharge).
   Motif families at laboratory time scale: geometry (h/D, R/D, T/D); edge (level change over 2, 5, 15,
   45 s); peak (height above the 30 s and 120 s minimum, depth below the 30 s and 120 s maximum);
   break (largest 1 s step in 10 s, step standard deviation in 30 s); mass (area change over 5 and
   30 s); Diamond (S5 minus S6 depth). Families and the number of trees are chosen by leave-one-
   training-test-out cross-validation with the physics-first forward rule (admit a family only if the
   mean validation discharge NRMSE falls by at least 1 %).
7. Intervals: 90 % split-conformal, log residuals from the leave-one-test-out predictions of the
   training tests, regime cells falling / steady / rising (5 s level change, threshold = 75th
   percentile of its absolute value in training).

## Evaluation (run once)
Per test and pooled: discharge RMSE, NSE, KGE, event volume error (%), peak discharge error (%),
velocity RMSE where h ≥ 5 mm, interval coverage and width. Paired comparison over the 15 tests:
per-test RMSE difference, Wilcoxon signed-rank test with Holm correction, test-bootstrap 95 % interval.

## Amendment before scoring (2026-12-14, no wash-off result computed yet)
Seven of the fifteen "_O" wash-off folders contain only the note "Experiment not performed"
(ST04, ST06, ST08, ST14, ST16, ST18, ST28). The test set is therefore the eight performed "_O"
experiments: ST02, ST10, ST12, ST20, ST22, ST24, ST26, ST30. Development result frozen before
scoring: geometry family only, 10 trees (results/washtreet/development.json).


## Archival clarification, 17 December 2026 (after scoring)

The pre-scoring amendment above is reproduced as recorded. The published experiment list in Naves et al. (2020), Table 3, identifies ST16_50_D3_O as an outlet experiment. ST04, ST06, ST08, ST14, ST18 and ST28 are listed as unperformed. No processed depth–flow pair for ST16 could be verified from the supplied analysis package. Eight experiments contributed to the published comparison. When original inputs are supplied, the revised reader inventories the presence of both processed files and matches the eight scored IDs. See Appendix S13 and https://doi.org/10.1038/s41597-020-0384-z.
