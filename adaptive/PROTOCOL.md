# Commissioning replay of the state-gated configuration: analysis plan

Fixed on 18 December 2026, before any record of the scored blocks was used by the procedure
described here. The digest of this file and of the two code files is stored in `PROTOCOL.sha256`.

## Status of the data

The 103,550 scored field records (Dübendorf 16,562; Graz 86,988) were inspected in earlier
analyses of this study. Aggregate errors of the frozen estimators over the full series were known
when this plan was written. The replay is therefore a retrospective temporal analysis. It is not
an independent site and not a blind test of the frozen estimators. Only the quantities that are
estimated in the replay (tuned learners, gate weights, area factor, acceptance decision, interval
calibration) are held out from the scored blocks.

## Blocks

Records of each site are ordered in time, n rows. The scored blocks are rows [n/2, 2n/3),
[2n/3, 5n/6) and [5n/6, n), the block limits already used for the temporal replay of the study.
For a block that starts at row `end`, the commissioning period is rows [0, end) and is divided as

- stage 1, rows [0, 0.50 end): tuned learners (fit on the first 75%, selection on the last 25%,
  refit on the whole stage with the selected configuration);
- stage 2, rows [0.50 end, 0.75 end): area factor and gate weights;
- stage 3, rows [0.75 end, end): acceptance decision and interval calibration.

Design choices were examined only inside the first half of each series (`--dry-run`). Two dry
runs were made. After the first, the range guard, the offset, the shrinkage and the two-window
acceptance against the geometry-only default replaced a single-window choice among all experts.

## Estimators

Frozen estimators (no refit): calibrated Manning, geometry only, selected motifs, all motifs.
Tuned learners (stage 1): refit geometry and refit motifs (bounded log correction of the frozen
anchor, squared-velocity weights), random forest, gradient boosting and a multilayer perceptron
(direct velocity). Every tuned learner receives the same budget of 20 random configurations from
the grids in `adaptive_replay.py`, the same rows, the same inputs (geometry inputs for refit
geometry, all archived motif inputs otherwise), the same selection loss J (Eq. 20 of the article)
and seed 2026. A power-law rating v = a h^b is fitted on stage 1 without tuning.

State gate: experts are the three frozen corrections and the two refit corrections. Outside the
depth range of stage 1 a refit correction is replaced by the frozen geometry-only correction
(range guard). The state cell is the archived regime cell (falling, steady or rising level over
15 min; at Graz also rain in the preceding hour) crossed with a depth band (above or below the
stage-2 median depth). One local log-scale offset b (|b| <= 0.25) and pooled convex weights are
estimated on stage 2 by weighted least squares on the probability simplex in log-correction
space, with row weights 0.5 v^2 / mean(v^2) + 0.5 Q^2 / mean(Q^2). In each cell with n >= 200
stage-2 rows, cell weights are estimated in the same way and shrunk towards the pooled weights
by n / (n + 1000). Smaller cells use the pooled weights. The combined log correction is clipped
at +/-1.2, the bound of the experts.

Area factor: kappa(h) is the median of Q / (1000 A(h) v) in stage-2 depth deciles with at least
200 rows, interpolated linearly between decile median depths and held constant beyond them.
Instrument-consistent discharge is min(1000 kappa(h) A(h) v_hat, Q_range), with Q_range = 2,500 L/s
at Graz (documented analogue output range) and no limit at Dübendorf. The same kappa and limit
are applied to every method. Discharge with the mapped area alone is reported beside it.

Acceptance: stage 3 is divided into two windows of equal length. The gate is deployed if its
loss J (instrument-consistent discharge) is at least 1% below that of the frozen geometry-only
correction in both windows. Otherwise the frozen geometry-only correction is deployed. The
deployed estimate is called "Adaptive". The gate itself and the pooled-weight combination are
also reported. Instrument-consistent discharge is used for the deployed estimate in both cases.

## Intervals (target 90%)

Scores are absolute log residuals of the deployed estimate on stage 3, separately for velocity
and for instrument-consistent discharge.

1. State cells: split-conformal order statistic per archived regime cell (pooled below 50 rows).
2. Block-wise: three-hour blocks with at least 20 rows; in each block the smallest score that
   covers 90% of the block; half-width = the ceil(0.9 (B + 1))-th smallest block value. If the
   rank exceeds B, the largest block value is used and the attained level B / (B + 1) is stated.
3. Monitored mode: six-hour batches; half-width = quantile at level 1 - a_b of the scores observed
   in the preceding seven days; a_(b+1) = a_b + 0.02 (0.1 - miss share of batch b), clipped to
   [0.001, 0.5]. This mode needs a reference meter and is reported separately.

The archived intervals of the selected-motif model are scored on the same rows for comparison.

## Scores

Primary: velocity RMSE and instrument-consistent discharge RMSE of "Adaptive" against "Geometry
only" over all scored rows of each site. Secondary: MAE, bias, NSE, total volume error, loss J,
mapped-area discharge, per-block scores, interval coverage, mean width and Winkler score.
Day-level paired comparison: daily RMSE (days with at least 30 rows), two-sided Wilcoxon
signed-rank test, Holm adjustment over all comparisons, 5,000 resamples of days for the mean
difference. All ten Graz records within 50 L/s of the output limit are kept in the primary scores.

Graz events: published rain windows of the evaluation year and the ten high-variation windows are
scored when they lie inside the scored blocks, with the archived eligibility flags. Volumes are
integrated over consecutive three-minute pairs only.

## Not covered

No new site is scored. Overflow mass from predicted discharge and a refit of the comparators on
the original partitions need the source archives and are outside this replay.
