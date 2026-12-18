# Norwegian sewer site: protocol fixed before the test period was scored

Data: "Sewer Network Data" (Inflow_Sewer, Outflow_Sewer, Precipitation_data), B-WaterSmart sewer
network data (Mohan Doss et al., NTNU/NMBU/SINTEF). Source: https://doi.org/10.5281/zenodo.14001028 (CC BY 4.0). Site instrumentation history remains to be confirmed. 5-min depth, velocity and discharge at two meters; 1-min precipitation;
31 Dec 2022 – 25 Jun 2024.

Geometry inferred before modelling from the instrument's own area A = Q/V: inflow pipe D = 0.160 m
(median absolute log error 1.2 %), outflow pipe D = 0.187 m (0.3 %). The outflow meter is surcharged
(h > D) for more than a quarter of the records, so the inflow meter is the gauge; the outflow level is
its second (Diamond) sensor. Anchor slope and roughness are nominal (S = 0.01, n = 0.013); the fitted
anchor scale absorbs both.

Partitions (chronological): fit 1 Jan – 31 Aug 2023; selection 1 Sep – 30 Nov 2023;
calibration 1 Dec 2023 – 31 Jan 2024; test 1 Feb – 25 Jun 2024.
Scored records: free-surface depth 5 mm ≤ h ≤ 0.9 D with a finite recorded velocity (all methods).
Training uses records with velocity above 0.02 m/s (log target).

Model, families (geometry, edge, peak, break, return, mass, rain, Diamond), hyperparameter grid,
forward distillation (1 %), conformal cells (falling/steady/rising × rain/no rain in the last hour)
and comparators exactly as for Graz and Dübendorf; comparators: calibrated Manning, power-law
rating, random forest and gradient boosting on 17 depth lags, boosting on motif inputs without anchor.
The test partition is scored once.

Post-scoring note: the test failed (velocity NSE −173.81, coverage 0.89%). It was excluded from the primary comparable analysis only after scoring. Retain all outputs.
