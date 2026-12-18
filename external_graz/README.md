# Source records and interpretation

## Graz-West R05, Austria

Pichler M, Hofer T, Gamerith V, Gruber G. [Data edition](https://doi.org/10.5281/zenodo.15783832).
The [data descriptor](https://doi.org/10.3390/data11030045) describes sensor locations, calibration,
the chamber and the overflow. Use the source ZIP unmodified. Hydraulic clocks in the spill files
were normalized to UTC. Historic model partitions and the rainfall-window outputs retain the
source fixed UTC+01:00 clock even in summer.

- The archived inlet model estimates inlet velocity and its discharge is calculated from mapped inlet area. Rain-window predictions are compared to logged inlet discharge.
- For R05 overflow mass, only downstream logged overflow discharge is used. Concentration is represented by the local chamber probe. The locally calibrated and the factory COD-equivalent signals are compared on identical valid intervals.
- `PROTOCOL.md` states the original six-hour zero-flow rule. `ADDENDUM.md` states the subsequent crest screen, fixed before mass was calculated. Zero flow was allowed mathematically in the integration; no zero-flow records occurred above either crest.
- The stringent hydraulic-time restriction in `graz_endpoint_check.json` is an additional sensitivity. The COD-equivalent estimates have incomplete observation support and are not annual or complete-event loads.

## Fehraltorf, Switzerland

[Observatory article](https://doi.org/10.5194/essd-18-5187-2026) ·
[2019–2021 field observations](https://doi.org/10.25678/00091Y) ·
[companion network and structure inventory](https://doi.org/10.25678/000991).
The metadata in `fehraltorf_station_metadata.csv` are attributed to the dataset authors.
The network excerpt in `fehraltorf_network_check.csv` is derived from the published
`swmm_mdl_fehraltorf_qinobs_rev/faf.inp`. The small companion calibration series
for F02 and F03 end in April 2020 and contain no matching 2021 head record.

At Bahnhofstrasse, F10 and F07 are on separate nodes with assigned lateral runoff,
so equivalence during a rainfall event was unverified. At Venturi 138a an independent
ultrasonic level sensor and a utility-derived flow series are documented. The adjacent
0.40 m pipes cannot by themselves establish the surveyed Venturi approach geometry or
stage datum. Time-coincident measurements, those survey details and the rating are
needed to interpret a future comparison. The field scores for 2021 remain unassigned.

With an existing local yearly database, the following read-only command extracts the two
candidate hydraulic signals and available rainfall variables from four stations. It
prints row counts by source and variable, including zero counts. The resulting CSV
retains units and clock strings as stored. Attribute definitions and time basis should
be checked in the source before alignment. The command does not establish station
eligibility or produce predictions.

```bash
python analysis/export_uwo_subset.py existing_year.sqlite uwo_subset.csv.gz
```
