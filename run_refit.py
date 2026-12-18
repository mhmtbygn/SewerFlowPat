"""Refit field and laboratory models in a working copy. See README for the diagnostics.

    python run_refit.py --washtreet-hydraulic <5_Hydraulic_tests> \
        --washtreet-washoff <7_Wash-off_tests> [--norway <Sewer Network Data>]

The Dübendorf and Graz archives are read from the folder named in config.yaml (key input).
Stages: (1) past-only refit of the field models and their figures (Dübendorf, Graz);
(2) blind WASHTREET test following washtreet/PROTOCOL.md; (3) general configuration check;
(4) optional scoring and sensor-health screening of the Norwegian archive. Results go to results/, figures to figures_omega/.
"""
import argparse
import json
import subprocess
import sys
import time
from pathlib import Path


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--washtreet-hydraulic", required=True)
    ap.add_argument("--washtreet-washoff", required=True)
    ap.add_argument("--norway", default=None)
    ap.add_argument("--skip-field", action="store_true", help="reuse the stored field refit")
    a = ap.parse_args()
    t0, log = time.perf_counter(), {}
    if not a.skip_field:
        subprocess.run([sys.executable, "run_field.py"], check=True)  # reads config.yaml for the field archives
        log["field_refit_s"] = time.perf_counter() - t0
    from src import washtreet, washtreet_fig, external_checks
    washtreet.develop(Path(a.washtreet_hydraulic))
    washtreet.evaluate(Path(a.washtreet_hydraulic), Path(a.washtreet_washoff))
    washtreet_fig.make()
    print(external_checks.general_check(Path(a.washtreet_hydraulic), Path(a.washtreet_washoff)).round(4).to_string())
    if a.norway:
        from src import norway
        norway.run(Path(a.norway))
        print(external_checks.norway_screening(Path(a.norway)).round(3).to_string())
    log["total_s"] = time.perf_counter() - t0
    Path("results/run_refit_log.json").write_text(json.dumps(log, indent=1))


if __name__ == "__main__":
    main()
