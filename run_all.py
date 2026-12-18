"""Single command for checks, solvers, field evaluation and graphics."""

import os

for s in [
    "OPENBLAS_NUM_THREADS",
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
]:
    os.environ[s] = "1"
import argparse, importlib.util, sys, unittest, time, resource, platform, importlib.metadata, json
from pathlib import Path
import yaml
from src import data, swmm, inverse, field, atlas, checks


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--mode", choices=["smoke", "full"], default="full")
    args = parser.parse_args()
    cfg = yaml.safe_load(Path(args.config).read_text())
    for folder in ["results", "figures", "data_manifest", "cache"]:
        Path(folder).mkdir(exist_ok=True)
    tic = time.perf_counter()
    stages = {}

    def step(name, fn, *a):
        t = time.perf_counter()
        print("Start", name, flush=True)
        fn(*a)
        stages[name] = time.perf_counter() - t

    with open("results/tests.log", "w") as log:
        r = unittest.TextTestRunner(stream=log, verbosity=2).run(
            unittest.defaultTestLoader.discover("tests")
        )
        if not r.wasSuccessful():
            raise AssertionError("See tests.log")
    if args.mode == "smoke":
        print("Smoke OK", r.testsRun)
        return
    step("load", data.load, Path(cfg["input"]))
    step("audit", data.audit)
    step("analytical", inverse.validate)
    step("pipe", swmm.pipe)
    step("network", swmm.simulate)
    step("field", field.both, cfg)
    step("atlas", atlas.atlas)
    step("diagnostics", checks.extras)
    step("paired", checks.paired_noise)
    from src import figures

    step("figures", figures.make)
    from src import omega_field, omega_figures
    import pandas as pd

    def grid():
        pd.concat([omega_field.hyper_search(k, cfg) for k in "EG"]).to_csv(
            "results/omega_hyper_validation.csv", index=False)

    step("omega_xai_validation_grid", grid)
    step("omega_xai_sites", lambda: [omega_field.run_site(k, cfg) for k in "EG"])
    step("omega_xai_explanations_and_figures", omega_figures.make)
    info = dict(
        seconds=time.perf_counter() - tic,
        stages=stages,
        peak_rss_linux_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        platform=platform.platform(),
        python=sys.version,
        seed=cfg["seed"],
        versions={
            s: (importlib.metadata.version(s) if importlib.util.find_spec(s.replace("-", "_").replace("scikit_learn","sklearn").replace("swmm_toolkit","swmm").replace("PyYAML","yaml")) else "absent")
            for s in [
                "numpy",
                "pandas",
                "scipy",
                "scikit-learn",
                "matplotlib",
                "torch",
                "swmm-toolkit",
                "PyYAML",
            ]
        },
    )
    Path("results/runtime.json").write_text(json.dumps(info, indent=2))
    print("Full run complete", info)


if __name__ == "__main__":
    main()
