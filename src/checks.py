import numpy as np, pandas as pd
from . import data as d
from .inverse import inverse, roots, mass
from .analysis import metrics

R = d.R


def extras() -> None:
    """Additional diagnostics. Never reselect the field model from these outputs."""
    out = []
    for n, m in [(17, 41), (33, 81), (65, 161), (129, 321)]:
        out.append(inverse(n, m))
    pd.DataFrame(out).to_csv(R / "refinement.csv", index=False)
    z = np.load(R / "pipe.npz")
    ext = tuple(z[k] for k in ("x", "t", "h", "q", "v"))
    rows = []
    for sig in [0.0005, 0.002]:
        for seed in range(2026, 2036):
            for weak, adaptive, even in [
                (False, False, False),
                (True, False, False),
                (True, True, False),
                (False, False, True),
                (True, False, True),
            ]:
                rows.append(
                    dict(
                        even=even,
                        **inverse(
                            external=ext,
                            noise=sig,
                            seed=seed,
                            weak=weak,
                            adaptive=adaptive,
                            even=even,
                        ),
                    )
                )
    both = pd.DataFrame(rows)
    both[~both.even].to_csv(R / "pipe_noise.csv", index=False)
    both[both.even].to_csv(R / "pipe_even.csv", index=False)
    # rank-deficient b and uncertainty in a linear projection
    B = np.array([[1.0, -1], [-1, 1]])
    b = np.array([0.2, -0.18])
    p, Z, e = mass(B, b)
    pd.DataFrame(dict(reported=b, compatible=B @ p, correction=B @ p - b)).to_csv(
        R / "compatibility.csv", index=False
    )
    out = []
    for a, b, c in [
        (1, -3, 2),
        (1, -2, 1),
        (1, 0, 1),
        (0, 2, -1),
        (0, 0, 0),
        (0, 0, 1),
        (1, 0, -1),
        (1, -2, 1 - 1e-6),
        (1, -2, 1 + 1e-6),
    ]:
        kind, sol = roots(a, b, c)
        for q in sol or [np.nan]:
            out.append([a, b, c, kind, q, abs(2 * a * q + b), q >= 0 if sol else None])
    pd.DataFrame(out, columns="a b c kind q sensitivity forward".split()).to_csv(
        R / "roots.csv", index=False
    )
    tab = []
    eff = []
    for k in "EG":
        a = pd.read_csv(R / f"predictions_{k}.csv.gz", index_col=0, parse_dates=True)
        for col in a.filter(like="effect"):
            eff.append(
                [
                    k,
                    col,
                    a[col].mean(),
                    a[col].abs().mean(),
                    a[col].abs().quantile(0.95),
                ]
            )
        for nm in [c for c in ["CalM", "Omega", "Full", "Forest", "FrictionNN"] if "v_" + c in a]:
            vel = 1000 * a.A * (a["v_" + nm] - a.v)
            delta = -a.closure
            tab.append(
                [
                    k,
                    nm,
                    np.mean(vel**2),
                    np.mean(delta**2),
                    2 * np.mean(vel * delta),
                    np.mean((a["q_" + nm] - a.q) ** 2),
                ]
            )
        if k == "G":
            ev = pd.read_csv(
                d.raw / "g/evaluations/precipitation_events.csv", index_col=0
            )
            rows = []
            for j, x in ev.iterrows():
                y = a.loc[
                    pd.Timestamp(x.start).tz_localize(None) : pd.Timestamp(
                        x.end
                    ).tz_localize(None)
                ]
                if len(y) < 2:
                    continue
                for nm in [c for c in ["CalM", "Omega", "Full", "Forest", "FrictionNN"] if "v_" + c in a]:
                    for u in ["v", "q"]:
                        rows.append(
                            dict(
                                event=j,
                                start=x.start,
                                end=x.end,
                                method=nm,
                                target=u,
                                **metrics(y[u].values, y[u + "_" + nm].values),
                            )
                        )
            pd.DataFrame(rows).to_csv(R / "events.csv", index=False)
    pd.DataFrame(eff, columns="site effect signed absolute abs_q95".split()).to_csv(
        R / "effects.csv", index=False
    )
    tab = pd.DataFrame(
        tab, columns="site model velocity_term closure_term cross total".split()
    )
    assert np.allclose(tab.iloc[:, 2:5].sum(1), tab.total, rtol=2e-6)
    tab.to_csv(R / "decomposition.csv", index=False)
    # Downstream length, roughness and invert diagnostics from the actual SWMM input.
    p = pd.read_csv(R / "network.csv")
    j = d.inp.split("[JUNCTIONS]")[1].split("[")[0]
    elev = {
        a.split()[0]: float(a.split()[1])
        for a in j.splitlines()
        if a.strip() and not a.startswith(";")
    }
    p["S"] = (p.inlet.map(elev) - p.outlet.map(elev)) / p.length
    p.to_csv(R / "network.csv", index=False)


def paired_noise() -> None:
    """Paired differences with identical perturbations within each seed."""
    from scipy.stats import wilcoxon

    rows = []
    rng = np.random.default_rng(2026)
    for lab, file in [("wave", "inverse"), ("pipe", "pipe_noise")]:
        x = pd.read_csv(R / (file + ".csv"))
        for sig in [0.0005, 0.002]:
            y = x[(x.noise == sig) & (x.contrast == 1)]
            b = y.pivot(index="seed", columns=["weak", "adaptive"], values="v_rmse")
            for case, key in [("Point", (False, False)), ("Adaptive", (True, True))]:
                z = (b[(True, False)] - b[key]).values
                ci = np.quantile(rng.choice(z, (10000, len(z))).mean(1), [0.025, 0.975])
                rows.append(
                    [
                        lab,
                        sig,
                        case,
                        len(z),
                        z.mean(),
                        *ci,
                        (z < 0).sum(),
                        wilcoxon(z).pvalue,
                    ]
                )
    b = pd.DataFrame(
        rows, columns="scenario sd comparator n mean_delta lo hi wins p".split()
    ).sort_values("p")
    b["Holm"] = (b.p * np.arange(len(b), 0, -1)).cummax().clip(upper=1)
    b.to_csv(R / "noise_stats.csv", index=False)
    # Observed same-millimetre ambiguity within held-out instrument records.
    for k in "EG":
        a = pd.read_csv(R / f"predictions_{k}.csv.gz", index_col=0)
        tab = a.groupby(a.h.round(3)).v.agg(
            n="size",
            median="median",
            p05=lambda x: x.quantile(0.05),
            p95=lambda x: x.quantile(0.95),
        )
        tab["span"] = tab.p95 - tab.p05
        tab.to_csv(R / f"conditional_{k}.csv")
