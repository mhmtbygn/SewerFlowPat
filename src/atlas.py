"""Observable and inferred-state diagnostics, with unobserved topology explicitly masked."""

import numpy as np, pandas as pd, json
from time import perf_counter
from . import data as d

R = d.R


def lag(a: np.ndarray, i: int) -> np.ndarray:
    """Replicate initial state for missing prehistory."""
    return a[np.maximum(0, np.arange(len(a)) - i)]


def dna(x: np.ndarray, i: int = 1) -> tuple:
    """Causal two-increment dictionary, scaled by the median absolute increment."""
    u = x - lag(x, i)
    s = np.maximum(np.median(abs(u), axis=(0, 1)), 1e-7)
    a = u / s
    b = lag(a, i)
    clip = lambda z: np.clip((z - 1) / 3, 0, 1)
    P = clip(a)
    N = clip(-a)
    p = clip(b)
    n = clip(-b)
    return np.stack(
        [P * p, N * n, p * N, n * P, np.clip((abs(a) - 5) / 4, 0, 1)], -1
    ), a


def balance(inlet, outlet, storage):
    return np.sum(inlet, axis=0) - np.sum(outlet, axis=0) - storage


def atlas() -> None:
    """Write complete dense synthetic maps and conditional field model diagnostics."""
    z = np.load(R / "inverse.npz")
    x, t, h, Q, A, r, T = [z[k] for k in "x t h Q A r T".split()]
    v = Q / A
    dx = x[1]
    dt = t[1]
    X = np.stack(
        [
            h,
            z["at"] / np.sqrt(9.81),
            z["head"] / 9.81,
            z["conv"] / 9.81,
            z["friction"] / 9.81,
        ],
        2,
    )
    layers = {}
    freq = []
    trans = []
    for i in (1, 2, 4):
        mu, a = dna(X, i)
        layers["mu" + str(i)] = mu.astype("f")
        for j, L in enumerate("HMPCF"):
            states = mu[:, :, j, :]
            dom = np.where(states.max(2) > 0, 1 + states.argmax(2), 0)
            mat = np.bincount((6 * dom[:-1] + dom[1:]).ravel(), minlength=36).reshape(
                6, 6
            )
            for s, row in enumerate(mat):
                trans.append([i, L, s, *(row / max(1, row.sum()))])
            for m, s in enumerate("UDPV" + "B"):
                b = states[:, :, m]
                on = b > 0
                entries = on.copy()
                entries[1:] &= ~on[:-1]
                freq.append(
                    [
                        i,
                        L + s,
                        on.mean(),
                        b.mean(),
                        abs(a[:, :, j])[on].mean() if on.any() else 0,
                        on.sum() / max(1, entries.sum()),
                        np.mean(b * v),
                    ]
                )
    pd.DataFrame(
        freq,
        columns="scale code frequency intensity amplitude duration_samples joint_velocity_moment".split(),
    ).to_csv(R / "dna.csv", index=False)
    pd.DataFrame(
        trans, columns="scale field from_state quiet U D P V B".split()
    ).to_csv(R / "transitions.csv", index=False)
    mu, a = dna(X)
    edge = np.diff(X, axis=1, prepend=X[:, :1])
    s = np.maximum(np.median(abs(edge), axis=(0, 1)), 1e-7)
    edge = np.tanh(edge / s)
    corner = np.tanh(a) * np.tanh(np.roll(a, -1, axis=2))
    cycle = int(round(95 / (1.15 * dt)))
    loop = np.exp(-abs(X - lag(X, cycle)) / np.maximum(X.std((0, 1)), 1e-7))
    loop[:cycle] = np.nan
    routes = np.stack([edge, corner, loop, mu[..., 4]], -1)
    # Constrain upstream lag by grid spacing and kinematic prior 0.5-2 m/s.
    delays = range(max(1, int(np.ceil(dx / 2 / dt))), int(dx / 0.5 / dt) + 1)
    wave = np.full_like(h, np.nan)
    corrs = []
    for j in range(1, len(x)):
        for i in delays:
            corr = np.corrcoef(h[i:, j], h[:-i, j - 1])[0, 1]
            corrs.append([j, i, corr])
        if len(delays):
            _, i, c = max(corrs[-len(delays) :], key=lambda w: w[2])
            wave[i:, j] = max(0, c) * np.exp(-abs(h[i:, j] - h[:-i, j - 1]) / 0.02)
    pd.DataFrame(corrs, columns="cell lag correlation".split()).to_csv(
        R / "wave.csv", index=False
    )
    fr = abs(v) / np.sqrt(9.81 * A / T)
    grad = np.gradient(v, x, axis=1)
    area = 0.5 * (h * lag(Q, 1) - Q * lag(h, 1))
    cum = np.cumsum(area, 0)
    hy = cum - lag(cum, 12) + 0.5 * (lag(h, 12) * Q - lag(Q, 12) * h)
    hy /= np.maximum(np.ptp(h, axis=0) * np.ptp(Q, axis=0), 1e-9)
    res = (
        np.gradient(Q, t, axis=0, edge_order=2)
        + z["head"]
        + z["friction"]
        + z["conv"]
        - z["src"]
    )
    bal = np.diff(Q, axis=1) + dx * 0.5 * (z["at"][:, 1:] + z["at"][:, :-1])
    mask = np.full_like(h, np.nan)
    mot = np.stack(
        [
            abs(edge[:, :, 0]),
            abs(corner[:, :, 0]),
            loop[:, :, 0],
            mu[:, :, 0, 4],
            np.tanh(abs(res - res.mean(1, keepdims=True)) / 0.001),
            mask,
            mask,
            np.exp(-abs(h - lag(h, 8)) / 0.005),
            mu[:, :, 0, 2],
            wave,
            np.tanh((-grad).clip(0) / 0.01),
            np.tanh(grad.clip(0) / 0.01),
            np.tanh(abs(hy)),
            np.exp(-abs(a[:, :, 0] - dna(X, 4)[1][:, :, 0])),
            np.exp(-abs(fr - 1) / 0.1),
            np.c_[np.full(len(t), np.nan), np.exp(-abs(bal) / 1e-10)],
        ],
        axis=-1,
    )
    mot[:8, :, 7] = np.nan
    mot[:12, :, 12] = np.nan
    np.savez_compressed(
        R / "atlas.npz",
        motifs=mot.astype("f"),
        routes=routes.astype("f"),
        Fr=fr,
        fields=X,
        **layers,
    )
    assert np.nanmin(mot) >= 0 and np.nanmax(mot) <= 1
    # fixed uncertainty box for the uniform-flow branch and an interval breakpoint membership
    rows = []
    for k in "EG":
        a = pd.read_csv(R / f"predictions_{k}.csv.gz")
        hh = a.h.values
        par = json.loads((R / f"params_{k}.json").read_text())
        n = d.rough[k] * np.exp(-par["beta"]["0"][0])
        if par["mask"] != 0:
            continue
        st = perf_counter()
        for _ in range(10):
            area, rad, _ = d.geo(hh, k)
            v = rad ** (2 / 3) * np.sqrt(d.slope[k]) / n
            q = v * area * 1000
        us = (perf_counter() - st) * 1e5 / len(hh)
        assert np.allclose(v, a.v_Omega, atol=1e-7)
        lower = v / 1.1
        upper = v / 0.9
        br = a.br.values
        # conservative saturation envelopes when |depth change| can differ by 2 mm
        ml = np.maximum(0, br - 0.002 / 0.015)
        mu = np.minimum(1, br + 0.002 / 0.015)
        pd.DataFrame(
            dict(
                time=a.iloc[:, 0],
                fixed_h_lower=lower,
                fixed_h_upper=upper,
                break_lower=ml,
                break_upper=mu,
                uniform_friction=n**2 * v * v / rad ** (4 / 3),
                local_state="conditional",
            )
        ).to_csv(R / f"cert_{k}.csv.gz", index=False, float_format="%.8g")
        rows.append(
            [
                k,
                n,
                us,
                np.mean(abs(a.closure)),
                np.median(abs(a.closure)),
                np.quantile(abs(a.closure), 0.95),
                np.mean((a.v >= lower) & (a.v <= upper)),
                np.mean(abs(a.v - a.v_Omega)),
                np.sum(hh / d.D[k] >= 0.5),
            ]
        )
    pd.DataFrame(
        rows,
        columns="site n_eff batch_us closure_MAE closure_median closure_q95 box_hit v_MAE high_n".split(),
    ).to_csv(R / "audit_summary.csv", index=False)
    # Real network connectivity, no assignment of pseudo measurements.
    seg = d.inp.split("[CONDUITS]")[1].split("[")[0]
    links = [
        s.split()[:5]
        for s in seg.splitlines()
        if s.strip() and not s.strip().startswith(";")
    ]
    pd.DataFrame(links, columns="name inlet outlet length n".split()).to_csv(
        R / "network.csv", index=False
    )
