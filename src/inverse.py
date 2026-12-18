"""Offline, dimensioned manufactured benchmark. Source is supplied, not inferred."""

import numpy as np, pandas as pd
from scipy.integrate import cumulative_trapezoid, solve_ivp
from scipy.optimize import least_squares
from scipy.linalg import null_space
from scipy.sparse import csr_matrix
from time import perf_counter
from .data import circle, R

g = 9.81


def mass(B: np.ndarray, b: np.ndarray) -> tuple:
    """Return compatible projection, basis and incompatibility norm."""
    q = np.linalg.lstsq(B, b, rcond=None)[0]
    return q, null_space(B), np.linalg.norm(B @ q - b)


def roots(a: float, b: float, c: float, eps: float = 1e-12) -> tuple:
    """Keep all distinct real candidates. No sign or branch chosen here."""
    if abs(a) < eps:
        if abs(b) < eps:
            return ("any" if abs(c) < eps else "none"), []
        return "linear", [-c / b]
    disc = b * b - 4 * a * c
    if disc < -eps:
        return "complex", []
    if abs(disc) <= eps:
        return "double", [-b / (2 * a)]
    z = -0.5 * (b + np.copysign(np.sqrt(disc), b))
    return "pair", [z / a, c / z]


def fields(N: int, M: int) -> tuple:
    """A travelling area wave over a ramp with exactly matched momentum source."""
    x = np.linspace(0, 60, N)
    t = np.linspace(0, 120, M)
    k = 2 * np.pi / 95
    u = 1.15
    e = 0.025
    f = k * (x - u * t[:, None])
    A = 0.18 + 0.001 * x + e * np.sin(f)
    Q = 0.12 + u * e * np.sin(f)
    H = np.linspace(0.0001, 0.9999, 100001)
    h = np.interp(A, circle(H)[0], H)
    _, r, T, *_ = circle(h)
    ax = 0.001 + e * k * np.cos(f)
    qx = u * e * k * np.cos(f)
    source = (
        -u * qx
        + 2 * Q * qx / A
        - Q**2 * ax / A**2
        + g * A * (ax / T - 0.0015)
        + g * 0.015**2 * Q**2 / (A * r ** (4 / 3))
    )
    return x, t, h, Q, source


def inverse(
    N: int = 33,
    M: int = 81,
    noise: float = 0,
    weak: bool = True,
    contrast: float = 1,
    adaptive: bool = False,
    unknown: bool = False,
    sensors: int = 0,
    seed: int = 2026,
    save: bool = False,
    external=None,
    export=None,
    even: bool = False,
) -> dict:
    """Solve the entire window with identical mass closure and a signed momentum law."""
    st = perf_counter()
    rng = np.random.default_rng(seed)
    if external is None:
        x, t, h, truth, src = fields(N, M)
        vt = truth / circle(h)[0]
    else:
        x, t, h, truth, vt = external
        h = h.copy()
        M, N = h.shape
        src = np.zeros_like(h)

    h += rng.normal(0, noise, h.shape)
    if sensors:
        ids = np.linspace(0, N - 1, sensors).round().astype(int)
        h = np.array([np.interp(x, x[ids], a[ids]) for a in h])
    A, r, T, *_ = circle(h)
    dt = t[1]
    dx = x[1]
    Dt = np.gradient(np.eye(M), dt, axis=0, edge_order=2)
    Dx = np.gradient(np.eye(N), dx, axis=0, edge_order=2)
    at = Dt @ A
    F = -cumulative_trapezoid(at, x, axis=1, initial=0)

    # Normalized nonnegative quadrature rows. W D is the discrete adjoint action.
    def W(x, c, b):
        z = np.maximum(1 - ((x - c[:, None]) / b) ** 2, 0) ** 2
        return z / z.sum(1, keepdims=True)

    centers = (
        np.array([10, 30, 50]) if not even else x[-1] * np.array([1 / 6, 0.5, 5 / 6])
    )
    X = W(x, centers, 14) if weak else np.eye(N)[np.rint(centers / dx).astype(int)]
    U = (0.8 * W(t, t, 5.0) + 0.2 * np.eye(M)) if weak else np.eye(M)
    # dimensionless sensitivity of contrasts to a fixed initial discharge
    K = g / (A * r ** (4 / 3))
    head = g * A * (h @ Dx.T - 0.0015)
    B0 = (Dt @ F + head - src) @ X.T
    WX = X @ Dx

    def regional(q, n):
        Q = q[:, None] + F
        return B0 + (Q**2 / A) @ WX.T + n**2 * (K * Q * abs(Q)) @ X.T

    def deriv(q, n):
        Q = q[:, None] + F
        return (2 * Q / A) @ WX.T + 2 * n**2 * (K * abs(Q)) @ X.T

    q0 = np.full(M, 0.11)
    S = deriv(q0, 0.015)
    ds = S.std(1)
    # observed depth break releases the increment penalty. No target in weights.
    dh = np.abs(np.diff(h.mean(1)))
    w = 1 / (1 + (dh / 0.002) ** 2)
    gain = ds / (ds + 0.01) if adaptive else np.ones(M)
    eta = np.sqrt(w) * 0.06 if adaptive else np.zeros(M - 1)

    def calc(z, jac=False):
        q = z[:M]
        n = z[-1] if unknown else 0.015
        if jac:
            D = deriv(q, n)
            J = U @ Dt
            L = J[:, None, :] + U[:, None, :] * D.T[None, :, :]
            if unknown:
                Q = q[:, None] + F
                L = np.concatenate(
                    [L, (2 * n * U @ ((K * Q * abs(Q)) @ X.T))[:, :, None]], 2
                )
            common = L.mean(1, keepdims=True)
            return csr_matrix(
                np.vstack(
                    [
                        (
                            (common + contrast * gain[:, None, None] * (L - common))
                            / 0.01
                        ).reshape(-1, len(z)),
                        eta[:, None] * np.diff(np.eye(M, len(z)), axis=0) / 0.01,
                    ]
                )
            )
        V = U @ (regional(q, n) + (Dt @ q)[:, None])
        common = V.mean(1, keepdims=True)
        return np.r_[
            ((common + contrast * gain[:, None] * (V - common)) / 0.01).ravel(),
            eta * np.diff(q) / 0.01,
        ]

    z = np.r_[q0, 0.013] if unknown else q0
    lo = np.maximum(0, -F.min(1))
    hi = np.ones(M)
    if unknown:
        lo, hi = np.r_[lo, 0.008], np.r_[hi, 0.030]
    fit = least_squares(
        calc,
        np.maximum(z, lo + 1e-6),
        jac=lambda z: calc(z, True).toarray(),
        bounds=(lo, hi),
        max_nfev=120,
        ftol=1e-9,
        gtol=1e-9,
    )
    q = fit.x[:M]
    n = fit.x[-1] if unknown else 0.015
    Q = q[:, None] + F
    V = U @ (regional(q, n) + (Dt @ q)[:, None])
    sv = np.linalg.svd(calc(fit.x, True).toarray(), compute_uv=False)
    err = np.diff(Q, axis=1) + dx * 0.5 * (at[:, :-1] + at[:, 1:])
    if (
        external is not None
        and weak
        and contrast == 1
        and noise == 0
        and not sensors
        and not unknown
        and not adaptive
        and not even
    ):
        plus = regional(np.ones(M), n)
        # Use the positive-branch expansion, valid only when q+F >= 0.
        aa = (1 / A) @ WX.T + n**2 * K @ X.T
        bb = (2 * F / A) @ WX.T + 2 * n**2 * (K * F) @ X.T
        cc = B0 + (F**2 / A) @ WX.T + n**2 * (K * F**2) @ X.T
        assert np.allclose(plus, aa + bb + cc)
        candidates = []
        for l in range(M):
            for i, j in [(0, 1), (0, 2), (1, 2)]:
                a1, b1, c1 = [z[l, i] - z[l, j] for z in (aa, bb, cc)]
                label, values = roots(a1, b1, c1)
                for val in values or [np.nan]:
                    candidates.append(
                        [
                            t[l],
                            i,
                            j,
                            label,
                            val,
                            val >= lo[l] and val <= 1,
                            abs(2 * a1 * val + b1),
                            q[l],
                            a1 * q[l] ** 2 + b1 * q[l] + c1,
                        ]
                    )
        pd.DataFrame(
            candidates,
            columns="time i j type root feasible sensitivity global_q contrast_at_fit".split(),
        ).to_csv(R / "pipe_roots.csv", index=False)
    if export is not None:
        export.append((Q, Q / A))
    if save:
        np.savez_compressed(
            R / "inverse.npz",
            x=x,
            t=t,
            h=h,
            Q=Q,
            truth=truth,
            F=F,
            V=V,
            A=A,
            r=r,
            T=T,
            head=head,
            conv=(Q**2 / A) @ Dx.T,
            friction=K * n * n * Q * abs(Q),
            at=at,
            src=src,
        )
    return dict(
        N=N,
        M=M,
        noise=noise,
        weak=weak,
        contrast=contrast,
        adaptive=adaptive,
        unknown=unknown,
        sensors=sensors or N,
        seed=seed,
        n=n,
        success=fit.success,
        nfev=fit.nfev,
        rmse=np.mean((Q - truth) ** 2) ** 0.5,
        v_rmse=np.mean((Q / A - vt) ** 2) ** 0.5,
        mass=np.max(abs(err)),
        momentum=np.sqrt(np.mean(V**2)),
        normalized=np.sqrt(np.mean(V**2)) / 0.01,
        rank=np.linalg.matrix_rank(calc(fit.x, True).toarray()),
        sigma_min=sv[-1],
        condition=sv[0] / sv[-1],
        sensitivity=np.median(ds),
        seconds=perf_counter() - st,
    )


def validate(smoke: bool = False) -> None:
    """Convergence, sign, rank, ablation, sparse sensors and backwater tests."""
    out = []
    for N, M in (
        [(17, 41)] if smoke else [(17, 41), (33, 41), (65, 41), (65, 81), (65, 161)]
    ):
        out.append(inverse(N, M, save=(N, M) == (65, 161) or smoke))
    if not smoke:
        for s in [1, 2, 3, 5, 9, 17, 33]:
            out.append(inverse(sensors=s))
        out.append(inverse(unknown=True))
        for noise in [0, 0.0005, 0.002]:
            for seed in range(2026, 2027 if not noise else 2036):
                for weak, c, a in [
                    (False, 1, False),
                    (True, 0, False),
                    (True, 1, False),
                    (True, 1, True),
                ]:
                    out.append(
                        inverse(
                            noise=noise, seed=seed, weak=weak, contrast=c, adaptive=a
                        )
                    )
    pd.DataFrame(out).to_csv(R / "inverse.csv", index=False)
    h = np.linspace(0.001, 0.999, 999)
    A, r, T, p, dr, _ = circle(h)
    e = 1e-6
    da = (circle(h + e)[0] - circle(h - e)[0]) / (2 * e)
    rd = (circle(h + e)[1] - circle(h - e)[1]) / (2 * e)
    assert max(abs(da - T)) < 1e-7 and max(abs(rd - dr)) < 1e-5
    pd.DataFrame(
        dict(h=h, A=A, R=r, T=T, P=p, dA_error=da - T, dR_error=rd - dr)
    ).to_csv(R / "geometry.csv", index=False)
    un = []
    for d in [0.5, 1, 2]:
        for n in [0.012, 0.017, 0.022]:
            for f in [0, 1e-10, 0.1, 0.5, 0.95, 1 - 1e-10]:
                a, r, T, *_ = circle(d * f, d)
                for S in [-0.002, 0.0005, 0.005, 0.02]:
                    v = np.sign(S) * r ** (2 / 3) * abs(S) ** 0.5 / n
                    un.append(
                        [
                            d,
                            n,
                            f,
                            S,
                            v,
                            a * v,
                            abs(v) * np.sqrt(T / g / a) if a else np.nan,
                            g * a * (n * n * v * abs(v) / r ** (4 / 3) - S) if a else 0,
                        ]
                    )
    pd.DataFrame(un, columns="D n f S v Q Fr residual".split()).to_csv(
        R / "uniform.csv", index=False
    )

    # Steady gradually varied flow, downstream stage fixed.
    def ode(x, h):
        a, r, T, *_ = circle(h)
        return (0.0015 - 0.015**2 * (0.1 / a) ** 2 / r ** (4 / 3)) / (
            1 - 0.1**2 * T / (g * a**3)
        )

    x = np.linspace(0, 100, 201)
    h = solve_ivp(ode, (100, 0), [0.5], t_eval=x[::-1], rtol=1e-11, atol=1e-12).y[
        0, ::-1
    ]
    a, r, *_ = circle(h)
    u = np.gradient(1 / a, x, edge_order=2) + g * 0.015**2 / a / r ** (4 / 3)
    v = g * a * (np.gradient(h, x, edge_order=2) - 0.0015)
    pd.DataFrame(dict(x=x, h=h, q_inv=np.sqrt(-v / u), q0=0.1)).to_csv(
        R / "backwater.csv", index=False
    )
    tab = []
    for m in [4, 16, 64]:
        B = np.diff(np.eye(m + 1), axis=0)
        b = np.diff(np.sin(np.linspace(0, 1, m + 1)) * 0.01)
        y = np.linspace(0.12, 0.15, m + 1)
        for name in ["relaxed", "KKT", "null"]:
            t0 = perf_counter()
            for _ in range(100):
                if name == "relaxed":
                    q = y
                elif name == "KKT":
                    q = np.linalg.solve(
                        np.block([[np.eye(m + 1), B.T], [B, np.zeros((m, m))]]),
                        np.r_[y, b],
                    )[: m + 1]
                else:
                    p, Z, err = mass(B, b)
                    q = p + Z @ (Z.T @ (y - p))
            tab.append(
                [
                    m,
                    name,
                    (perf_counter() - t0) / 100,
                    max(abs(B @ q - b)),
                    np.linalg.norm(q - y),
                ]
            )
    pd.DataFrame(tab, columns="cells method seconds mass deviation".split()).to_csv(
        R / "mass.csv", index=False
    )
