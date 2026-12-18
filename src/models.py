"""Single-section causal models. None of the input arrays contains velocity or flow."""

import numpy as np
from time import perf_counter
from sklearn.ensemble import RandomForestRegressor, HistGradientBoostingRegressor
from sklearn.neural_network import MLPRegressor
from scipy.optimize import least_squares
from .data import geo, slope, rough


def features(H: np.ndarray, k: str) -> dict:
    """Depth history is newest first. Calibration scales are fixed in metres."""
    h = H[:, 0]
    a, r, T = geo(h, k)
    m = r ** (2 / 3) * np.sqrt(slope[k]) / rough[k]
    z = np.log(r / 0.1).clip(-2, 2)
    o = np.ones_like(z)
    L = H[:, [0, 1, 2, 4, 8, 16]]
    d = L[:, :-1] - L[:, 1:]
    d1, d0 = d[:, 0], d[:, 1]
    rate = np.tanh(d / 0.01)
    b = np.clip((abs(d1) - 0.003) / 0.015, 0, 1)
    pulse = np.tanh((d1 - d0) / 0.008) * (d1 * d0 < 0)
    rec = np.exp(-abs(h - L[:, 4]) / 0.006) * np.tanh((h - L[:, 3]) / 0.01)
    wave = np.tanh((h - L[:, 5]) / 0.02)
    # Dimensionless corrections. Froude is a baseline diagnostic only.
    blocks = [
        np.c_[o],
        np.c_[z, z * z, np.maximum(z - 0.35, 0) ** 2],
        np.c_[rate[:, 0], wave, z * wave],
        np.c_[b * rate[:, 0], pulse, rec],
        np.c_[
            rate[:, 1:4],
            rate[:, 0] * rate[:, 2],
            np.tanh((d[:, 1] - d[:, 3]) / 0.01),
            rec * wave,
        ],
    ]
    return dict(
        A=a,
        R=r,
        m=m,
        fr=m / np.sqrt(9.81 * a / T),
        blocks=blocks,
        br=b,
        ret=rec,
        pulse=pulse,
        wave=wave,
    )


def design(f: dict, mask: int) -> np.ndarray:
    """Hierarchical blocks: offset, shape, trend, events, route interactions."""
    return np.column_stack(
        [f["blocks"][0]] + [a for j, a in enumerate(f["blocks"][1:]) if mask & (1 << j)]
    )


def omega(f: dict, mask: int, beta: np.ndarray) -> np.ndarray:
    """Positive multiplicative correction bounded relative to the reference."""
    return f["m"] * np.exp(np.clip(design(f, mask) @ beta, -1.2, 1.2))


def calibrate(f: dict, v: np.ndarray, mask: int) -> np.ndarray:
    """Fit a quadratic loss in log velocity ratio with event-adaptive shrinkage."""
    X = design(f, mask)
    y = np.log(v / f["m"])
    w = (v / np.mean(v)) ** 2
    prior = np.full(X.shape[1], 0.0001 * len(v))
    prior[0] = 0
    C = X.copy()
    C[:, 0] = 0
    if mask & 1:
        C[:, 1:4] = 0
    return np.linalg.solve(
        X.T @ (w[:, None] * X)
        + np.diag(prior)
        + 0.03 * C.T @ ((1 - f["br"])[:, None] * C),
        X.T @ (w * y),
    )


def learned(H: np.ndarray, y: np.ndarray, test: np.ndarray, k: str, seed: int) -> tuple:
    """Common lagged inputs. Neural models include one GRU and a friction-penalized MLP."""
    try:
        import torch as t
        from torch import nn
    except ImportError:  # PyTorch unavailable: recurrent and friction networks are skipped
        t = None
    if t is not None:
        t.set_num_threads(1)
    if t is not None:
        t.manual_seed(seed)
    rng = np.random.default_rng(seed)
    idx = np.linspace(0, len(y) - 1, min(50000, len(y)), dtype=int)
    v = y[idx]
    a = H[idx]
    mu = a[:, 0].mean()
    s = a[:, 0].std()
    X = ((a - mu) / s).clip(-10, 10)
    Y = ((test - mu) / s).clip(-10, 10)
    preds = {}
    cost = {}
    for name, model in [
        (
            "Forest",
            RandomForestRegressor(
                n_estimators=60,
                min_samples_leaf=35,
                max_depth=12,
                n_jobs=2,
                random_state=seed,
            ),
        ),
        (
            "Boost",
            HistGradientBoostingRegressor(
                max_iter=100,
                max_leaf_nodes=15,
                min_samples_leaf=50,
                early_stopping=False,
                random_state=seed,
            ),
        ),
        (
            "MLP",
            MLPRegressor(
                hidden_layer_sizes=(24, 12), random_state=seed, max_iter=250, tol=1e-5
            ),
        ),
    ]:
        tic = perf_counter()
        model.fit(X, v)
        start = perf_counter()
        preds[name] = model.predict(Y).clip(0)
        cost[name] = (start - tic, perf_counter() - start)
    for name in ([] if t is None else ["GRU", "FrictionNN"]):
        tic = perf_counter()

        class Net(nn.Module):
            def __init__(self):
                super().__init__()
                self.net = (
                    nn.GRU(1, 12, batch_first=True)
                    if name == "GRU"
                    else nn.Sequential(
                        nn.Linear(17, 24), nn.Tanh(), nn.Linear(24, 12), nn.Tanh()
                    )
                )
                self.out = nn.Linear(12, 1)

            def forward(self, x):
                z = (
                    self.net(x.flip(1).unsqueeze(2))[1][0]
                    if name == "GRU"
                    else self.net(x)
                )
                return nn.functional.softplus(self.out(z)).flatten()

        n = Net()
        opt = t.optim.Adam(n.parameters(), lr=0.006)
        tx, ty, tm, tt = [
            t.tensor(i, dtype=t.float32) for i in [X, v, features(a, k)["m"], Y]
        ]
        for _ in range(12):
            for i in t.randperm(len(v)).split(512):
                p = n(tx[i])
                loss = ((p - ty[i]) ** 2).mean()
                if name == "FrictionNN":
                    loss = (
                        loss + 0.0003 * ((p**2 / (tm[i] ** 2 + 0.0001) - 1) ** 2).mean()
                    )
                opt.zero_grad()
                loss.backward()
                opt.step()
        start = perf_counter()
        with t.no_grad():
            preds[name] = t.cat([n(u) for u in tt.split(4096)]).numpy()
        cost[name] = (start - tic, perf_counter() - start)
    return preds, cost


def simple(
    f: dict, v: np.ndarray, g: dict, H: np.ndarray, Ht: np.ndarray, k: str
) -> tuple:
    """Fit comparison models using training data only."""
    pred = {}
    pars = {}
    cost = {}
    for name, a, b in [
        ("Manning", f["m"], g["m"]),
        ("CalM", f["m"], g["m"]),
        ("Chezy_DW", np.sqrt(f["R"]), np.sqrt(g["R"])),
        ("Rating", H[:, 0], Ht[:, 0]),
        ("RegNLS", f["R"], g["R"]),
        ("Kalman", f["m"], g["m"]),
    ]:
        tic = perf_counter()
        if name == "Manning":
            coef = 1.0
        elif name == "Rating":
            coef = np.polyfit(np.log(a), np.log(v), 1)
        elif name == "RegNLS":
            coef = least_squares(
                lambda z: np.r_[z[0] * (a / 0.1) ** z[1] - v, 2 * (z[1] - 2 / 3)],
                [0.5, 0.66],
                bounds=([0.01, 0], [3, 2]),
            ).x
        else:
            coef = np.dot(a, v) / np.dot(a, a)
        start = perf_counter()
        if name == "Rating":
            p = np.exp(np.polyval(coef, np.log(b)))
        elif name == "RegNLS":
            p = coef[0] * (b / 0.1) ** coef[1]
        elif name == "Kalman":
            # steady state random walk filter K=.5, initialized at oldest proxy
            w = 2.0 ** (-np.arange(1, 18))
            w[-1] *= 2
            p = coef * b * ((geo(Ht, k)[1] ** (2 / 3) @ w) / g["R"] ** (2 / 3))
        else:
            p = coef * b
        pred[name] = p
        pars[name] = np.asarray(coef).tolist()
        cost[name] = (start - tic, perf_counter() - start)
    return pred, pars, cost
