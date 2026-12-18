import numpy as np, pandas as pd
from scipy.stats import wilcoxon
from .data import R


def metrics(y: np.ndarray, p: np.ndarray) -> dict:
    """KGE 2009. NRMSE uses observed mean."""
    e = p - y
    mae = np.mean(abs(e))
    rmse = np.sqrt(np.mean(e**2))
    r2 = 1 - np.mean(e**2) / y.var() if y.std() else np.nan
    r = np.corrcoef(y, p)[0, 1] if min(y.std(), p.std()) > 0 else np.nan
    return dict(
        n=len(y),
        MAE=mae,
        RMSE=rmse,
        NRMSE=rmse / y.mean(),
        MedAE=np.median(abs(e)),
        R2=r2,
        NSE=r2,
        KGE=1 - np.linalg.norm([r - 1, p.std() / y.std() - 1, p.mean() / y.mean() - 1])
        if y.std()
        else np.nan,
        bias=e.mean(),
        direction=np.mean(np.sign(p) == np.sign(y)),
    )


def interval(y, p, a, b):
    q = np.quantile(
        abs(y - p), min(1, np.ceil(0.9 * (len(y) + 1)) / len(y)), method="higher"
    )
    lo = (b - q).clip(0)
    hi = b + q
    cov = np.mean((a >= lo) & (a <= hi))
    return (
        lo,
        hi,
        dict(
            coverage=cov,
            width=np.mean(hi - lo),
            score=np.mean(hi - lo + 20 * ((lo - a).clip(0) + (a - hi).clip(0))),
            error=abs(cov - 0.9),
        ),
    )


def compare(k, t, y, preds, seed):
    """Pair dates into non-overlapping 24-h calendar blocks and resample."""
    rng = np.random.default_rng(seed)
    rows = []
    for target, obs, pr in zip(["v", "q"], y, preds):
        losses = (
            pd.DataFrame({nm: abs(obs - p) for nm, p in pr.items()}, index=t)
            .groupby(t.normalize())
            .mean()
        )
        idx = rng.integers(len(losses), size=(5000, len(losses)))
        for name in losses:
            if name == "Omega":
                continue
            diff = (losses.Omega - losses[name]).to_numpy()
            b = diff[idx].mean(1)
            rows.append(
                [
                    k,
                    target,
                    name,
                    len(diff),
                    diff.mean(),
                    *np.quantile(b, [0.025, 0.975]),
                    np.mean(diff < 0),
                    wilcoxon(diff).pvalue if np.any(diff) else 1,
                ]
            )
    df = pd.DataFrame(
        rows,
        columns="site target comparator days delta_MAE lo hi win_fraction p".split(),
    ).sort_values("p")
    df["Holm"] = (df.p * np.arange(len(df), 0, -1)).cummax().clip(upper=1)
    df.to_csv(R / f"stats_{k}.csv", index=False)
