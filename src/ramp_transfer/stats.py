"""Paired, two-level bootstrap confidence intervals for method comparisons."""

import numpy as np
import pandas as pd

STRONG = ["gbm_pooled", "delta_gp", "gp_pooled", "catboost_pooled", "tabpfn_transfer"]


def paired_ratio_ci(
    df: pd.DataFrame,
    method: str,
    rivals: list[str],
    keys: tuple[str, ...] = ("target", "n"),
    n_boot: int = 2000,
    seed: int = 0,
) -> pd.DataFrame:
    """Ratio of mean RMSE (method / best rival) with a 95 % CI.

    Resamples test splits, then repetitions within each split, so runs that share a test set are
    not treated as independent. The best rival is fixed per group beforehand, which favors the rival.
    """
    rng = np.random.default_rng(seed)
    wide = df.pivot_table(index=[*keys, "split", "rep"], columns="method", values="rmse_norm")
    rows = []
    for key, g in wide.groupby(level=list(keys)):
        present = [r for r in rivals if r in g and g[r].notna().all()]
        if method not in g or g[method].isna().any() or not present:
            continue
        best = min(present, key=lambda r: g[r].mean())
        per_split = [(s[method].to_numpy(), s[best].to_numpy()) for _, s in g.groupby(level="split")]
        boot = np.empty(n_boot)
        for b in range(n_boot):
            pick = rng.integers(0, len(per_split), len(per_split))
            num = den = 0.0
            for i in pick:
                a, r = per_split[i]
                j = rng.integers(0, len(a), len(a))
                num, den = num + a[j].mean(), den + r[j].mean()
            boot[b] = num / den
        lo, hi = np.percentile(boot, [2.5, 97.5])
        ratio = g[method].mean() / g[best].mean()
        rows.append(dict(zip(keys, key, strict=True)) | dict(best_rival=best, ratio=ratio, ci_lo=lo, ci_hi=hi))
    return pd.DataFrame(rows).round(3)


def clopper_pearson(k: int, n: int, level: float = 0.95) -> tuple[float, float]:
    """Exact two-sided binomial CI for k errors in n trials."""
    from scipy.stats import beta

    if n == 0:
        return 0.0, 1.0
    a = 1 - level
    lo = 0.0 if k == 0 else float(beta.ppf(a / 2, k, n - k + 1))
    hi = 1.0 if k == n else float(beta.ppf(1 - a / 2, k + 1, n - k))
    return lo, hi


def safe_auc(y: np.ndarray, p: np.ndarray) -> float:
    from sklearn.metrics import roc_auc_score

    return float(roc_auc_score(y, p)) if len(np.unique(y)) == 2 else float("nan")


def paired_auc_ci(
    y: np.ndarray, p_a: np.ndarray, p_b: np.ndarray, n_boot: int = 500, seed: int = 0
) -> tuple[float, float, float]:
    """AUC(a) - AUC(b) on the same cases with a 95 % case-bootstrap CI."""
    rng = np.random.default_rng(seed)
    diffs = []
    for _ in range(n_boot):
        i = rng.integers(0, len(y), len(y))
        if len(np.unique(y[i])) == 2:
            diffs.append(safe_auc(y[i], p_a[i]) - safe_auc(y[i], p_b[i]))
    lo, hi = np.percentile(diffs, [2.5, 97.5]) if diffs else (np.nan, np.nan)
    return safe_auc(y, p_a) - safe_auc(y, p_b), float(lo), float(hi)


def mean_ci(x: np.ndarray, n_boot: int = 2000, seed: int = 0) -> tuple[float, float, float]:
    """Mean with a 95 % bootstrap CI, e.g. over held-out device types."""
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    if len(x) == 0:
        return np.nan, np.nan, np.nan
    rng = np.random.default_rng(seed)
    boots = rng.choice(x, (n_boot, len(x))).mean(axis=1)
    return float(x.mean()), float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))


def backoff_rate(pool, test, y: str, levels: list[list[str]], k: float = 5.0) -> np.ndarray:
    """Smoothed event rate from coarse to fine key levels; each level shrinks towards the previous one."""
    prior = np.full(len(test), pool[y].mean())
    for keys in levels:
        g = pool.groupby(keys)[y].agg(["sum", "count"])
        j = test[keys].merge(g, left_on=keys, right_index=True, how="left")
        s, n = j["sum"].fillna(0).to_numpy(), j["count"].fillna(0).to_numpy()
        prior = (s + k * prior) / (n + k)
    return prior
