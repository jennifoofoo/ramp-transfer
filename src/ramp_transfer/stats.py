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
