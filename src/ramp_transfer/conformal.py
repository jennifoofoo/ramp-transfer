"""CV+ prediction intervals (Barber et al., 2021) around any fit-predict function."""

from collections.abc import Callable

import numpy as np
import pandas as pd

# (train, test) -> mean predictions for test
MeanFn = Callable[[pd.DataFrame, pd.DataFrame], np.ndarray]


def cv_plus(
    mean_fn: MeanFn,
    train: pd.DataFrame,
    test: pd.DataFrame,
    alpha: float = 0.2,
    k: int = 5,
    seed: int = 0,
) -> tuple[np.ndarray, np.ndarray]:
    n = len(train)
    k = min(k, n)
    folds = np.random.default_rng(seed).permutation(n) % k
    lo_terms = np.empty((n, len(test)))
    hi_terms = np.empty((n, len(test)))
    for f in range(k):
        held = folds == f
        fit_part, held_part = train[~held], train[held]
        preds = mean_fn(fit_part, pd.concat([held_part, test], ignore_index=True))
        res = np.abs(held_part["y"].to_numpy() - preds[: held.sum()])
        mu_test = preds[held.sum() :]
        lo_terms[held] = mu_test[None, :] - res[:, None]
        hi_terms[held] = mu_test[None, :] + res[:, None]

    i_lo = int(np.floor(alpha * (n + 1))) - 1
    i_hi = int(np.ceil((1 - alpha) * (n + 1))) - 1
    lower = np.sort(lo_terms, axis=0)[i_lo] if i_lo >= 0 else np.full(len(test), -np.inf)
    upper = np.sort(hi_terms, axis=0)[i_hi] if i_hi < n else np.full(len(test), np.inf)
    return lower, upper
