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


def interval_metrics(y_true: np.ndarray, lo: np.ndarray, hi: np.ndarray, scale: float) -> tuple[float, float]:
    """Return (empirical coverage, normalized median width) ignoring non-finite bounds."""
    finite = np.isfinite(lo) & np.isfinite(hi)
    if not np.any(finite):
        return float("nan"), float("nan")
    cov = float(np.mean((y_true[finite] >= lo[finite]) & (y_true[finite] <= hi[finite])))
    width = float(np.median(hi[finite] - lo[finite]) / max(scale, 1e-8))
    return cov, width



def selective_threshold(conf: np.ndarray, correct: np.ndarray, max_err: float = 0.05, level: float = 0.95) -> float:
    """Lowest confidence cut whose upper Clopper-Pearson bound on the error among accepted cases is <= max_err."""
    from ramp_transfer.stats import clopper_pearson

    order = np.argsort(-conf, kind="stable")
    errs = np.cumsum(~correct[order].astype(bool))
    best = np.inf
    for k in range(1, len(order) + 1):
        if k < len(order) and conf[order[k]] == conf[order[k - 1]]:
            continue  # only cut between distinct confidence values
        if clopper_pearson(int(errs[k - 1]), k, level)[1] <= max_err:
            best = conf[order[k - 1]]
    return float(best)


def mondrian_thresholds(
    conf: np.ndarray, correct: np.ndarray, groups: np.ndarray, max_err: float = 0.05, min_group: int = 30
) -> dict:
    """Per-group selective thresholds; groups with too few calibration cases fall back to the global cut."""
    out = {"__global__": selective_threshold(conf, correct, max_err)}
    for g in np.unique(groups):
        m = groups == g
        out[g] = selective_threshold(conf[m], correct[m], max_err) if m.sum() >= min_group else out["__global__"]
    return out


def cqr(lo_cal, hi_cal, y_cal, lo_test, hi_test, alpha: float = 0.2) -> tuple[np.ndarray, np.ndarray]:
    """Conformalized quantile regression (Romano et al., 2019) with a held-out calibration set."""
    scores = np.maximum(lo_cal - y_cal, y_cal - hi_cal)
    n = len(scores)
    q = np.quantile(scores, min(1.0, np.ceil((1 - alpha) * (n + 1)) / n), method="higher")
    return lo_test - q, hi_test + q


def online_selective(conf: np.ndarray, correct: np.ndarray, t_pred: np.ndarray, t_label: np.ndarray, thr0: float,
                     alpha: float = 0.05, gamma: float = 0.01, margin: float = 0.02) -> tuple[np.ndarray, np.ndarray]:
    """Auto-decide threshold tracked online (ACI-style, Gibbs & Candes 2021) with delayed labels.

    A case is auto-decided if conf >= the threshold at its prediction time. When a label arrives for a case with
    conf >= threshold - margin, the threshold moves up by gamma * (1 - alpha) on an error and down by gamma * alpha
    when correct. The margin keeps it from getting stuck once nothing is auto-decided.
    Returns (auto mask, threshold used per case).
    """
    n = len(conf)
    events = sorted([(t_label[i], 0, i) for i in range(n)] + [(t_pred[i], 1, i) for i in range(n)])
    thr, auto, used = thr0, np.zeros(n, bool), np.zeros(n)
    for _, kind, i in events:
        if kind == 1:
            used[i], auto[i] = thr, conf[i] >= thr
        elif conf[i] >= thr - margin:
            thr = float(np.clip(thr + gamma * ((not correct[i]) - alpha), 0.5, 1.0))
    return auto, used
