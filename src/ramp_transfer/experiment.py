"""Learning-curve experiment: error and interval quality vs. number of target batches."""

import time
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from ramp_transfer.conformal import cv_plus
from ramp_transfer.models import ALPHA, METHODS, NO_CONFORMAL, fit_predict
from ramp_transfer.synth import FEATURES, make_family


@dataclass
class Config:
    rhos: list[float] = field(default_factory=lambda: [0.9, 0.6, 0.3, 0.0, -0.6])
    n_list: list[int] = field(default_factory=lambda: [1, 3, 5, 10, 20])
    reps: int = 30
    conformal_reps: int = 10  # CV+ is expensive, only on the first reps
    conformal_min_n: int = 5
    n_test: int = 60
    methods: list[str] = field(default_factory=lambda: list(METHODS))
    seed: int = 0


def split_target(target: pd.DataFrame, n_test: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """Fixed test indices and the pool that training batches are drawn from."""
    idx = np.random.default_rng(seed).permutation(len(target))
    return idx[:n_test], idx[n_test:]


def _coverage(y, lo, hi) -> tuple[float, float]:
    if np.isnan(lo).all():
        return np.nan, np.nan
    return float(np.mean((y >= lo) & (y <= hi))), float(np.mean(hi - lo))


def _sample_train_idx(
    target: pd.DataFrame, pool_idx: np.ndarray, n: int, rng: np.random.Generator, group_col: str | None
) -> np.ndarray:
    if n == 0:
        return np.array([], dtype=int)
    if group_col is None or group_col not in target.columns:
        return rng.choice(pool_idx, n, replace=False)
    pool_df = target.iloc[pool_idx]
    groups = pool_df[group_col].unique()
    if len(groups) < n:
        return rng.choice(pool_idx, n, replace=False)
    picked = rng.choice(groups, n, replace=False)
    return np.array([int(rng.choice(pool_idx[pool_df[group_col].to_numpy() == g])) for g in picked], dtype=int)


def learning_curve(
    source: pd.DataFrame,
    target: pd.DataFrame,
    features: list[str],
    cfg: Config,
    tag: dict,
    test_idx: np.ndarray | None = None,
    verbose: bool = True,
    group_col: str | None = None,
) -> list[dict]:
    """Draw n target batches per rep; test on fixed test_idx, or on the rest of the target if None."""
    all_idx = np.arange(len(target))
    pool_idx = all_idx if test_idx is None else np.setdiff1d(all_idx, test_idx)
    y_sd = target["y"].std() if test_idx is None else target["y"].iloc[test_idx].std()
    rows, t0 = [], time.time()
    for n in cfg.n_list:
        for rep in range(cfg.reps):
            rng = np.random.default_rng(cfg.seed * 100_000 + n * 1000 + rep)
            tr_idx = _sample_train_idx(target, pool_idx, n, rng, group_col)
            te_idx = np.setdiff1d(pool_idx, tr_idx) if test_idx is None else test_idx
            train = target.iloc[tr_idx].reset_index(drop=True)
            test = target.iloc[te_idx].reset_index(drop=True)
            y_te = test["y"].to_numpy()
            for method in cfg.methods:
                mu, lo, hi = fit_predict(method, source, train, test, features)
                cov_nat, w_nat = _coverage(y_te, lo, hi)
                cov_cf = w_cf = np.nan
                if rep < cfg.conformal_reps and n >= cfg.conformal_min_n and method not in NO_CONFORMAL:

                    def mean_fn(tr, te, m=method):
                        return fit_predict(m, source, tr, te, features)[0]

                    clo, chi = cv_plus(mean_fn, train, test, alpha=ALPHA, seed=rep)
                    cov_cf, w_cf = _coverage(y_te, clo, chi)
                rows.append(
                    dict(
                        **tag,
                        n=n,
                        rep=rep,
                        method=method,
                        rmse_norm=float(np.sqrt(np.mean((mu - y_te) ** 2)) / y_sd),
                        cov_native=cov_nat,
                        width_native=w_nat / y_sd,
                        cov_conformal=cov_cf,
                        width_conformal=w_cf / y_sd,
                    )
                )
        if verbose:
            print(f"{tag} n={n} done ({time.time() - t0:.0f}s)", flush=True)
    return rows


def run(cfg: Config, verbose: bool = True) -> pd.DataFrame:
    rows = []
    for rho in cfg.rhos:
        fam = make_family(rho, seed=cfg.seed)
        test_idx, _ = split_target(fam.target, cfg.n_test, cfg.seed)
        rows += learning_curve(fam.source, fam.target, FEATURES, cfg, {"rho": rho}, test_idx, verbose)
    return pd.DataFrame(rows)


def decide(df: pd.DataFrame, keys: tuple[str, ...] = ("rho", "n"), nominal: float = 1 - ALPHA) -> pd.DataFrame:
    """Spec decision rule per group: transfer (D) and gated (H) vs. target-only and the strong baselines."""
    k = list(keys)
    med = df.groupby([*k, "method"])["rmse_norm"].median().unstack("method")
    cov = df.groupby([*k, "method"])["cov_conformal"].mean().unstack("method")
    out = pd.DataFrame(index=med.index)
    out["best_target_only"] = med[["gbm_target", "gp_target", "tabicl_target"]].min(axis=1)
    for col, m in [
        ("D", "tabicl_transfer"),
        ("H", "tabicl_gated"),
        ("E", "gbm_pooled"),
        ("F", "delta_gp"),
        ("G", "gp_pooled"),
    ]:
        if m in med:
            out[col] = med[m]
    out["D_vs_best_target"] = out["D"] / out["best_target_only"]
    out["D_coverage"] = cov["tabicl_transfer"]
    strong = out[[c for c in ("E", "F", "G") if c in out]].min(axis=1)
    out["D_beats_strong"] = out["D"] < strong
    out["passes"] = (
        (out["D_vs_best_target"] <= 0.8) & out["D_beats_strong"] & ((out["D_coverage"] - nominal).abs() <= 0.05)
    )
    return out.round(3)
