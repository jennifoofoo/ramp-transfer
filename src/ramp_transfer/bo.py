"""Pool-based Bayesian Optimization with TabICL quantiles, Gaussian Processes, CatBoost, and Random Search."""

from __future__ import annotations

import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import norm
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import ConstantKernel, Matern, WhiteKernel
from sklearn.preprocessing import StandardScaler

from ramp_transfer.concrete import FEATURES as CONCRETE_FEATURES
from ramp_transfer.concrete import load_concrete
from ramp_transfer.models import _tabicl

DATA_DIR = Path(__file__).resolve().parents[2] / "data" / "raw" / "bo"
ALPHAS = np.linspace(0.05, 0.95, 19).tolist()


def load_bo_benchmarks() -> dict[str, tuple[pd.DataFrame, list[str], str]]:
    """Return dict of {name: (df_with_y_to_maximize, feature_cols, display_label)}."""
    out: dict[str, tuple[pd.DataFrame, list[str], str]] = {}

    conc = load_concrete()
    out["concrete"] = (conc, list(CONCRETE_FEATURES), "Concrete Strength (MPa, max)")

    yacht_cols = ["lc_buoyancy", "prismatic", "len_disp", "beam_draught", "len_beam", "froude"]
    yacht = pd.read_csv(DATA_DIR / "yacht.data", sep=r"\s+", header=None, names=[*yacht_cols, "drag"])
    yacht = yacht.dropna().drop_duplicates().reset_index(drop=True)
    yacht["y"] = -yacht["drag"].astype(float)  # maximize negative drag
    out["yacht"] = (yacht, yacht_cols, "Yacht Hull Drag (-drag, max)")

    air_cols = ["freq", "angle", "chord", "velocity", "suction_thick"]
    air = pd.read_csv(DATA_DIR / "airfoil.dat", sep=r"\s+", header=None, names=[*air_cols, "noise_db"])
    air = air.dropna().drop_duplicates().reset_index(drop=True)
    air["y"] = -air["noise_db"].astype(float)  # maximize quietness
    out["airfoil"] = (air, air_cols, "NASA Airfoil Quietness (-dB, max)")

    return out


def expected_improvement_gaussian(mu: np.ndarray, sigma: np.ndarray, best_y: float, xi: float = 0.01) -> np.ndarray:
    """Analytical Expected Improvement for Gaussian predictive marginals."""
    s = np.maximum(sigma, 1e-9)
    imp = mu - best_y - xi
    z = imp / s
    ei = imp * norm.cdf(z) + s * norm.pdf(z)
    return np.where(sigma > 1e-9, np.maximum(ei, 0.0), np.maximum(imp, 0.0))


def expected_improvement_quantiles(quantiles: np.ndarray, best_y: float, xi: float = 0.0) -> np.ndarray:
    """Non-parametric Expected Improvement directly from TabICL quantile grid, shape (n_cand, n_q)."""
    return np.maximum(quantiles - (best_y + xi), 0.0).mean(axis=1)


def _impute_scale(x_tr: np.ndarray, x_cand: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    med = np.nanmedian(x_tr, axis=0)
    med = np.where(np.isnan(med), 0.0, med)
    x_tr_f = np.where(np.isnan(x_tr), med, x_tr)
    x_ca_f = np.where(np.isnan(x_cand), med, x_cand)
    scaler = StandardScaler()
    return scaler.fit_transform(x_tr_f), scaler.transform(x_ca_f)


def _score_candidates(
    method: str,
    x_tr: np.ndarray,
    y_tr: np.ndarray,
    x_cand: np.ndarray,
    best_y: float,
    rng: np.random.Generator,
) -> np.ndarray:
    if method == "random":
        return rng.random(len(x_cand))

    x_tr_s, x_ca_s = _impute_scale(x_tr, x_cand)

    if method == "gp_ei":
        d = x_tr_s.shape[1]
        kernel = (
            ConstantKernel(1.0, (1e-3, 1e3))
            * Matern(length_scale=np.ones(d), length_scale_bounds=(1e-2, 1e2), nu=2.5)
            + WhiteKernel(noise_level=1e-3, noise_level_bounds=(1e-6, 1e1))
        )
        gp = GaussianProcessRegressor(
            kernel=kernel,
            normalize_y=True,
            n_restarts_optimizer=1,
            random_state=int(rng.integers(0, 10_000)),
        )
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            gp.fit(x_tr_s, y_tr)
            mu, sd = gp.predict(x_ca_s, return_std=True)
        return expected_improvement_gaussian(mu, sd, best_y)

    if method == "tabicl_ei":
        reg = _tabicl()
        reg.fit(x_tr_s, y_tr)
        q = np.asarray(reg.predict(x_ca_s, output_type="quantiles", alphas=ALPHAS), dtype=float)
        if q.shape[0] == len(ALPHAS) and q.shape[1] == len(x_ca_s):
            q = q.T
        return expected_improvement_quantiles(q, best_y)

    if method == "catboost_ei":
        from catboost import CatBoostRegressor

        # 5-model bootstrap ensemble for uncertainty-aware EI
        preds = []
        n = len(x_tr_s)
        for b in range(5):
            idx = rng.choice(n, size=n, replace=True)
            cb = CatBoostRegressor(
                iterations=150,
                depth=5,
                learning_rate=0.08,
                verbose=0,
                random_seed=int(rng.integers(0, 10_000)) + b,
                thread_count=2,
            )
            cb.fit(x_tr_s[idx], y_tr[idx])
            preds.append(cb.predict(x_ca_s))
        arr = np.vstack(preds)
        return expected_improvement_gaussian(arr.mean(axis=0), arr.std(axis=0) + 1e-6, best_y)

    raise ValueError(f"Unknown BO method: {method}")


def run_pool_bo(
    x_pool: np.ndarray,
    y_pool: np.ndarray,
    method: str,
    n_init: int = 5,
    n_steps: int = 25,
    seed: int = 0,
    x_source: np.ndarray | None = None,
    y_source: np.ndarray | None = None,
    max_cand: int = 400,
) -> list[dict]:
    """Run sequential pool-based Bayesian Optimization and return per-step regret & best-so-far."""
    rng = np.random.default_rng(seed)
    n_total = len(y_pool)
    y_opt = float(np.max(y_pool))
    y_min = float(np.min(y_pool))
    y_span = max(y_opt - y_min, 1e-9)

    init_idx = rng.choice(n_total, size=n_init, replace=False).tolist()
    observed = list(init_idx)
    avail = [i for i in range(n_total) if i not in set(observed)]

    rows: list[dict] = []

    def _record(step: int) -> None:
        best = float(np.max(y_pool[observed]))
        regret = y_opt - best
        # Normalized attainment: 0 = worst, 1 = global optimum in pool
        attainment = (best - y_min) / y_span
        rows.append(
            {
                "method": method,
                "seed": seed,
                "step": step,
                "n_obs": len(observed),
                "best_y": best,
                "opt_y": y_opt,
                "regret": regret,
                "norm_regret": regret / y_span,
                "attainment": attainment,
            }
        )

    _record(0)

    for step in range(1, n_steps + 1):
        if not avail:
            break
        if len(avail) > max_cand:
            cand_idx = rng.choice(avail, size=max_cand, replace=False).tolist()
        else:
            cand_idx = list(avail)

        x_obs = x_pool[observed]
        y_obs = y_pool[observed]
        best_y = float(np.max(y_obs))

        if x_source is not None and y_source is not None and len(y_source) > 0:
            # Append binary domain indicator (0 = source, 1 = target)
            x_tr = np.vstack(
                [
                    np.hstack([x_source, np.zeros((len(x_source), 1))]),
                    np.hstack([x_obs, np.ones((len(x_obs), 1))]),
                ]
            )
            y_tr = np.concatenate([y_source, y_obs])
            x_ca = np.hstack([x_pool[cand_idx], np.ones((len(cand_idx), 1))])
        else:
            x_tr = x_obs
            y_tr = y_obs
            x_ca = x_pool[cand_idx]

        scores = _score_candidates(method, x_tr, y_tr, x_ca, best_y, rng)
        pick = cand_idx[int(np.argmax(scores))]
        observed.append(pick)
        avail.remove(pick)
        _record(step)

    return rows
