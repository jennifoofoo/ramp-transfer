"""Pool-based first-batch selection: random vs space-filling DoE vs max-uncertainty."""

import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist

from ramp_transfer.models import fit_predict

STRATEGIES = ("random", "space_filling", "max_uncertainty")


def _prep_pool_x(pool_df: pd.DataFrame, features: list[str]) -> np.ndarray:
    x = pool_df[features].to_numpy(float)
    med = np.nanmedian(x, axis=0)
    med = np.where(np.isnan(med), 0.0, med)
    x = np.where(np.isnan(x), med, x)
    mu, sd = x.mean(axis=0), x.std(axis=0)
    sd = np.where(sd < 1e-8, 1.0, sd)
    return (x - mu) / sd


def _pick_space_filling(
    x_pool: np.ndarray, chosen_pos: list[int], avail_pos: list[int], rng: np.random.Generator
) -> int:
    # Cold-start geometric coverage (cf. LUCoS, Ipas et al., 2026, arXiv:2605.27254)
    if not chosen_pos:
        return int(rng.choice(avail_pos))
    dists = cdist(x_pool[avail_pos], x_pool[chosen_pos]).min(axis=1)
    return avail_pos[int(np.argmax(dists))]


def run_active_curve(
    source: pd.DataFrame,
    target: pd.DataFrame,
    test_idx: np.ndarray,
    features: list[str],
    strategy: str,
    method: str = "tabicl_transfer",
    max_n: int = 15,
    eval_ns: tuple[int, ...] | None = None,
    seed: int = 0,
    tag: dict | None = None,
) -> list[dict]:
    """Sequentially pick up to max_n batches from the non-test pool and evaluate on test_idx."""
    if strategy not in STRATEGIES:
        raise ValueError(f"unknown strategy {strategy}")
    pool_idx = np.setdiff1d(np.arange(len(target)), test_idx)
    test = target.iloc[test_idx].reset_index(drop=True)
    y_te = test["y"].to_numpy(float)
    y_sd = float(y_te.std()) or 1.0
    pool_df = target.iloc[pool_idx].reset_index(drop=True)
    x_pool = _prep_pool_x(pool_df, features)
    rng = np.random.default_rng(seed)

    chosen_pos: list[int] = []
    avail_pos = list(range(len(pool_idx)))
    steps = min(max_n, len(pool_idx))
    eval_set = set(eval_ns) if eval_ns is not None else set(range(steps + 1))
    meta = tag or {}
    rows = []

    def _eval(n: int) -> None:
        if n not in eval_set:
            return
        tr_idx = pool_idx[chosen_pos]
        assert set(tr_idx).isdisjoint(test_idx)
        train = target.iloc[tr_idx].reset_index(drop=True)
        mu, lo, hi = fit_predict(method, source, train, test, features)
        rmse = float(np.sqrt(np.mean((mu - y_te) ** 2))) if not np.isnan(mu).all() else np.nan
        rows.append(
            dict(
                **meta,
                strategy=strategy,
                method=method,
                n=n,
                rmse_raw=rmse,
                rmse_norm=rmse / y_sd if not np.isnan(rmse) else np.nan,
            )
        )

    _eval(0)
    for step in range(1, steps + 1):
        if strategy == "random":
            pick = int(rng.choice(avail_pos))
        elif strategy == "space_filling":
            pick = _pick_space_filling(x_pool, chosen_pos, avail_pos, rng)
        else:
            # Native quantile width mixes epistemic + aleatoric uncertainty (cf. EpICL, arXiv:2612.04473)
            tr_df = target.iloc[pool_idx[chosen_pos]].reset_index(drop=True)
            cand_df = pool_df.iloc[avail_pos].reset_index(drop=True)
            _, lo, hi = fit_predict(method, source, tr_df, cand_df, features)
            width = hi - lo
            if np.isnan(width).all():
                pick = _pick_space_filling(x_pool, chosen_pos, avail_pos, rng)
            else:
                pick = avail_pos[int(np.nanargmax(width))]
        chosen_pos.append(pick)
        avail_pos.remove(pick)
        _eval(step)
    return rows


def batches_to_threshold(df: pd.DataFrame, threshold: float, group_keys: list[str]) -> pd.DataFrame:
    """Smallest n per run reaching rmse_norm <= threshold (NaN if not reached)."""
    out = []
    for key, g in df.groupby(group_keys):
        g = g.sort_values("n")
        hit = g[g["rmse_norm"] <= threshold]
        n_hit = float(hit["n"].iloc[0]) if len(hit) else np.nan
        rec = dict(zip(group_keys, key if isinstance(key, tuple) else (key,), strict=True))
        rec["n_to_threshold"] = n_hit
        rec["reached"] = len(hit) > 0
        out.append(rec)
    return pd.DataFrame(out)
