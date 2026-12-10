"""Pre-batch-1 neighbor ranking, selection, and abstention using metadata/features only."""

import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist

from ramp_transfer.models import fit_predict


def _prep_arrays(source: pd.DataFrame, target_x: pd.DataFrame, features: list[str]) -> tuple[np.ndarray, np.ndarray]:
    # Fit imputation and scaling on source only so test/target never leaks into preprocessing
    xs = source[features].to_numpy(float)
    xt = target_x[features].to_numpy(float)
    all_nan = np.all(np.isnan(xs), axis=0)
    med = np.zeros(xs.shape[1], dtype=float)
    if not np.all(all_nan):
        med[~all_nan] = np.nanmedian(xs[:, ~all_nan], axis=0)
    xs = np.where(np.isnan(xs), med, xs)
    xt = np.where(np.isnan(xt), med, xt)
    mu = xs.mean(axis=0)
    sd = xs.std(axis=0)
    sd = np.where(sd < 1e-8, 1.0, sd)
    return (xs - mu) / sd, (xt - mu) / sd


def _rbf_mmd2(a: np.ndarray, b: np.ndarray, sigma: float) -> float:
    # Distribution-matched context selection idea from CRUMB (Heredge et al., 2026, arXiv:2606.11473)
    if len(a) == 0 or len(b) == 0:
        return float("inf")
    gamma = 1.0 / (2.0 * max(sigma, 1e-6) ** 2)
    kaa = np.exp(-gamma * cdist(a, a, "sqeuclidean")).mean()
    kbb = np.exp(-gamma * cdist(b, b, "sqeuclidean")).mean()
    kab = np.exp(-gamma * cdist(a, b, "sqeuclidean")).mean()
    return float(max(0.0, kaa + kbb - 2.0 * kab))


def _meta_mismatch(src_g: pd.DataFrame, target_x: pd.DataFrame, meta_cols: list[str]) -> float:
    cols = [c for c in meta_cols if c in src_g.columns and c in target_x.columns]
    if not cols:
        return 0.0
    penalties = []
    for c in cols:
        s_vals = set(src_g[c].dropna().astype(str))
        t_vals = set(target_x[c].dropna().astype(str))
        if not s_vals or not t_vals:
            continue
        penalties.append(1.0 - len(s_vals & t_vals) / len(s_vals | t_vals))
    return float(np.mean(penalties)) if penalties else 0.0


def rank_neighbors(
    source: pd.DataFrame,
    target_x: pd.DataFrame,
    features: list[str],
    metric: str = "mmd",
    group_col: str = "process",
    meta_cols: list[str] | None = None,
) -> list[tuple[object, float]]:
    """Rank source groups by distance to target_x (lower = closer). Never reads y."""
    xs, xt = _prep_arrays(source, target_x, features)
    # Median pairwise distance on a source subsample sets the RBF scale without using target labels
    sub = xs[:: max(1, len(xs) // 200)]
    sigma = float(np.median(cdist(sub, sub))) or 1.0
    t_mean = xt.mean(axis=0)
    groups = source[group_col].to_numpy()
    out = []
    for g in sorted(source[group_col].unique()):
        mask = groups == g
        xg = xs[mask]
        if metric == "centroid":
            d = float(np.linalg.norm(xg.mean(axis=0) - t_mean))
        elif metric == "mmd":
            d = float(np.sqrt(_rbf_mmd2(xg, xt, sigma)))
        elif metric == "meta_hybrid":
            d = float(np.sqrt(_rbf_mmd2(xg, xt, sigma))) + 0.5 * _meta_mismatch(
                source.iloc[mask], target_x, meta_cols or []
            )
        else:
            raise ValueError(f"unknown metric {metric}")
        out.append((g, d))
    out.sort(key=lambda pair: pair[1])
    return out


def source_distance_quantile(
    source: pd.DataFrame,
    features: list[str],
    metric: str = "mmd",
    group_col: str = "process",
    q: float = 0.5,
) -> float:
    """Unsupervised distance threshold calibrated from pairwise distances among source groups."""
    groups = sorted(source[group_col].unique())
    if len(groups) < 2:
        return float("inf")
    dists = []
    for g in groups:
        rest = source[source[group_col] != g]
        tgt_g = source[source[group_col] == g]
        for _, d in rank_neighbors(rest, tgt_g, features, metric=metric, group_col=group_col):
            dists.append(d)
    return float(np.quantile(dists, q))


def select_neighbors(
    source: pd.DataFrame,
    ranking: list[tuple[object, float]],
    k: int,
    max_dist: float | None = None,
    group_col: str = "process",
) -> pd.DataFrame:
    """Take top-k neighbors, abstaining on any group farther than max_dist."""
    # Abstaining on far groups avoids irreducible context-contamination error (Li, 2026, arXiv:2612.12150)
    kept = [g for g, d in ranking[:k] if max_dist is None or d <= max_dist]
    if not kept:
        return source.iloc[0:0].copy()
    return source[source[group_col].isin(kept)].reset_index(drop=True)


def adaptive_context(
    source: pd.DataFrame,
    ranking: list[tuple[object, float]],
    n_target: int,
    k_cold: int = 3,
    max_dist: float | None = None,
    switch_n: int = 3,
    group_col: str = "process",
) -> pd.DataFrame:
    """Use top-k MMD selection at cold start (n < switch_n), then broaden to all non-abstained sources."""
    k = len(ranking) if n_target >= switch_n else k_cold
    return select_neighbors(source, ranking, k=k, max_dist=max_dist, group_col=group_col)


def make_foreign_distractors(
    source: pd.DataFrame,
    features: list[str],
    n_groups: int = 4,
    rows_per_group: int = 40,
    shift_sd: float = 4.0,
    seed: int = 0,
    group_col: str = "process",
) -> pd.DataFrame:
    """Synthesize out-of-domain distractor groups with shifted features and adversarial targets."""
    rng = np.random.default_rng(seed)
    xs = source[features].to_numpy(float)
    all_nan = np.all(np.isnan(xs), axis=0)
    mu = np.zeros(xs.shape[1], dtype=float)
    sd = np.ones(xs.shape[1], dtype=float)
    if not np.all(all_nan):
        mu[~all_nan] = np.nanmean(xs[:, ~all_nan], axis=0)
        s = np.nanstd(xs[:, ~all_nan], axis=0)
        sd[~all_nan] = np.where(s < 1e-8, 1.0, s)
    y_mu = float(source["y"].mean())
    y_sd = float(source["y"].std()) or 1.0
    base_id = int(source[group_col].max()) + 100
    frames = []
    for i in range(n_groups):
        direction = rng.choice([-1.0, 1.0], size=len(features))
        x_f = mu + shift_sd * direction * sd + rng.normal(0.0, 0.5, size=(rows_per_group, len(features))) * sd
        # Opposite-sign/shifted targets so accepting a foreign group causes real negative transfer
        y_f = y_mu + rng.choice([-3.0, 3.0]) * y_sd + rng.normal(0.0, y_sd, size=rows_per_group)
        df = pd.DataFrame(x_f, columns=features)
        df["y"] = y_f
        df[group_col] = base_id + i
        if "family" in source.columns:
            df["family"] = f"foreign_{i}"
        frames.append(df)
    return pd.concat(frames, ignore_index=True)


def oracle_ranking(
    source: pd.DataFrame,
    train: pd.DataFrame,
    test: pd.DataFrame,
    features: list[str],
    method: str = "tabicl_transfer",
    group_col: str = "process",
) -> list[tuple[object, float]]:
    """Upper-bound ranking: sort source groups by actual test RMSE when used alone."""
    y_te = test["y"].to_numpy(float)
    scored = []
    for g in sorted(source[group_col].unique()):
        sub = source[source[group_col] == g].reset_index(drop=True)
        mu = fit_predict(method, sub, train, test, features)[0]
        rmse = float(np.sqrt(np.mean((mu - y_te) ** 2)))
        scored.append((g, rmse))
    scored.sort(key=lambda pair: pair[1])
    return scored
