"""v14: Few-Shot In-Context World Model on frozen DINOv2 latents (TabICL vs MLP vs GP vs CatBoost vs Ridge)."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import RBF, ConstantKernel, WhiteKernel
from sklearn.linear_model import Ridge
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler

from ramp_transfer.models import _catboost, _tabicl_fit_predict
from ramp_transfer.world_model import (
    GOAL_POS,
    GOAL_R,
    OBS_POS,
    OBS_R,
    PUCK_R,
    SOURCE_REGIMES,
    TARGET_REGIMES,
    embed_images_dinov2,
    generate_episodes,
    render_frame,
)

matplotlib.use("Agg")

CACHE_PATH = Path("data/raw/world_model/v14_dinov2_cache.npz")
OUT_DIR = Path("results/v14")
LATENT_K = 12


def _build_or_load_dataset(quick: bool = False) -> tuple[pd.DataFrame, dict[str, np.ndarray]]:
    """Generate episodes for all 6 regimes and embed all frames with frozen DINOv2-small (cached)."""
    n_src_ep = 10 if quick else 20
    n_tgt_train_ep = 16 if quick else 36
    n_tgt_test_ep = 6 if quick else 12
    steps_per_ep = 5

    cache_file = CACHE_PATH.with_name("v14_dinov2_quick.npz" if quick else "v14_dinov2_cache.npz")
    meta_file = cache_file.with_suffix(".parquet")
    if cache_file.exists() and meta_file.exists():
        df = pd.read_parquet(meta_file)
        z = np.load(cache_file)
        return df, {k: z[k] for k in z.files}

    rows = []
    for i, r in enumerate(SOURCE_REGIMES):
        for row in generate_episodes(r, n_episodes=n_src_ep, steps_per_ep=steps_per_ep, seed=100 + i):
            row["split"] = "source"
            rows.append(row)
    for i, r in enumerate(TARGET_REGIMES):
        for row in generate_episodes(r, n_episodes=n_tgt_train_ep, steps_per_ep=steps_per_ep, seed=200 + i):
            row["split"] = "train"
            rows.append(row)
        for row in generate_episodes(r, n_episodes=n_tgt_test_ep, steps_per_ep=steps_per_ep, seed=300 + i):
            row["split"] = "test"
            rows.append(row)

    df = pd.DataFrame(rows).reset_index(drop=True)
    # Render start (t) and end (t+1) frames. Within an episode, t+1 of step s == t of step s+1,
    # so deduplicate by quantized (x, y) to save ~40% embedding time.
    coords = []
    key_to_idx: dict[tuple[float, float], int] = {}
    idx0, idx1 = [], []
    for r in df.itertuples(index=False):
        k0 = (round(r.x0, 6), round(r.y0, 6))
        if k0 not in key_to_idx:
            key_to_idx[k0] = len(coords)
            coords.append(k0)
        idx0.append(key_to_idx[k0])

        k1 = (round(r.x1, 6), round(r.y1, 6))
        if k1 not in key_to_idx:
            key_to_idx[k1] = len(coords)
            coords.append(k1)
        idx1.append(key_to_idx[k1])

    df["f0"] = idx0
    df["f1"] = idx1
    print(f"Rendering & embedding {len(coords)} unique frames with DINOv2-small...", flush=True)
    images = [render_frame(x, y, size=224) for x, y in coords]
    emb = embed_images_dinov2(images, batch_size=32, return_patches=False)

    cache_file.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(meta_file, index=False)
    np.savez_compressed(cache_file, **emb)
    return df, emb


def _fit_predict_1d(
    method: str,
    x_tr: np.ndarray,
    y_tr: np.ndarray,
    x_te: np.ndarray,
    sample_weight: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Predict 1D target with (mean, lo80, hi80)."""
    n = len(x_tr)
    nan = np.full(len(x_te), np.nan)
    if n < 2:
        return np.full(len(x_te), float(np.mean(y_tr)) if n else 0.0), nan, nan

    if method == "ridge":
        sc = StandardScaler().fit(x_tr)
        m = Ridge(alpha=1.0).fit(sc.transform(x_tr), y_tr, sample_weight=sample_weight)
        return m.predict(sc.transform(x_te)), nan, nan

    if method == "mlp":
        sc = StandardScaler().fit(x_tr)
        m = MLPRegressor(
            hidden_layer_sizes=(64, 32),
            alpha=1e-2,
            max_iter=600,
            early_stopping=False,
            random_state=0,
        )
        m.fit(sc.transform(x_tr), y_tr)
        return m.predict(sc.transform(x_te)), nan, nan

    if method == "gp":
        sc = StandardScaler().fit(x_tr)
        tr_s, te_s = sc.transform(x_tr), sc.transform(x_te)
        kernel = ConstantKernel() * RBF(np.ones(tr_s.shape[1])) + WhiteKernel(1e-2)
        gp = GaussianProcessRegressor(kernel, normalize_y=True, n_restarts_optimizer=0, random_state=0)
        gp.fit(tr_s, y_tr)
        mu, sd = gp.predict(te_s, return_std=True)
        return mu, mu - 1.2816 * sd, mu + 1.2816 * sd

    if method == "catboost":
        if n < 4:
            return np.full(len(x_te), float(np.mean(y_tr))), nan, nan
        m = _catboost()
        m.fit(x_tr, y_tr, sample_weight=sample_weight)
        return m.predict(x_te), nan, nan

    if method == "tabicl":
        return _tabicl_fit_predict(x_tr, y_tr, x_te)

    raise ValueError(method)


def _prepare_latent_features(
    emb_mat: np.ndarray,
    tr_df: pd.DataFrame,
    te_df: pd.DataFrame,
    k: int = LATENT_K,
    extra_fit_df: pd.DataFrame | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, PCA]:
    """Fit PCA strictly on training (and optional source) frames; return (X_tr, X_te, Z1_tr, Z1_te, pca)."""
    fit_idx = np.unique(np.concatenate([tr_df["f0"].to_numpy(), tr_df["f1"].to_numpy()]))
    if extra_fit_df is not None and len(extra_fit_df) > 0:
        src_idx = np.unique(np.concatenate([extra_fit_df["f0"].to_numpy(), extra_fit_df["f1"].to_numpy()]))
        fit_idx = np.unique(np.concatenate([fit_idx, src_idx]))

    n_comp = min(k, len(fit_idx) - 1, emb_mat.shape[1])
    pca = PCA(n_components=n_comp, random_state=0).fit(emb_mat[fit_idx])

    z0_tr = pca.transform(emb_mat[tr_df["f0"].to_numpy()])
    z1_tr = pca.transform(emb_mat[tr_df["f1"].to_numpy()])
    z0_te = pca.transform(emb_mat[te_df["f0"].to_numpy()])
    z1_te = pca.transform(emb_mat[te_df["f1"].to_numpy()])

    act_tr = tr_df[["fx", "fy"]].to_numpy(float)
    act_te = te_df[["fx", "fy"]].to_numpy(float)
    return np.hstack([z0_tr, act_tr]), np.hstack([z0_te, act_te]), z1_tr, z1_te, pca


def run_exp1_few_shot(df: pd.DataFrame, emb: dict[str, np.ndarray], quick: bool) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Exp 1: Few-Shot World Model from scratch (pixels via DINOv2 + action -> next position & next latent)."""
    ns = [5, 10, 20, 40, 80] if quick else [5, 10, 20, 40, 80, 160]
    seeds = [0, 1, 2] if quick else [0, 1, 2, 3, 4]
    methods = ["ridge", "mlp", "gp", "catboost", "tabicl"]

    rows = []
    for regime in TARGET_REGIMES:
        tr_pool = df[(df["regime"] == regime.name) & (df["split"] == "train")].reset_index(drop=True)
        te = df[(df["regime"] == regime.name) & (df["split"] == "test")].reset_index(drop=True)
        y_te_xy = te[["x1", "y1"]].to_numpy(float)
        # Persistence baseline (oracle current position)
        pers_err = float(
            np.mean(np.hypot(te["x0"].to_numpy() - te["x1"].to_numpy(), te["y0"].to_numpy() - te["y1"].to_numpy()))
        )

        for n in ns:
            if n > len(tr_pool):
                continue
            for seed in seeds:
                rng = np.random.default_rng(1000 * seed + n)
                sub = tr_pool.iloc[rng.choice(len(tr_pool), size=n, replace=False)].reset_index(drop=True)
                x_tr, x_te, z1_tr, z1_te, _ = _prepare_latent_features(emb["spatial"], sub, te, k=LATENT_K)
                z0_te = x_te[:, : z1_te.shape[1]]
                lat_pers_rmse = float(np.sqrt(np.mean((z0_te - z1_te) ** 2)))

                rows.append(
                    {
                        "regime": regime.name,
                        "n": n,
                        "seed": seed,
                        "method": "persistence",
                        "dist_err": pers_err,
                        "cov80": np.nan,
                        "latent_rmse": lat_pers_rmse,
                    }
                )

                for m in methods:
                    px, lox, hix = _fit_predict_1d(m, x_tr, sub["x1"].to_numpy(float), x_te)
                    py, loy, hiy = _fit_predict_1d(m, x_tr, sub["y1"].to_numpy(float), x_te)
                    dist_err = float(np.mean(np.hypot(px - y_te_xy[:, 0], py - y_te_xy[:, 1])))
                    if not np.isnan(lox).any():
                        cx = (y_te_xy[:, 0] >= lox) & (y_te_xy[:, 0] <= hix)
                        cy = (y_te_xy[:, 1] >= loy) & (y_te_xy[:, 1] <= hiy)
                        cov80 = float(0.5 * (cx.mean() + cy.mean()))
                    else:
                        cov80 = np.nan

                    # Also evaluate latent dynamics on top 4 PCA dims (fast and clean)
                    n_lat = min(4, z1_tr.shape[1])
                    lat_sq = []
                    for d in range(n_lat):
                        dz_tr = z1_tr[:, d] - x_tr[:, d]
                        dz_hat, _, _ = _fit_predict_1d(m, x_tr, dz_tr, x_te)
                        lat_sq.append((x_te[:, d] + dz_hat - z1_te[:, d]) ** 2)
                    lat_rmse = float(np.sqrt(np.mean(lat_sq)))

                    rows.append(
                        {
                            "regime": regime.name,
                            "n": n,
                            "seed": seed,
                            "method": m,
                            "dist_err": dist_err,
                            "cov80": cov80,
                            "latent_rmse": lat_rmse,
                        }
                    )
            print(f"  Exp1 {regime.name} n={n} done", flush=True)

    # Global vs Spatial ablation
    gvs_rows = []
    for regime in TARGET_REGIMES:
        tr_pool = df[(df["regime"] == regime.name) & (df["split"] == "train")].reset_index(drop=True)
        te = df[(df["regime"] == regime.name) & (df["split"] == "test")].reset_index(drop=True)
        y_te_xy = te[["x1", "y1"]].to_numpy(float)
        for rep in ["global", "spatial"]:
            for n in [10, 40, 80] if quick else [10, 40, 160]:
                if n > len(tr_pool):
                    continue
                for seed in seeds[:3]:
                    rng = np.random.default_rng(5000 * seed + n)
                    sub = tr_pool.iloc[rng.choice(len(tr_pool), size=n, replace=False)].reset_index(drop=True)
                    x_tr, x_te, _, _, _ = _prepare_latent_features(emb[rep], sub, te, k=LATENT_K)
                    for m in ["tabicl", "catboost", "mlp"]:
                        px, _, _ = _fit_predict_1d(m, x_tr, sub["x1"].to_numpy(float), x_te)
                        py, _, _ = _fit_predict_1d(m, x_tr, sub["y1"].to_numpy(float), x_te)
                        gvs_rows.append(
                            {
                                "regime": regime.name,
                                "rep": rep,
                                "n": n,
                                "seed": seed,
                                "method": m,
                                "dist_err": float(np.mean(np.hypot(px - y_te_xy[:, 0], py - y_te_xy[:, 1]))),
                            }
                        )
    return pd.DataFrame(rows), pd.DataFrame(gvs_rows)


def run_exp2_transfer(df: pd.DataFrame, emb: dict[str, np.ndarray], quick: bool) -> pd.DataFrame:
    """Exp 2: Physics-shift transfer from 4 historical physics worlds to unseen target worlds."""
    ns = [0, 3, 5, 10, 20, 40]
    seeds = [0, 1, 2] if quick else [0, 1, 2, 3, 4]
    src = df[df["split"] == "source"].reset_index(drop=True)
    src_regimes = [r.name for r in SOURCE_REGIMES]

    rows = []
    for regime in TARGET_REGIMES:
        tr_pool = df[(df["regime"] == regime.name) & (df["split"] == "train")].reset_index(drop=True)
        te = df[(df["regime"] == regime.name) & (df["split"] == "test")].reset_index(drop=True)
        y_te_xy = te[["x1", "y1"]].to_numpy(float)
        all_names = src_regimes + [regime.name]

        for n in ns:
            for seed in seeds:
                rng = np.random.default_rng(2000 * seed + n)
                sub = (
                    tr_pool.iloc[rng.choice(len(tr_pool), size=n, replace=False)].reset_index(drop=True)
                    if n > 0
                    else tr_pool.iloc[:0].copy()
                )
                ctx_df = pd.concat([src, sub], ignore_index=True)

                # Fit PCA strictly on source + target-train frames
                x_ctx_base, x_te_base, _, _, pca = _prepare_latent_features(
                    emb["spatial"], ctx_df, te, k=LATENT_K
                )
                oh_ctx = np.stack([(ctx_df["regime"] == r).to_numpy(float) for r in all_names], axis=1)
                oh_te = np.stack([(te["regime"] == r).to_numpy(float) for r in all_names], axis=1)
                x_ctx = np.hstack([x_ctx_base, oh_ctx])
                x_te_p = np.hstack([x_te_base, oh_te])

                # Target-only baselines on same PCA
                d_z = x_te_base.shape[1] - 2
                z0_sub = pca.transform(emb["spatial"][sub["f0"].to_numpy()]) if n > 0 else np.zeros((0, d_z))
                x_sub = (
                    np.hstack([z0_sub, sub[["fx", "fy"]].to_numpy(float)])
                    if n > 0
                    else np.zeros((0, x_te_base.shape[1]))
                )

                w = np.ones(len(ctx_df), dtype=float)
                if n > 0:
                    w[len(src) :] = min(40.0, max(1.0, len(src) / n))

                configs = [
                    ("tabicl_transfer", "tabicl", x_ctx, ctx_df, x_te_p, None),
                    ("catboost_pooled", "catboost", x_ctx, ctx_df, x_te_p, None),
                    ("catboost_weighted", "catboost", x_ctx, ctx_df, x_te_p, w),
                    ("mlp_pooled", "mlp", x_ctx, ctx_df, x_te_p, None),
                ]
                if n >= 3:
                    configs += [
                        ("tabicl_target", "tabicl", x_sub, sub, x_te_base, None),
                        ("catboost_target", "catboost", x_sub, sub, x_te_base, None),
                    ]

                for tag, m, x_fit, fit_df, x_eval, sw in configs:
                    px, lox, hix = _fit_predict_1d(m, x_fit, fit_df["x1"].to_numpy(float), x_eval, sample_weight=sw)
                    py, loy, hiy = _fit_predict_1d(m, x_fit, fit_df["y1"].to_numpy(float), x_eval, sample_weight=sw)
                    dist_err = float(np.mean(np.hypot(px - y_te_xy[:, 0], py - y_te_xy[:, 1])))
                    cov80 = (
                        float(
                            0.5
                            * (
                                ((y_te_xy[:, 0] >= lox) & (y_te_xy[:, 0] <= hix)).mean()
                                + ((y_te_xy[:, 1] >= loy) & (y_te_xy[:, 1] <= hiy)).mean()
                            )
                        )
                        if not np.isnan(lox).any()
                        else np.nan
                    )
                    rows.append(
                        {
                            "regime": regime.name,
                            "n": n,
                            "seed": seed,
                            "method": tag,
                            "dist_err": dist_err,
                            "cov80": cov80,
                        }
                    )
            print(f"  Exp2 {regime.name} n={n} done", flush=True)

    return pd.DataFrame(rows)


def run_exp3_rollout(
    df: pd.DataFrame,
    emb: dict[str, np.ndarray],
    quick: bool,
) -> tuple[pd.DataFrame, dict]:
    """Exp 3: 5-step open-loop rollout in DINOv2 latent space + visual trajectory export."""
    regime = TARGET_REGIMES[0]  # heavy_slate
    tr_pool = df[(df["regime"] == regime.name) & (df["split"] == "train")].reset_index(drop=True)
    te = df[(df["regime"] == regime.name) & (df["split"] == "test")].reset_index(drop=True)
    n_train = 25 if quick else 40
    rng = np.random.default_rng(7)
    sub = tr_pool.iloc[rng.choice(len(tr_pool), size=n_train, replace=False)].reset_index(drop=True)

    k = 8
    x_tr, _, z1_tr, _, pca = _prepare_latent_features(emb["spatial"], sub, te, k=k)
    z0_tr = x_tr[:, :k]
    dz_tr = z1_tr - z0_tr

    # Linear readout probe (trained strictly on training frames!) to decode latent -> (x, y)
    f_tr_idx = np.unique(np.concatenate([sub["f0"].to_numpy(), sub["f1"].to_numpy()]))
    coord_map = {}
    for r in sub.itertuples(index=False):
        coord_map[r.f0] = (r.x0, r.y0)
        coord_map[r.f1] = (r.x1, r.y1)
    z_probe = pca.transform(emb["spatial"][f_tr_idx])
    xy_probe = np.array([coord_map[i] for i in f_tr_idx])
    probe_x = Ridge(alpha=0.1).fit(z_probe, xy_probe[:, 0])
    probe_y = Ridge(alpha=0.1).fit(z_probe, xy_probe[:, 1])

    methods = ["ridge", "mlp", "catboost", "tabicl"]
    rollout_rows = []
    vis_example: dict = {}

    for ep_id, ep_df in te.groupby("ep"):
        ep_df = ep_df.sort_values("step").reset_index(drop=True)
        z_true_0 = pca.transform(emb["spatial"][[ep_df.loc[0, "f0"]]])[0]
        true_xy = [(ep_df.loc[0, "x0"], ep_df.loc[0, "y0"])] + [
            (r.x1, r.y1) for r in ep_df.itertuples(index=False)
        ]

        ep_preds: dict[str, list[tuple[float, float]]] = {}
        ep_spread: list[float] = []

        for m in methods:
            z_cur = z_true_0.copy()
            # Track Monte-Carlo / quantile spread for TabICL across horizon
            spread_acc = 0.0
            traj = [(float(probe_x.predict([z_cur])[0]), float(probe_y.predict([z_cur])[0]))]
            for h, r in enumerate(ep_df.itertuples(index=False), start=1):
                inp = np.concatenate([z_cur, [r.fx, r.fy]])[None, :]
                z_next = np.zeros(k)
                q_widths = []
                for d in range(k):
                    mu, lo, hi = _fit_predict_1d(m, x_tr, dz_tr[:, d], inp)
                    z_next[d] = z_cur[d] + float(mu[0])
                    if not np.isnan(lo[0]):
                        q_widths.append(float(hi[0] - lo[0]))
                z_cur = z_next
                px_h = float(probe_x.predict([z_cur])[0])
                py_h = float(probe_y.predict([z_cur])[0])
                traj.append((px_h, py_h))
                err_h = float(np.hypot(px_h - r.x1, py_h - r.y1))
                if q_widths:
                    spread_acc = float(np.hypot(spread_acc, np.mean(q_widths)))
                rollout_rows.append(
                    {
                        "ep": int(ep_id),
                        "horizon": h,
                        "method": m,
                        "dist_err": err_h,
                        "uncertainty": spread_acc if q_widths else np.nan,
                    }
                )
            ep_preds[m] = traj
            if m == "tabicl":
                ep_spread = [
                    r["uncertainty"]
                    for r in rollout_rows
                    if r["ep"] == int(ep_id) and r["method"] == "tabicl"
                ]

        if not vis_example:
            vis_example = {
                "x0": float(ep_df.loc[0, "x0"]),
                "y0": float(ep_df.loc[0, "y0"]),
                "true_xy": true_xy,
                "preds": ep_preds,
                "tabicl_unc": ep_spread,
                "n_train": n_train,
            }

    return pd.DataFrame(rollout_rows), vis_example


def _make_plots(exp1: pd.DataFrame, exp2: pd.DataFrame, exp3: pd.DataFrame, vis: dict) -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Few-shot + Transfer curves
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.4))
    palette = {
        "tabicl": "#d95f02",
        "tabicl_transfer": "#d95f02",
        "tabicl_target": "#fdae6b",
        "gp": "#7570b3",
        "catboost": "#1b9e77",
        "catboost_weighted": "#1b9e77",
        "catboost_pooled": "#66c2a5",
        "mlp": "#e7298a",
        "mlp_pooled": "#e7298a",
        "ridge": "#666666",
        "persistence": "#bbbbbb",
    }
    ax = axes[0]
    for m in ["persistence", "ridge", "mlp", "catboost", "gp", "tabicl"]:
        g = exp1[exp1["method"] == m].groupby("n")["dist_err"].mean()
        if len(g):
            ls = "--" if m == "persistence" else "-"
            ax.plot(g.index, g.values, marker="o", lw=2.2 if m == "tabicl" else 1.6, ls=ls, color=palette[m], label=m)
    ax.set_title("Exp 1: Few-Shot World Model (DINOv2 pixels + action)")
    ax.set_xlabel("Observed transitions n (new physics world)")
    ax.set_ylabel("Next-position error (arena units, lower = better)")
    ax.grid(alpha=0.25)
    ax.legend(frameon=False, fontsize=8.5)

    ax = axes[1]
    for m in ["mlp_pooled", "catboost_pooled", "catboost_weighted", "tabicl_target", "tabicl_transfer"]:
        g = exp2[exp2["method"] == m].groupby("n")["dist_err"].mean()
        if len(g):
            ax.plot(g.index, g.values, marker="o", lw=2.2 if m == "tabicl_transfer" else 1.6, color=palette[m], label=m)
    ax.set_title("Exp 2: Physics-Shift Transfer (4 source -> unseen world)")
    ax.set_xlabel("Observed transitions n in unseen physics world")
    ax.set_ylabel("Next-position error (arena units, lower = better)")
    ax.grid(alpha=0.25)
    ax.legend(frameon=False, fontsize=8.5)

    fig.tight_layout()
    fig.savefig(OUT_DIR / "few_shot_world_model.png", dpi=160)
    plt.close(fig)

    # 2. Visual DINOv2 Patch-PCA + 5-step rollout preview
    frame = render_frame(vis["x0"], vis["y0"], size=224)
    p_out = embed_images_dinov2([frame], batch_size=1, return_patches=True)
    patches = p_out["patches"][0]  # (16, 16, 384)
    flat = patches.reshape(-1, patches.shape[-1])
    rgb = PCA(n_components=3, random_state=0).fit_transform(flat)
    rgb = (rgb - rgb.min(0)) / (rgb.max(0) - rgb.min(0) + 1e-8)
    pca_img = rgb.reshape(patches.shape[0], patches.shape[1], 3)

    fig, axes = plt.subplots(1, 3, figsize=(13.0, 4.2))
    axes[0].imshow(frame)
    axes[0].set_title("Real tabletop frame (t = 0)")
    axes[0].axis("off")

    axes[1].imshow(pca_img, interpolation="nearest")
    axes[1].set_title("DINOv2 16x16 Patch-PCA view")
    axes[1].axis("off")

    ax = axes[2]
    ax.set_xlim(0, 1)
    ax.set_ylim(1, 0)
    ax.set_aspect("equal")
    ax.add_patch(plt.Circle(GOAL_POS, GOAL_R, color="#d4ecde", ec="#42996c", lw=1.5))
    ax.add_patch(plt.Circle(OBS_POS, OBS_R, color="#4e5460", ec="#2d323a", lw=1.5))
    tx, ty = zip(*vis["true_xy"], strict=True)
    ax.plot(tx, ty, "-o", color="#111111", lw=2.3, ms=5, label="True physics")
    for m, col in [("mlp", "#e7298a"), ("catboost", "#1b9e77"), ("tabicl", "#d95f02")]:
        px, py = zip(*vis["preds"][m], strict=True)
        ax.plot(px, py, "--o", color=col, lw=1.8, ms=4, label=m)
    # Draw TabICL uncertainty circles growing over rollout horizon
    for (px, py), rad in zip(vis["preds"]["tabicl"][1:], vis["tabicl_unc"], strict=False):
        if not np.isnan(rad):
            ax.add_patch(plt.Circle((px, py), min(0.18, rad * 0.025), color="#d95f02", alpha=0.14))
    ax.add_patch(plt.Circle((tx[0], ty[0]), PUCK_R * 0.45, color="#da5238", zorder=5))
    ax.set_title(f"5-step open-loop rollout (n={vis['n_train']})")
    ax.legend(frameon=False, fontsize=8, loc="lower left")
    ax.grid(alpha=0.2)

    fig.tight_layout()
    fig.savefig(OUT_DIR / "dino_rollout_preview.png", dpi=160)
    plt.close(fig)


def _df_md(df: pd.DataFrame) -> str:
    df_r = df.reset_index()
    cols = [str(c) for c in df_r.columns]
    header = "| " + " | ".join(cols) + " |"
    sep = "| " + " | ".join(["---"] * len(cols)) + " |"
    body = [
        "| " + " | ".join("" if pd.isna(v) else str(v) for v in row) + " |"
        for row in df_r.itertuples(index=False, name=None)
    ]
    return "\n".join([header, sep, *body])


def _write_summary(exp1: pd.DataFrame, gvs: pd.DataFrame, exp2: pd.DataFrame, exp3: pd.DataFrame) -> None:
    lines = ["# v14: Few-Shot In-Context World Model (DINOv2 + TabICL)\n"]

    lines.append("## Exp 1: Few-Shot World Model from Scratch (mean position error, lower = better)\n")
    piv1 = exp1.pivot_table(index="n", columns="method", values="dist_err", aggfunc="mean")
    cols1 = [c for c in ["persistence", "ridge", "mlp", "catboost", "gp", "tabicl"] if c in piv1.columns]
    lines.append(_df_md(piv1[cols1].round(4)))
    lines.append("\n### Exp 1b: 80% interval coverage (TabICL vs GP)\n")
    cov = exp1[exp1["method"].isin(["tabicl", "gp"])].pivot_table(
        index="n", columns="method", values="cov80", aggfunc="mean"
    )
    lines.append(_df_md(cov.round(3)))

    lines.append("\n### Exp 1c: DINOv2 Global (CLS+mean) vs Spatial (2x2 patches)\n")
    piv_g = gvs.pivot_table(index=["n", "method"], columns="rep", values="dist_err", aggfunc="mean")
    lines.append(_df_md(piv_g.round(4)))

    lines.append("\n## Exp 2: Physics-Shift Transfer (4 source worlds -> unseen target world)\n")
    piv2 = exp2.pivot_table(index="n", columns="method", values="dist_err", aggfunc="mean")
    order2 = ["mlp_pooled", "catboost_pooled", "catboost_weighted", "tabicl_target", "tabicl_transfer"]
    cols2 = [c for c in order2 if c in piv2.columns]
    lines.append(_df_md(piv2[cols2].round(4)))

    lines.append("\n## Exp 3: 5-step Open-Loop Latent Rollout Error (heavy_slate)\n")
    piv3 = exp3.pivot_table(index="horizon", columns="method", values="dist_err", aggfunc="mean")
    lines.append(_df_md(piv3.round(4)))
    unc = exp3[exp3["method"] == "tabicl"].groupby("horizon")["uncertainty"].mean()
    unc_str = ", ".join(f"h{h}={v:.3f}" for h, v in unc.items())
    lines.append("\nTabICL mean latent uncertainty growth over horizon h=1..5: " + unc_str)

    (OUT_DIR / "summary.md").write_text("\n".join(lines) + "\n")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    args = ap.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    df, emb = _build_or_load_dataset(quick=args.quick)

    print("Running Exp 1 (Few-Shot World Model + Global vs Spatial)...", flush=True)
    exp1, gvs = run_exp1_few_shot(df, emb, quick=args.quick)
    exp1.to_csv(OUT_DIR / "exp1_few_shot.csv", index=False)
    gvs.to_csv(OUT_DIR / "exp1_global_vs_spatial.csv", index=False)

    print("Running Exp 2 (Physics-Shift Transfer)...", flush=True)
    exp2 = run_exp2_transfer(df, emb, quick=args.quick)
    exp2.to_csv(OUT_DIR / "exp2_physics_transfer.csv", index=False)

    print("Running Exp 3 (5-step Open-Loop Latent Rollout)...", flush=True)
    exp3, vis = run_exp3_rollout(df, emb, quick=args.quick)
    exp3.to_csv(OUT_DIR / "exp3_rollout.csv", index=False)

    _make_plots(exp1, exp2, exp3, vis)
    _write_summary(exp1, gvs, exp2, exp3)
    print("\n" + (OUT_DIR / "summary.md").read_text(), flush=True)


if __name__ == "__main__":
    main()
