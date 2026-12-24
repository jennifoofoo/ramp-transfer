"""v15: DINOv2 Patch-Level Few-Shot Anomaly Detection + Cross-Category Transfer (MVTec AD)."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image
from sklearn.decomposition import PCA
from sklearn.metrics import roc_auc_score

from ramp_transfer.models import fit_predict_proba
from ramp_transfer.mvtec import (
    DEFAULT_CATS,
    SIGNATURE_COLS,
    download_mvtec_subset,
    embed_mvtec_dinov2,
    extract_anomaly_signatures,
    patch_distance_maps,
)

matplotlib.use("Agg")

DATA_DIR = Path("data/raw/mvtec")
CACHE_NPZ = DATA_DIR / "dinov2_small_cache.npz"
CACHE_META = DATA_DIR / "metadata.parquet"
OUT_DIR = Path("results/v15")


def _load_or_embed() -> tuple[pd.DataFrame, np.ndarray, np.ndarray]:
    if CACHE_NPZ.exists() and CACHE_META.exists():
        meta = pd.read_parquet(CACHE_META)
        z = np.load(CACHE_NPZ)
        return meta, z["cls"], z["patches"]

    meta = download_mvtec_subset(DATA_DIR, categories=DEFAULT_CATS, n_train_good=16)
    print(f"Embedding {len(meta)} real MVTec AD photos with DINOv2-small...", flush=True)
    cls, patches = embed_mvtec_dinov2(meta["path"].tolist(), batch_size=32)
    meta.to_parquet(CACHE_META, index=False)
    np.savez_compressed(CACHE_NPZ, cls=cls, patches=patches)
    return meta, cls, patches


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


def _build_signatures(
    meta: pd.DataFrame,
    cls: np.ndarray,
    patches: np.ndarray,
    k_ref: int,
) -> tuple[pd.DataFrame, dict[str, np.ndarray]]:
    """Compute patch anomaly signatures for every category using strictly k_ref train/good photos."""
    sig_frames = []
    dmaps: dict[str, np.ndarray] = {}
    for cat in DEFAULT_CATS:
        tr_idx = meta[(meta["category"] == cat) & (meta["split"] == "train")].index.to_numpy()[:k_ref]
        te_df = meta[(meta["category"] == cat) & (meta["split"] == "test")].copy()
        te_idx = te_df.index.to_numpy()

        d = patch_distance_maps(patches[te_idx], patches[tr_idx])
        sig = extract_anomaly_signatures(d, cls[te_idx], cls[tr_idx])
        sig["category"] = cat
        sig["label"] = te_df["label"].to_numpy(int)
        sig["defect"] = te_df["defect"].to_numpy()
        sig["path"] = te_df["path"].to_numpy()
        sig["orig_idx"] = te_idx
        sig_frames.append(sig)
        dmaps[cat] = d
    return pd.concat(sig_frames, ignore_index=True), dmaps


def run_benchmark(
    meta: pd.DataFrame,
    cls: np.ndarray,
    patches: np.ndarray,
    k_refs: list[int],
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, np.ndarray], pd.DataFrame]:
    """Run Exp A (k_ref sweep, zero-shot LOCO) and Exp B (few-shot m=0,4,8 labeled target photos at k_ref=4)."""
    exp_a_rows = []
    dmaps_k4: dict[str, np.ndarray] = {}
    sig_k4 = pd.DataFrame()

    for k_ref in k_refs:
        sig_df, dmaps = _build_signatures(meta, cls, patches, k_ref=k_ref)
        if k_ref == 4:
            dmaps_k4 = dmaps
            sig_k4 = sig_df.copy()

        for cat in DEFAULT_CATS:
            src = sig_df[sig_df["category"] != cat]
            tgt = sig_df[sig_df["category"] == cat]
            y_te = tgt["label"].to_numpy(int)

            # Unsupervised baselines (zero labeled defects anywhere)
            auc_global = float(roc_auc_score(y_te, tgt["cls_min_dist"].to_numpy()))
            auc_patch_max = float(roc_auc_score(y_te, tgt["max_d"].to_numpy()))
            auc_patch_top5 = float(roc_auc_score(y_te, tgt["top5_mean"].to_numpy()))

            # Zero-shot cross-category transfer (trained ONLY on the 7 other product categories!)
            x_src = src[SIGNATURE_COLS].to_numpy(float)
            y_src = src["label"].to_numpy(int)
            x_te = tgt[SIGNATURE_COLS].to_numpy(float)

            p_cb = fit_predict_proba("catboost", x_src, y_src, x_te)
            p_ti = fit_predict_proba("tabicl", x_src, y_src, x_te)

            for method, score in [
                ("global_cls_knn", auc_global),
                ("patch_max_unsup", auc_patch_max),
                ("patch_top5_unsup", auc_patch_top5),
                ("catboost_loco_m0", float(roc_auc_score(y_te, p_cb))),
                ("tabicl_loco_m0", float(roc_auc_score(y_te, p_ti))),
            ]:
                exp_a_rows.append({"k_ref": k_ref, "category": cat, "method": method, "auc": score})
        print(f"  Exp A k_ref={k_ref} done", flush=True)

    # Exp B: Few-shot labeled target examples (m = 0, 4, 8) at k_ref = 4
    # Compare: Global DINOv2 (PCA) + TabICL vs Patch-Signature + TabICL/CatBoost (with & without LOCO transfer)
    exp_b_rows = []
    for cat in DEFAULT_CATS:
        src = sig_k4[sig_k4["category"] != cat]
        tgt = sig_k4[sig_k4["category"] == cat].reset_index(drop=True)
        x_src = src[SIGNATURE_COLS].to_numpy(float)
        y_src = src["label"].to_numpy(int)
        pos_idx = np.where(tgt["label"].to_numpy() == 1)[0]
        neg_idx = np.where(tgt["label"].to_numpy() == 0)[0]

        for m in [4, 8]:
            for seed in range(5):
                rng = np.random.default_rng(100 * seed + m)
                n_pos = m // 2
                n_neg = m - n_pos
                sel = np.concatenate(
                    [
                        rng.choice(pos_idx, size=min(n_pos, len(pos_idx)), replace=False),
                        rng.choice(neg_idx, size=min(n_neg, len(neg_idx)), replace=False),
                    ]
                )
                mask = np.ones(len(tgt), dtype=bool)
                mask[sel] = False
                tr_t, te_t = tgt.iloc[sel], tgt.iloc[mask]
                y_tr_t, y_te_t = tr_t["label"].to_numpy(int), te_t["label"].to_numpy(int)
                if len(np.unique(y_te_t)) < 2:
                    continue

                # 1. Global DINOv2 (CLS + mean patch) + TabICL on m labeled target photos only
                g_all = np.hstack([cls[tgt["orig_idx"].to_numpy()], patches[tgt["orig_idx"].to_numpy()].mean(axis=1)])
                n_comp = min(8, len(sel) - 1)
                pca = PCA(n_components=n_comp, random_state=0).fit(g_all[sel])
                p_glob_ti = fit_predict_proba("tabicl", pca.transform(g_all[sel]), y_tr_t, pca.transform(g_all[mask]))

                # 2. Patch signatures: target-only vs LOCO transfer
                x_tr_t = tr_t[SIGNATURE_COLS].to_numpy(float)
                x_te_t = te_t[SIGNATURE_COLS].to_numpy(float)
                p_ti_tgt = fit_predict_proba("tabicl", x_tr_t, y_tr_t, x_te_t)
                p_ti_loco = fit_predict_proba(
                    "tabicl", np.vstack([x_src, x_tr_t]), np.concatenate([y_src, y_tr_t]), x_te_t
                )
                p_cb_loco = fit_predict_proba(
                    "catboost", np.vstack([x_src, x_tr_t]), np.concatenate([y_src, y_tr_t]), x_te_t
                )

                for method, score in [
                    ("patch_top5_unsup", float(roc_auc_score(y_te_t, te_t["top5_mean"].to_numpy()))),
                    ("global_tabicl_target", float(roc_auc_score(y_te_t, p_glob_ti))),
                    ("patch_tabicl_target", float(roc_auc_score(y_te_t, p_ti_tgt))),
                    ("patch_catboost_loco", float(roc_auc_score(y_te_t, p_cb_loco))),
                    ("patch_tabicl_loco", float(roc_auc_score(y_te_t, p_ti_loco))),
                ]:
                    exp_b_rows.append({"m": m, "category": cat, "seed": seed, "method": method, "auc": score})
        print(f"  Exp B {cat} done", flush=True)

    return pd.DataFrame(exp_a_rows), pd.DataFrame(exp_b_rows), dmaps_k4, sig_k4


def _make_plots(
    exp_a: pd.DataFrame,
    exp_b: pd.DataFrame,
    dmaps_k4: dict[str, np.ndarray],
    sig_k4: pd.DataFrame,
    patches: np.ndarray,
) -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Performance plots
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.4))
    colors = {
        "global_cls_knn": "#999999",
        "patch_max_unsup": "#7570b3",
        "patch_top5_unsup": "#386cb0",
        "catboost_loco_m0": "#1b9e77",
        "tabicl_loco_m0": "#d95f02",
        "global_tabicl_target": "#e7298a",
        "patch_tabicl_target": "#fdae6b",
        "patch_catboost_loco": "#1b9e77",
        "patch_tabicl_loco": "#d95f02",
    }

    ax = axes[0]
    for m in ["global_cls_knn", "patch_max_unsup", "patch_top5_unsup", "catboost_loco_m0", "tabicl_loco_m0"]:
        g = exp_a[exp_a["method"] == m].groupby("k_ref")["auc"].mean()
        ax.plot(g.index, g.values, marker="o", lw=2.2 if "tabicl" in m else 1.6, color=colors[m], label=m)
    ax.set_title("Exp A: Zero-Shot Anomaly AUC (8 MVTec categories)")
    ax.set_xlabel("Normal reference photos k_ref (0 defect photos of target)")
    ax.set_ylabel("Mean ROC-AUC across 8 unseen categories")
    ax.set_ylim(0.55, 1.0)
    ax.grid(alpha=0.25)
    ax.legend(frameon=False, fontsize=8.5)

    ax = axes[1]
    piv = exp_b.pivot_table(index="category", columns="method", values="auc", aggfunc="mean")
    order = ["global_tabicl_target", "patch_top5_unsup", "patch_catboost_loco", "patch_tabicl_loco"]
    piv = piv[[c for c in order if c in piv.columns]]
    x = np.arange(len(piv))
    w = 0.2
    for j, col in enumerate(piv.columns):
        ax.bar(x + (j - 1.5) * w, piv[col].to_numpy(), width=w, color=colors[col], label=col)
    ax.set_xticks(x)
    ax.set_xticklabels(piv.index, rotation=30, ha="right", fontsize=8.5)
    ax.set_ylim(0.5, 1.02)
    ax.set_ylabel("Mean ROC-AUC (k_ref=4, m=4..8)")
    ax.set_title("Exp B: Global vs. Patch-Level DINOv2 + TabICL")
    ax.grid(axis="y", alpha=0.25)
    ax.legend(frameon=False, fontsize=8)

    fig.tight_layout()
    fig.savefig(OUT_DIR / "mvtec_patch_auc.png", dpi=160)
    plt.close(fig)

    # 2. Visual Patch Anomaly Heatmaps on 4 real MVTec defect photos!
    showcase_cats = ["bottle", "cable", "hazelnut", "metal_nut"]
    fig, axes = plt.subplots(len(showcase_cats), 3, figsize=(10.5, 12.2))
    for r, cat in enumerate(showcase_cats):
        sub = sig_k4[(sig_k4["category"] == cat) & (sig_k4["label"] == 1)].reset_index(drop=True)
        # Pick a clear, representative defect (75th percentile max_d)
        pick = int(np.argsort(sub["max_d"].to_numpy())[int(0.75 * len(sub))])
        row = sub.iloc[pick]
        orig_idx = int(row["orig_idx"])
        # Find its position in dmaps_k4[cat]
        cat_all = sig_k4[sig_k4["category"] == cat].reset_index(drop=True)
        pos_in_cat = int(np.where(cat_all["orig_idx"].to_numpy() == orig_idx)[0][0])
        dmap = dmaps_k4[cat][pos_in_cat]
        g = int(round(len(dmap) ** 0.5))
        heat = dmap.reshape(g, g)
        heat_norm = (heat - heat.min()) / (heat.max() - heat.min() + 1e-8)

        im = Image.open(row["path"]).convert("RGB").resize((224, 224))
        p_feat = patches[orig_idx]  # (256, 384)
        rgb = PCA(n_components=3, random_state=0).fit_transform(p_feat)
        rgb = (rgb - rgb.min(0)) / (rgb.max(0) - rgb.min(0) + 1e-8)
        pca_im = rgb.reshape(g, g, 3)

        axes[r, 0].imshow(im)
        axes[r, 0].set_title(f"{cat}: {row['defect']}", fontsize=10)
        axes[r, 0].axis("off")

        axes[r, 1].imshow(pca_im, interpolation="nearest")
        axes[r, 1].set_title("DINOv2 16x16 Patch-PCA", fontsize=10)
        axes[r, 1].axis("off")

        axes[r, 2].imshow(im)
        axes[r, 2].imshow(
            Image.fromarray((heat_norm * 255).astype(np.uint8)).resize((224, 224), Image.Resampling.BILINEAR),
            cmap="inferno",
            alpha=0.52,
        )
        axes[r, 2].set_title(f"Few-shot anomaly map (k=4, max={row['max_d']:.2f})", fontsize=10)
        axes[r, 2].axis("off")

    fig.tight_layout()
    fig.savefig(OUT_DIR / "dino_patch_anomalies.png", dpi=160)
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    args = ap.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    meta, cls, patches = _load_or_embed()
    k_refs = [1, 4, 16] if args.quick else [1, 2, 4, 8, 16]
    exp_a, exp_b, dmaps_k4, sig_k4 = run_benchmark(meta, cls, patches, k_refs=k_refs)
    exp_a.to_csv(OUT_DIR / "exp_a_zeroshot_loco.csv", index=False)
    exp_b.to_csv(OUT_DIR / "exp_b_fewshot.csv", index=False)
    _make_plots(exp_a, exp_b, dmaps_k4, sig_k4, patches)

    piv_a = exp_a.pivot_table(index="k_ref", columns="method", values="auc", aggfunc="mean")
    cols_a = ["global_cls_knn", "patch_max_unsup", "patch_top5_unsup", "catboost_loco_m0", "tabicl_loco_m0"]
    piv_cat = exp_a[exp_a["k_ref"] == 4].pivot_table(index="category", columns="method", values="auc", aggfunc="mean")
    piv_b = exp_b.pivot_table(index="m", columns="method", values="auc", aggfunc="mean")
    cols_b = [
        "global_tabicl_target",
        "patch_tabicl_target",
        "patch_top5_unsup",
        "patch_catboost_loco",
        "patch_tabicl_loco",
    ]

    summary = "\n".join(
        [
            "# v15: DINOv2 Patch-Level Few-Shot Anomaly Detection + Cross-Category Transfer (MVTec AD)\n",
            "## Exp A: Zero-Shot Defect Detection (mean ROC-AUC over 8 unseen MVTec categories)\n",
            _df_md(piv_a[cols_a].round(4)),
            "\n### Per-category ROC-AUC at k_ref = 4 (0 defect photos of target category)\n",
            _df_md(piv_cat[cols_a].round(4)),
            "\n## Exp B: Few-Shot Labeled Target Photos at k_ref = 4 (mean ROC-AUC over 8 categories x 5 seeds)\n",
            _df_md(piv_b[cols_b].round(4)),
        ]
    )
    (OUT_DIR / "summary.md").write_text(summary + "\n")
    print("\n" + summary, flush=True)


if __name__ == "__main__":
    main()
