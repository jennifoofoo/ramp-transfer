"""MVTec AD loader and DINOv2 patch-level anomaly signature extraction (v15)."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

MVTEC_REPO = "foersben/mvtec-ad"
DEFAULT_CATS = ["bottle", "cable", "hazelnut", "metal_nut", "pill", "transistor", "wood", "zipper"]
SIGNATURE_COLS = [
    "max_d",
    "top3_mean",
    "top5_mean",
    "top10_mean",
    "top20_mean",
    "q50",
    "q75",
    "q90",
    "q95",
    "q99",
    "mean_d",
    "std_d",
    "peak_to_median",
    "top5_to_q75",
    "spatial_std_x",
    "spatial_std_y",
    "spatial_spread",
    "cls_min_dist",
    "cls_mean_dist",
]


def download_mvtec_subset(
    out_dir: Path,
    categories: list[str] = DEFAULT_CATS,
    n_train_good: int = 16,
    max_workers: int = 8,
) -> pd.DataFrame:
    """Download n_train_good normal photos + all test photos per category from HF into out_dir."""
    from huggingface_hub import HfApi, hf_hub_download

    api = HfApi()
    all_files = api.list_repo_files(MVTEC_REPO, repo_type="dataset")
    to_fetch: list[tuple[str, str, str, int, str]] = []  # (rel_path, cat, split, label, defect)

    for cat in categories:
        tr = sorted(f for f in all_files if f.startswith(f"{cat}/train/good/") and f.endswith(".png"))[:n_train_good]
        te = sorted(f for f in all_files if f.startswith(f"{cat}/test/") and f.endswith(".png"))
        for f in tr:
            to_fetch.append((f, cat, "train", 0, "good"))
        for f in te:
            defect = Path(f).parent.name
            to_fetch.append((f, cat, "test", 0 if defect == "good" else 1, defect))

    out_dir.mkdir(parents=True, exist_ok=True)

    def _get(rel: str) -> str:
        return hf_hub_download(MVTEC_REPO, filename=rel, repo_type="dataset", local_dir=str(out_dir))

    missing = [t[0] for t in to_fetch if not (out_dir / t[0]).exists()]
    if missing:
        print(f"Downloading {len(missing)} MVTec AD images across {len(categories)} categories...", flush=True)
        with ThreadPoolExecutor(max_workers=max_workers) as ex:
            list(ex.map(_get, missing))

    rows = [
        {"category": cat, "split": split, "label": label, "defect": defect, "path": str(out_dir / rel)}
        for rel, cat, split, label, defect in to_fetch
    ]
    return pd.DataFrame(rows)


def embed_mvtec_dinov2(
    paths: list[str],
    model_name: str = "facebook/dinov2-small",
    batch_size: int = 32,
) -> tuple[np.ndarray, np.ndarray]:
    """Return L2-normalized (cls_tokens [N, D], patch_tokens [N, P, D]) from frozen DINOv2."""
    import torch
    from transformers import AutoImageProcessor, AutoModel

    proc = AutoImageProcessor.from_pretrained(model_name)
    model = AutoModel.from_pretrained(model_name).eval()
    torch.set_num_threads(8)

    cls_list, patch_list = [], []
    with torch.no_grad():
        for s in range(0, len(paths), batch_size):
            ims = [Image.open(p).convert("RGB") for p in paths[s : s + batch_size]]
            h = model(**proc(images=ims, return_tensors="pt")).last_hidden_state
            cls = torch.nn.functional.normalize(h[:, 0], dim=-1).numpy().astype(np.float32)
            patches = torch.nn.functional.normalize(h[:, 1:], dim=-1).numpy().astype(np.float32)
            cls_list.append(cls)
            patch_list.append(patches)
            if s % (batch_size * 8) == 0:
                print(f"  DINOv2 {s}/{len(paths)}", flush=True)

    return np.concatenate(cls_list, axis=0), np.concatenate(patch_list, axis=0)


def patch_distance_maps(
    test_patches: np.ndarray,
    ref_patches: np.ndarray,
) -> np.ndarray:
    """Compute min cosine distance from each test patch to the normal reference patch bank.

    Args:
        test_patches: (N, P, D) L2-normalized patch embeddings
        ref_patches: (K, P, D) L2-normalized normal reference patch embeddings

    Returns:
        dists: (N, P) min cosine distance in [0, 2] per patch.
    """
    n, p, d = test_patches.shape
    bank = ref_patches.reshape(-1, d)  # (K*P, D)
    # Chunk over images to keep peak RAM small
    out = np.empty((n, p), dtype=np.float32)
    for i in range(n):
        sim = test_patches[i] @ bank.T  # (P, K*P)
        out[i] = 1.0 - sim.max(axis=1)
    return out


def extract_anomaly_signatures(
    patch_dists: np.ndarray,
    test_cls: np.ndarray,
    ref_cls: np.ndarray,
) -> pd.DataFrame:
    """Turn per-image (P,) patch distance maps + CLS embeddings into 19 category-agnostic features."""
    n, p = patch_dists.shape
    g = int(round(p**0.5))
    ys, xs = np.divmod(np.arange(p), g)
    xs = xs.astype(np.float32) / max(g - 1, 1)
    ys = ys.astype(np.float32) / max(g - 1, 1)

    cls_sim = test_cls @ ref_cls.T  # (N, K)
    cls_dist = 1.0 - cls_sim

    rows = []
    for i in range(n):
        d = patch_dists[i]
        order = np.argsort(d)[::-1]
        ds = d[order]
        top10_idx = order[:10]
        sx = float(np.std(xs[top10_idx]))
        sy = float(np.std(ys[top10_idx]))
        q50 = float(np.quantile(d, 0.50))
        q75 = float(np.quantile(d, 0.75))
        top5 = float(ds[:5].mean())
        rows.append(
            {
                "max_d": float(ds[0]),
                "top3_mean": float(ds[:3].mean()),
                "top5_mean": top5,
                "top10_mean": float(ds[:10].mean()),
                "top20_mean": float(ds[:20].mean()),
                "q50": q50,
                "q75": q75,
                "q90": float(np.quantile(d, 0.90)),
                "q95": float(np.quantile(d, 0.95)),
                "q99": float(np.quantile(d, 0.99)),
                "mean_d": float(d.mean()),
                "std_d": float(d.std()),
                "peak_to_median": float(ds[0] / (q50 + 1e-6)),
                "top5_to_q75": float(top5 / (q75 + 1e-6)),
                "spatial_std_x": sx,
                "spatial_std_y": sy,
                "spatial_spread": float(np.hypot(sx, sy)),
                "cls_min_dist": float(cls_dist[i].min()),
                "cls_mean_dist": float(cls_dist[i].mean()),
            }
        )
    return pd.DataFrame(rows, columns=SIGNATURE_COLS)
