"""Frozen image embeddings (CLS + mean patch token of a DINOv2 backbone) on CPU."""

from __future__ import annotations

from pathlib import Path

import numpy as np


def embed_paths(paths: list[Path], model_name: str = "facebook/dinov2-small", batch: int = 32) -> np.ndarray:
    import torch
    from PIL import Image
    from transformers import AutoImageProcessor, AutoModel

    proc, model = AutoImageProcessor.from_pretrained(model_name), AutoModel.from_pretrained(model_name).eval()
    torch.set_num_threads(8)
    out = []
    with torch.no_grad():
        for s in range(0, len(paths), batch):
            ims = [Image.open(p).convert("RGB") for p in paths[s:s + batch]]
            h = model(**proc(images=ims, return_tensors="pt")).last_hidden_state
            out.append(torch.cat([h[:, 0], h[:, 1:].mean(1)], 1).numpy())
            if s % (batch * 20) == 0:
                print(f"{s}/{len(paths)}", flush=True)
    return np.concatenate(out)
