"""Sentence embeddings of the NHTSA complaint texts used by the v9 splits (row index into cases.pkl)."""

import re

import numpy as np
import pandas as pd
from run_v9_nhtsa import CFG
from sentence_transformers import SentenceTransformer

from ramp_transfer import nhtsa as nh

MODEL = "BAAI/bge-small-en-v1.5"
OUT = nh.DIR / "emb_bge_small.npz"


def used_rows(cases: pd.DataFrame) -> np.ndarray:
    cfg = CFG[False]
    used: set[int] = set()
    for t in nh.targets(cases, cfg["n_targets"]):
        for mode in ["family", "no_family"]:
            ctx, te = nh.cold_start_split(cases, t, mode, cfg["max_ctx"], cfg["max_pred"], cfg["max_test"])
            used |= set(ctx.index) | set(te.index)
    return np.array(sorted(used))


def main() -> None:
    cases = pd.read_pickle(nh.DIR / "cases.pkl")
    idx = used_rows(cases)
    print(len(idx), "rows used by v9 splits", flush=True)
    text = nh.load_complaints()[["odino", "cgroup", "text"]]
    sub = cases.loc[idx, ["odino", "cgroup"]]
    text = sub.merge(text, on=["odino", "cgroup"], how="left", validate="one_to_one")["text"].fillna("")
    text = [re.sub(r"recall\w*", " ", t, flags=re.IGNORECASE) for t in text]
    model = SentenceTransformer(MODEL, device="cpu")
    model.max_seq_length = 128
    emb = model.encode(text, batch_size=128, show_progress_bar=True, normalize_embeddings=True)
    np.savez(OUT, idx=idx, emb=emb.astype(np.float16))
    print(OUT, emb.shape)


if __name__ == "__main__":
    main()
