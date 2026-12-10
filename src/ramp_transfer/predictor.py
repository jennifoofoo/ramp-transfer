"""Ramp-up predictor: the v6 stack (adaptive MMD context + abstention + CV+ + Go/No-Go) as one call."""

from __future__ import annotations

import time

import numpy as np
import pandas as pd

from ramp_transfer import pharma, steelbench
from ramp_transfer.conformal import cv_plus
from ramp_transfer.distill import distill
from ramp_transfer.models import ALPHA, fit_predict
from ramp_transfer.neighbors import adaptive_context, rank_neighbors, source_distance_quantile

NEW_PROCESS = 10_000  # process id of the customer's new product


def library(dataset: str) -> tuple[pd.DataFrame, list[str]]:
    if dataset == "pharma":
        return pharma.load_pharma(), list(pharma.FEATURES)
    return steelbench.load_steelbench(), list(steelbench.FEATURES)


def predict(
    dataset: str,
    batches: pd.DataFrame,
    query: pd.DataFrame,
    spec_min: float | None = None,
    fast: bool = False,
    exclude_family: str | None = None,
) -> dict:
    """batches: observed trial batches of the new product (features + y); query: candidate settings (features)."""
    t0 = time.perf_counter()
    source, feats = library(dataset)
    if exclude_family is not None:  # demo on a historical product as if it were new
        source = source[source["family"] != exclude_family].reset_index(drop=True)
    batches = batches.assign(process=NEW_PROCESS).reset_index(drop=True)
    if "y" not in batches:
        batches["y"] = pd.Series(dtype=float)
    query = query.assign(process=NEW_PROCESS, y=np.nan).reset_index(drop=True)
    for c in feats:
        for df in (batches, query):
            if c not in df:
                df[c] = np.nan
    ref = batches if len(batches) else query
    ranking = rank_neighbors(source, ref[feats + ["process"]], feats, metric="mmd")
    thr = source_distance_quantile(source, feats, metric="mmd", q=0.75)
    ctx = adaptive_context(source, ranking, n_target=len(batches), max_dist=thr)
    neighbors = [
        {"process": int(g), "family": str(source.loc[source["process"] == g, "family"].iloc[0]), "mmd": float(d)}
        for g, d in ranking[:5]
    ]
    if len(ctx) == 0 and len(batches) == 0:
        return {
            "abstain": True,
            "reason": "no trustworthy historical product and no trial batch",
            "neighbors": neighbors,
        }
    if fast:
        res = distill(ctx, batches, query[feats + ["process"]], query, feats, n_aug=500)
        mu, lo, hi, interval = res["mu_student"], None, None, "none (fast student)"
    else:
        mu, lo, hi = fit_predict("tabicl_transfer", ctx, batches, query, feats)
        interval = "native TabICL quantiles (uncalibrated, n<4)"
        if len(batches) >= 4:
            lo, hi = cv_plus(
                lambda f, p: fit_predict("tabicl_transfer", ctx, f, p, feats)[0], batches, query, alpha=ALPHA
            )
            interval = "CV+ 80 %"
    out = {
        "abstain": False,
        "n_batches": len(batches),
        "context_products": int(ctx["process"].nunique()) if len(ctx) else 0,
        "neighbors": neighbors,
        "interval": interval,
        "pred": np.round(mu, 4).tolist(),
        "seconds": round(time.perf_counter() - t0, 2),
    }
    if lo is not None:
        out |= {"lo": np.round(lo, 4).tolist(), "hi": np.round(hi, 4).tolist()}
        if spec_min is not None:
            out["release"] = [bool(np.isfinite(v) and v >= spec_min) for v in lo]
    return out
