"""Pharma tablet manufacturing dataset (Žagar & Mihelič, Sci Data 2022) for ramp-up transfer."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

DIR = Path(__file__).resolve().parents[2] / "data" / "raw" / "pharma"
# Pre-release features only (raw-material QC, press telemetry, in-process tablet checks); no release tests.
FEATURES = [
    "strength_mg",
    "size",
    "api_water",
    "api_total_impurities",
    "api_content",
    "api_ps05",
    "lactose_water",
    "smcc_water",
    "smcc_bd",
    "starch_water",
    "tbl_speed_mean",
    "main_CompForce mean",
    "main_CompForce_sd",
    "pre_CompForce_mean",
    "tbl_fill_mean",
    "stiffness_mean",
    "ejection_mean",
    "tbl_av_hardness",
    "tbl_rsd_weight",
    "tbl_tensile",
    "tbl_yield",
]
META_COLS = ["strength", "size"]
MIN_TARGET_ROWS = 30
MIN_SOURCE_ROWS = 10


def _parse_strength(s: pd.Series) -> pd.Series:
    return pd.to_numeric(s.astype(str).str.extract(r"(\d+)")[0], errors="coerce")


def load_pharma(data_dir: Path | None = None, target_col: str = "dissolution_av") -> pd.DataFrame:
    d = data_dir or DIR
    lab = pd.read_csv(d / "Laboratory.csv", sep=";", decimal=",")
    proc = pd.read_csv(d / "Process.csv", sep=";", decimal=",")
    df = lab.merge(proc, on=["batch", "code"], how="inner")
    df["strength_mg"] = _parse_strength(df["strength"])
    df["y"] = pd.to_numeric(df[target_col], errors="coerce")
    df = df.dropna(subset=["y", "code"]).copy()
    for col in FEATURES:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df["family"] = df["code"].astype(int).map(lambda c: f"code_{c}")
    df["api_lot"] = df["api_batch"].fillna("unk").astype(str)
    fams = sorted(df["family"].unique())
    fam_map = {f: i for i, f in enumerate(fams)}
    df["process"] = df["family"].map(fam_map).astype(int)
    keep = list(dict.fromkeys(FEATURES + META_COLS + ["y", "family", "process", "api_lot", "batch"]))
    return df[keep].reset_index(drop=True)


def target_families(df: pd.DataFrame, min_rows: int = MIN_TARGET_ROWS) -> list[str]:
    counts = df["family"].value_counts()
    return sorted(counts[counts >= min_rows].index.tolist())


def split_family(
    df: pd.DataFrame,
    target_family: str,
    min_source_rows: int = MIN_SOURCE_ROWS,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    counts = df["family"].value_counts()
    valid_src = counts[(counts >= min_source_rows) & (counts.index != target_family)].index
    src = df[df["family"].isin(valid_src)].reset_index(drop=True)
    tgt = df[df["family"] == target_family].reset_index(drop=True)
    return src, tgt


def grouped_test_idx(target: pd.DataFrame, frac: float = 0.3, seed: int = 0) -> np.ndarray:
    """Hold out whole API-lot groups so batches from one lot stay together (row split if a product has < 4 lots)."""
    rng = np.random.default_rng(seed)
    lots = target["api_lot"].unique()
    if len(lots) < 4:
        n_te = max(5, int(round(len(target) * frac)))
        return np.sort(rng.choice(len(target), n_te, replace=False))
    order = rng.permutation(lots)
    n_goal = max(5, int(round(len(target) * frac)))
    picked: list[int] = []
    lot_arr = target["api_lot"].to_numpy()
    for lot in order:
        picked.extend(np.where(lot_arr == lot)[0].tolist())
        if len(picked) >= n_goal:
            break
    if len(target) - len(picked) < 10:
        n_te = max(5, min(len(target) - 10, n_goal))
        return np.sort(rng.choice(len(target), n_te, replace=False))
    return np.sort(np.array(picked, dtype=int))
