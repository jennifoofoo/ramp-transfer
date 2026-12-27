"""SteelBench v1.0 (Zenodo 18530558, CC BY 4.0): 17 steel families as products."""

from pathlib import Path

import numpy as np
import pandas as pd

PATH = Path(__file__).resolve().parents[2] / "data" / "raw" / "steelbench" / "steelbench_core_open.csv"
FEATURES = ["C", "Mn", "Cr", "Mo", "Ni", "Si", "V", "Cu", "Al", "austenitize_T", "temper_T"]
META_COLS = ["source", "quench_medium", "data_tier"]
MIN_TARGET_ROWS = 30
MIN_SOURCE_ROWS = 10


def load_steelbench(path: Path | None = None, target_col: str = "tensile_strength") -> pd.DataFrame:
    df = pd.read_csv(PATH if path is None else path)
    df = df[df[target_col].notna()].drop_duplicates([*FEATURES, target_col]).reset_index(drop=True)
    df["y"] = df[target_col].astype(float)
    df["family"] = df["steel_family"].astype(str)
    fams = sorted(df["family"].unique())
    df["process"] = df["family"].map({f: i for i, f in enumerate(fams)})
    return df


def target_families(df: pd.DataFrame, min_rows: int = MIN_TARGET_ROWS) -> list[str]:
    counts = df["family"].value_counts()
    return sorted(counts[counts >= min_rows].index.tolist())


def split_family(
    df: pd.DataFrame, target_family: str, min_source_rows: int = MIN_SOURCE_ROWS
) -> tuple[pd.DataFrame, pd.DataFrame]:
    tgt = df[df["family"] == target_family].reset_index(drop=True)
    src = df[df["family"] != target_family]
    keep = src["family"].value_counts()
    src = src[src["family"].isin(keep[keep >= min_source_rows].index)].reset_index(drop=True)
    return src, tgt


def grouped_test_idx(target: pd.DataFrame, frac: float = 0.3, seed: int = 0) -> np.ndarray:
    """Hold out 30 % of grades when >= 10 grades exist, else 30 % of heats."""
    rng = np.random.default_rng(seed)
    grades = target["grade_id"].unique()
    if len(grades) >= 10:
        test_g = rng.choice(grades, size=max(1, round(frac * len(grades))), replace=False)
        return np.flatnonzero(target["grade_id"].isin(test_g).to_numpy())
    n_te = max(1, round(frac * len(target)))
    return np.sort(rng.choice(len(target), size=n_te, replace=False))
