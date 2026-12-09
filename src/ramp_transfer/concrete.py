"""UCI concrete compressive strength (id 165), split into binder families as 'products'."""

from pathlib import Path

import numpy as np
import pandas as pd

PATH = Path(__file__).resolve().parents[2] / "data" / "raw" / "concrete" / "Concrete_Data.xls"
FEATURES = ["cement", "slag", "fly_ash", "water", "superplast", "coarse", "fine", "age"]
FAMILIES = ["cement_only", "slag", "fly_ash", "slag_fly_ash"]


RECIPE = [f for f in FEATURES if f != "age"]


def load_concrete(path: Path = PATH, dedupe: bool = True) -> pd.DataFrame:
    df = pd.read_excel(path)
    df.columns = [*FEATURES, "y"]
    if dedupe:  # 25 exact duplicate rows in the raw data
        df = df.drop_duplicates().reset_index(drop=True)
    df["mix_id"] = df.groupby(RECIPE).ngroup()
    has_slag, has_ash = df["slag"] > 0, df["fly_ash"] > 0
    fam = pd.Series("cement_only", index=df.index)
    fam[has_slag & ~has_ash] = "slag"
    fam[~has_slag & has_ash] = "fly_ash"
    fam[has_slag & has_ash] = "slag_fly_ash"
    df["family"] = fam
    df["process"] = df["family"].map({f: i for i, f in enumerate(FAMILIES)})
    return df


def split_family(df: pd.DataFrame, target_family: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    src = df[df["family"] != target_family].reset_index(drop=True)
    tgt = df[df["family"] == target_family].reset_index(drop=True)
    return src, tgt


def grouped_test_idx(target: pd.DataFrame, frac: float, seed: int) -> np.ndarray:
    """Test rows = all ages of a random share of the mixtures, so no test mixture is ever trained on."""
    mixes = target["mix_id"].unique()
    rng = np.random.default_rng(seed)
    test_mixes = rng.choice(mixes, size=max(1, round(frac * len(mixes))), replace=False)
    return np.flatnonzero(target["mix_id"].isin(test_mixes).to_numpy())
