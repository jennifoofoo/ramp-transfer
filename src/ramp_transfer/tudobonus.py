"""TudoBonus (HF TudoBonus/tudobonus, CC BY 4.0): refurbished household appliances, photos + catalogue metadata
+ remanufacturing grade. One row per interaction (= returned unit). Post-inspection fields (bounding_box, view,
description_en = AI caption of the photo) are dropped so the tabular side only sees intake metadata."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

DIR = Path(__file__).resolve().parents[2] / "data" / "raw" / "tudobonus"
GRADES = ["Excellent", "Very Good", "Good"]
CAT = ["sku", "department", "product_type", "brand", "color", "voltage"]
NUM = ["height", "width", "depth", "weight", "original_value"]


def _num(s: pd.Series) -> pd.Series:
    return pd.to_numeric(s.astype(str).str.replace(",", ".").str.extract(r"([\d.]+)")[0], errors="coerce")


def load_cases(path: Path | None = None) -> pd.DataFrame:
    m = pd.read_csv(path or DIR / "metadata.csv")
    c = m.groupby("interaction_id", sort=False).first().reset_index()
    c = c[c["quality_label"].isin(GRADES)].copy()
    for col in NUM:
        c[col] = _num(c[col])
    c[CAT] = c[CAT].fillna("NA").astype(str)
    c["created_at"] = pd.to_datetime(c["created_at"])
    c["month"] = c["created_at"].dt.month.astype(float)
    c["y_excellent"] = (c["quality_label"] == "Excellent").astype(int)
    c["y_good"] = (c["quality_label"] == "Good").astype(int)
    img = DIR / "img"
    have = {int(p.name) for p in img.iterdir()} if img.exists() else set()
    c["has_img"] = c["interaction_id"].isin(have)
    keep = ["interaction_id", *CAT, *NUM, "month", "created_at", "quality_label", "y_excellent", "y_good", "has_img"]
    return c[keep].sort_values("created_at", kind="stable").reset_index(drop=True)


def images(interaction_id: int) -> list[Path]:
    return sorted((DIR / "img" / str(interaction_id)).glob("*.jpg"))


def rule_rate(pool: pd.DataFrame, test: pd.DataFrame, y: str, k: float = 5.0) -> np.ndarray:
    """Smoothed grade rate per SKU, backed off to product_type+brand, then product_type, then global."""
    prior = np.full(len(test), pool[y].mean())
    for keys in [["product_type"], ["product_type", "brand"], ["sku"]]:
        g = pool.groupby(keys)[y].agg(["sum", "count"])
        j = test[keys].merge(g, left_on=keys, right_index=True, how="left")
        s, n = j["sum"].fillna(0).to_numpy(), j["count"].fillna(0).to_numpy()
        prior = (s + k * prior) / (n + k)
    return prior
