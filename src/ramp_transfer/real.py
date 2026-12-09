"""Loader for the NMC622 pilot-plant calendering dataset (Mendeley, doi 10.17632/wwhm2frfmy.1)."""

from pathlib import Path

import pandas as pd

DEFAULT_DIR = Path(__file__).resolve().parents[2] / "data" / "raw" / "nmc622_pilot"
TABLE = "1- Tables/Intermediate measurements during calendering.xlsx"

# column index in the 'Cathode' sheet -> short name
COLUMNS = {
    1: "electrode_id",
    3: "roll_temp",
    4: "target_density",
    8: "pre_thickness",
    9: "pre_weight",
    10: "pre_density",
    21: "roll_gap",
    22: "passes",
    26: "cal_density",
    27: "cal_porosity",
}
FEATURES = ["roll_temp", "target_density", "pre_thickness", "pre_weight", "pre_density", "roll_gap", "passes"]


def load_calendering(data_dir: Path = DEFAULT_DIR) -> pd.DataFrame:
    """18 cathode runs (mean values). y = achieved minus target density after calendering."""
    raw = pd.read_excel(data_dir / TABLE, sheet_name="Cathode", header=None)
    df = raw.iloc[2:20, list(COLUMNS)].rename(columns=COLUMNS).reset_index(drop=True)
    num = [c for c in df.columns if c != "electrode_id"]
    df[num] = df[num].astype(float)
    df["loading"] = df["electrode_id"].str.split("_").str[3]  # L or H
    df["process"] = (df["loading"] == "H").astype(int)
    df["y"] = df["cal_density"] - df["target_density"]
    return df


def split_by_loading(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Low loading is the known product, high loading the new one."""
    return df[df["loading"] == "L"].reset_index(drop=True), df[df["loading"] == "H"].reset_index(drop=True)
