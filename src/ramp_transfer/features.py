"""Domain/physics feature engineering for SteelBench and Pharma (pre-release features only)."""

from __future__ import annotations

import numpy as np
import pandas as pd

STEEL_PHYSICS = ["C_eq", "Cr_eq", "Ni_eq", "alloy_total", "temper_ratio", "thermal_delta"]
PHARMA_PHYSICS = [
    "comp_force_cv",
    "pre_to_main_force",
    "force_per_fill",
    "ejection_ratio",
    "moisture_total",
    "strength_per_size",
]


def _col(df: pd.DataFrame, name: str) -> np.ndarray:
    return pd.to_numeric(df[name], errors="coerce").to_numpy(float)


def add_steel_physics(df: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    # Standard metallurgy equivalents (IIW C_eq, Schaeffler Cr_eq/Ni_eq; cf. Enayet et al. 2026)
    out = df.copy()
    c = np.nan_to_num(_col(out, "C"), nan=0.0)
    mn = np.nan_to_num(_col(out, "Mn"), nan=0.0)
    cr = np.nan_to_num(_col(out, "Cr"), nan=0.0)
    mo = np.nan_to_num(_col(out, "Mo"), nan=0.0)
    ni = np.nan_to_num(_col(out, "Ni"), nan=0.0)
    si = np.nan_to_num(_col(out, "Si"), nan=0.0)
    v = np.nan_to_num(_col(out, "V"), nan=0.0)
    cu = np.nan_to_num(_col(out, "Cu"), nan=0.0)
    al = np.nan_to_num(_col(out, "Al"), nan=0.0)
    t_aus = _col(out, "austenitize_T")
    t_tmp = _col(out, "temper_T")

    out["C_eq"] = c + mn / 6.0 + (cr + mo + v) / 5.0 + (ni + cu) / 15.0
    out["Cr_eq"] = cr + mo + 1.5 * si
    out["Ni_eq"] = ni + 30.0 * c + 0.5 * mn
    out["alloy_total"] = c + mn + cr + mo + ni + si + v + cu + al
    out["temper_ratio"] = np.where(np.abs(t_aus) > 1e-6, t_tmp / t_aus, np.nan)
    out["thermal_delta"] = t_aus - t_tmp
    return out, list(STEEL_PHYSICS)


def add_pharma_physics(df: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    # Tableting process ratios & total moisture from pre-release measurements only
    out = df.copy()
    f_main = _col(out, "main_CompForce mean")
    f_sd = _col(out, "main_CompForce_sd")
    f_pre = _col(out, "pre_CompForce_mean")
    fill = _col(out, "tbl_fill_mean")
    ejec = _col(out, "ejection_mean")
    strength = _col(out, "strength_mg")
    size = _col(out, "size")

    out["comp_force_cv"] = np.where(np.abs(f_main) > 1e-6, f_sd / f_main, np.nan)
    out["pre_to_main_force"] = np.where(np.abs(f_main) > 1e-6, f_pre / f_main, np.nan)
    out["force_per_fill"] = np.where(np.abs(fill) > 1e-6, f_main / fill, np.nan)
    out["ejection_ratio"] = np.where(np.abs(f_main) > 1e-6, ejec / f_main, np.nan)
    out["moisture_total"] = (
        np.nan_to_num(_col(out, "api_water"), nan=0.0)
        + np.nan_to_num(_col(out, "lactose_water"), nan=0.0)
        + np.nan_to_num(_col(out, "smcc_water"), nan=0.0)
        + np.nan_to_num(_col(out, "starch_water"), nan=0.0)
    )
    out["strength_per_size"] = np.where(np.abs(size) > 1e-6, strength / size, np.nan)
    return out, list(PHARMA_PHYSICS)


def release_decision_metrics(
    y_true: np.ndarray,
    lo: np.ndarray,
    spec_min: float,
) -> dict[str, float]:
    """Evaluate Go/No-Go batch release rule: release iff lower prediction bound >= spec_min."""
    finite = np.isfinite(lo)
    if not np.any(finite):
        return {
            "release_rate": float("nan"),
            "false_release_rate": float("nan"),
            "oos_caught_rate": float("nan"),
        }
    y_f = y_true[finite]
    released = lo[finite] >= spec_min
    oos = y_f < spec_min
    n_rel = int(np.sum(released))
    n_oos = int(np.sum(oos))
    return {
        "release_rate": float(np.mean(released)),
        "false_release_rate": float(np.mean(oos[released])) if n_rel > 0 else 0.0,
        "oos_caught_rate": float(np.mean(~released[oos])) if n_oos > 0 else float("nan"),
    }
