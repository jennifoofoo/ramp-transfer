"""SF 311 street and sidewalk cleaning requests with a reporter photo (DataSF vw6y-z8j6, public domain).

Decision: is a crew trip needed? y_no_work = 1 if the crew closed it as "No Work Needed" / "Unable to Locate",
0 if "Resolved". Features are known when the request comes in: category, location, time and the number of
earlier requests on the same street (intake-time volume). Closure time and crew notes are never used.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from ramp_transfer.stats import backoff_rate

DIR = Path(__file__).resolve().parents[2] / "data" / "raw" / "sf311"
CAT = ["service_subtype", "service_details", "analysis_neighborhood", "supervisor_district", "police_district",
       "source"]
NUM = ["lat", "long", "hour", "weekday", "month", "street_prev_1d", "street_prev_7d"]
LEVELS = [["service_details"], ["service_details", "analysis_neighborhood"]]


def label(notes: pd.Series) -> pd.Series:
    n = notes.fillna("").str.lower().str.replace("_", " ")
    y = pd.Series(np.nan, index=notes.index)
    y[n.str.contains(r"resolved\s*-\s*resolved|removed - case resolved", regex=True)] = 0
    y[n.str.contains("no work needed|unable to locate", regex=True)] = 1
    return y


def _prev_counts(t: pd.Series, key: pd.Series, days: int) -> np.ndarray:
    """Requests with the same key strictly before t and within the last `days` days."""
    out = np.zeros(len(t))
    tv = t.to_numpy().astype("datetime64[s]").astype(np.int64)
    for _, idx in pd.Series(np.arange(len(t))).groupby(key.to_numpy()).groups.items():
        idx = np.asarray(idx)
        s = tv[idx]
        o = np.argsort(s, kind="stable")
        ss = s[o]
        lo = np.searchsorted(ss, ss - days * 86400, side="left")
        hi = np.searchsorted(ss, ss, side="left")
        out[idx[o]] = hi - lo
    return out


def load_cases(path: Path | None = None, with_images: bool = True) -> pd.DataFrame:
    d = pd.read_pickle(path or DIR / "meta.pkl")
    d["t"] = pd.to_datetime(d["requested_datetime"])
    d = d.sort_values("t", kind="stable").reset_index(drop=True)
    street = d["street"].fillna("NA")
    d["street_prev_1d"] = _prev_counts(d["t"], street, 1)
    d["street_prev_7d"] = _prev_counts(d["t"], street, 7)
    d["y_no_work"] = label(d["status_notes"])
    d = d[d["y_no_work"].notna()].copy()
    d["y_no_work"] = d["y_no_work"].astype(int)
    d[CAT] = d[CAT].fillna("NA").astype(str)
    d["lat"], d["long"] = pd.to_numeric(d["lat"], errors="coerce"), pd.to_numeric(d["long"], errors="coerce")
    d["hour"], d["weekday"], d["month"] = d["t"].dt.hour, d["t"].dt.day_of_week, d["t"].dt.month
    d[["hour", "weekday", "month"]] = d[["hour", "weekday", "month"]].astype(float)
    if with_images:
        img = DIR / "img"
        have = {p.stem for p in img.glob("*.jpg")} if img.exists() else set()
        d["has_img"] = d["service_request_id"].isin(have)
    return d.reset_index(drop=True)


def rule_rate(pool: pd.DataFrame, test: pd.DataFrame, k: float = 5.0) -> np.ndarray:
    """No-work rate per request detail, refined by neighbourhood."""
    return backoff_rate(pool, test, "y_no_work", LEVELS, k)
