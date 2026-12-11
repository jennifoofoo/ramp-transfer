"""sp2020 device repair log (Stierle & Matzner 2020, https://zenodo.org/records/3928487) as a cold-start task."""

from pathlib import Path

import numpy as np
import pandas as pd

PATH = Path(__file__).resolve().parents[2] / "data" / "raw" / "sp2020" / "sp2020.csv"
DATA_START = pd.Timestamp("2018-01-01")  # 3 stray cases from 2013 are dropped
DATA_END = pd.Timestamp("2019-06-28")
TEST_START = pd.Timestamp("2018-07-01")  # 6 months burn-in so the context is not just the first weeks
HORIZON_DAYS = 60  # ~97 % of cases finish within 60 days of DeviceReceived
# Only these activities may be read before the decision point; the rest carry date-only stamps or the outcome.
PREFIX_ACTIVITIES = ["Creation", "Letter", "NoteHotline", "StatusRequest"]
MAIN_SPS = ["E", "G", "H", "I", "J", "K", "L"]  # A-D have one case each -> "other"
SP_COLS = [f"sp_{s}" for s in [*MAIN_SPS, "other"]]
BASE_FEATURES = [
    "days_created_to_received",
    "n_hotline_pre",
    "n_letter_pre",
    "n_status_pre",
    "recv_hour",
    "recv_dow",
    "create_hour",
    "create_dow",
    "open_sp",
    "open_all",
]
CLS_TARGETS = ["y_sla_miss", "y_needs_part", "y_status_after", "y_cost_estimate", "y_nff_proxy"]
REG_TARGET = "y_cycle_days"


def load_events(path: Path | None = None) -> pd.DataFrame:
    df = pd.read_csv(path or PATH, sep=";")
    df.columns = df.columns.str.strip()
    df["TIMESTAMP"] = pd.to_datetime(df["TIMESTAMP"].str[:19])
    df = df[~df["ACTIVITY"].str.startswith("Freeticket")]
    return df.sort_values(["CASE_ID", "TIMESTAMP"], kind="stable").reset_index(drop=True)


def _open_counts(t0: np.ndarray, start: np.ndarray, end: np.ndarray) -> np.ndarray:
    s, e = np.sort(start), np.sort(end)
    # cases started at or before t0 and not yet finished, minus the case itself
    return np.clip(np.searchsorted(s, t0, side="right") - np.searchsorted(e, t0, side="right") - 1, 0, None)


def build_cases(events: pd.DataFrame) -> pd.DataFrame:
    """One row per case: features known at DeviceReceived (t0) plus outcome columns."""
    ev = events
    first = ev.groupby("CASE_ID").agg(
        device=("DEVICETYPE", "first"),
        sp_raw=("SERVICEPOINT", "first"),
        in_time=("REPAIR_IN_TIME_5D", "first"),
        start=("TIMESTAMP", "min"),
        end=("TIMESTAMP", "max"),
    )
    t = ev.pivot_table(index="CASE_ID", columns="ACTIVITY", values="TIMESTAMP", aggfunc="min")
    c = first.join(t[["Creation", "DeviceReceived", "Completed"]])
    c = c[c["DeviceReceived"].notna() & (c["start"] >= DATA_START)].copy()
    c["t0"] = c["DeviceReceived"]
    c["created"] = c["Creation"].fillna(c["start"])
    c["done"] = c["Completed"].fillna(c["end"])

    ev = ev[ev["CASE_ID"].isin(c.index)]
    t0 = ev["CASE_ID"].map(c["t0"])
    pre = ev[(ev["TIMESTAMP"] <= t0) & ev["ACTIVITY"].isin(PREFIX_ACTIVITIES)]
    post = ev[ev["TIMESTAMP"] > t0]
    cnt = pre.groupby(["CASE_ID", "ACTIVITY"]).size().unstack(fill_value=0)
    acts = ev.groupby("CASE_ID")["ACTIVITY"].agg(set)

    c["days_created_to_received"] = (c["t0"] - c["created"]).dt.total_seconds().clip(lower=0) / 86400
    for col, act in [("n_hotline_pre", "NoteHotline"), ("n_letter_pre", "Letter"), ("n_status_pre", "StatusRequest")]:
        c[col] = cnt[act].reindex(c.index).fillna(0) if act in cnt else 0.0
    c["recv_hour"], c["recv_dow"] = c["t0"].dt.hour, c["t0"].dt.day_of_week
    c["create_hour"], c["create_dow"] = c["created"].dt.hour, c["created"].dt.day_of_week
    c["sp"] = c["sp_raw"].where(c["sp_raw"].isin(MAIN_SPS), "other")
    for s in [*MAIN_SPS, "other"]:
        c[f"sp_{s}"] = (c["sp"] == s).astype(float)
    t0v, sv, dv = c["t0"].to_numpy(), c["created"].to_numpy(), c["done"].to_numpy()
    c["open_all"] = _open_counts(t0v, sv, dv)
    c["open_sp"] = 0
    for _, idx in c.groupby("sp").groups.items():
        g = c.loc[idx]
        c.loc[idx, "open_sp"] = _open_counts(g["t0"].to_numpy(), g["created"].to_numpy(), g["done"].to_numpy())

    c["y_sla_miss"] = 1 - c["in_time"]
    c["y_needs_part"] = acts.apply(lambda a: "StockEntry" in a).reindex(c.index).astype(int)
    c["y_cost_estimate"] = acts.apply(lambda a: "Transmission" in a).reindex(c.index).astype(int)
    c["y_nff_proxy"] = ((c["y_needs_part"] == 0) & (c["y_cost_estimate"] == 0)).astype(int)
    status_after = post[post["ACTIVITY"] == "StatusRequest"].groupby("CASE_ID").size()
    c["y_status_after"] = (status_after.reindex(c.index).fillna(0) > 0).astype(int)
    c["y_cycle_days"] = (c["done"] - c["t0"]).dt.total_seconds().clip(lower=0) / 86400
    c["family"] = c["device"].str[:2]
    return c.sort_values("t0", kind="stable")


def load_cases(path: Path | None = None) -> pd.DataFrame:
    return build_cases(load_events(path))


def eligible_devices(cases: pd.DataFrame, min_cases: int) -> list[str]:
    vc = cases["device"].value_counts()
    return vc[vc >= min_cases].index.tolist()


def late_launches(cases: pd.DataFrame, after: str = "2018-03-01", min_cases: int = 80) -> list[str]:
    """Device types whose first case is after `after`: real launches inside the log."""
    first = cases.groupby("device")["t0"].min()
    vc = cases["device"].value_counts()
    return [d for d in first[first > pd.Timestamp(after)].index if vc[d] >= min_cases]


def cold_start_split(
    cases: pd.DataFrame,
    device: str,
    n: int,
    n_max: int,
    max_ctx: int,
    max_test: int,
    seed: int = 0,
    test_start: pd.Timestamp = TEST_START,
    horizon_days: int = HORIZON_DAYS,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """(source context, first n target claims, test) for one held-out device type.

    Test cases start after the first `n_max` target claims are finished, so the test set is the same for
    every n. Context only holds cases finished before the first test case was received. Source cases received
    in the last `horizon_days` before that are dropped too: only their short repairs would be visible
    (right-censoring). Test cases from the last `horizon_days` of the log are dropped for the same reason.
    """
    tgt = cases[cases["device"] == device].sort_values("t0", kind="stable")
    head = tgt.iloc[:n_max]
    cutoff = head["done"].max() if n_max > 0 else tgt["t0"].min()
    horizon = pd.Timedelta(days=horizon_days)
    test = tgt[(tgt["t0"] > max(cutoff, test_start)) & (tgt["t0"] <= DATA_END - horizon)]
    if len(test) > max_test:
        test = test.sample(max_test, random_state=seed).sort_values("t0", kind="stable")
    t_pred = test["t0"].min()
    train_tgt = head.iloc[:n]
    src = cases[(cases["device"] != device) & (cases["done"] < t_pred) & (cases["t0"] < t_pred - horizon)]
    src = src.iloc[-max_ctx:]  # most recent finished cases
    assert (train_tgt["done"] < t_pred).all() and (src["done"] < t_pred).all() and len(test)
    return src, train_tgt, test
