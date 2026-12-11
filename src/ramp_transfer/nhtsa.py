"""NHTSA ODI complaints + recalls (https://www.nhtsa.gov/nhtsa-datasets-and-apis) as a recall early-warning task.

One row per complaint and component group. Label: a recall for the same make, model, model year and component
group is filed within 365 days after the complaint. Complaints filed after such a recall already existed are
dropped, so the task is early warning, not lookup.
"""

import csv
from pathlib import Path

import numpy as np
import pandas as pd

DIR = Path(__file__).resolve().parents[2] / "data" / "raw" / "nhtsa"
HORIZON = pd.Timedelta(days=365)
CMPL_COLS = {1: "odino", 3: "make", 4: "model", 5: "year", 6: "crash", 8: "fire", 9: "injured", 10: "deaths",
             11: "comp", 16: "ldate", 17: "miles", 19: "text", 20: "ctype", 45: "prod", 47: "medical", 48: "towed"}
FLAG_COLS = ["crash", "fire", "medical", "towed"]
N_TEXT = 32
TEXT_COLS = [f"txt_{i}" for i in range(N_TEXT)]
STRUCT = ["age_days", "miles", "injured", "deaths", *FLAG_COLS, "vol_comp_90", "vol_mmy_90", "comp_share_90"]


def _group(comp: pd.Series) -> pd.Series:
    """Coarse component group: first word of the top-level component (the taxonomy changed over the years)."""
    return comp.fillna("UNKNOWN").str.split(":").str[0].str.strip().str.split(r"[ ,/]").str[0]


def load_recalls(path: Path | None = None) -> pd.DataFrame:
    r = pd.read_csv(path or DIR / "FLAT_RCL_POST_2010.txt", sep="\t", header=None, usecols=[1, 2, 3, 4, 6, 10, 15],
                    quoting=csv.QUOTE_NONE, encoding="latin-1", dtype=str, on_bad_lines="skip")
    r.columns = ["campno", "make", "model", "year", "comp", "rtype", "rcdate"]
    r = r[r["rtype"] == "V"].copy()
    r["year"] = pd.to_numeric(r["year"], errors="coerce")
    r["rcdate"] = pd.to_datetime(r["rcdate"], format="%Y%m%d", errors="coerce")
    r["cgroup"] = _group(r["comp"])
    return r.dropna(subset=["rcdate", "year"])


def load_complaints(path: Path | None = None) -> pd.DataFrame:
    c = pd.read_csv(path or DIR / "FLAT_CMPL.txt", sep="\t", header=None, usecols=list(CMPL_COLS),
                    quoting=csv.QUOTE_NONE, encoding="latin-1", dtype=str, on_bad_lines="skip")
    c = c.rename(columns=CMPL_COLS)
    c["year"] = pd.to_numeric(c["year"], errors="coerce")
    c["ldate"] = pd.to_datetime(c["ldate"], format="%Y%m%d", errors="coerce")
    keep = (c["prod"] == "V") & c["year"].between(2010, 2024) & ~c["ctype"].isin(["RC", "RP", "DP"])
    c = c[keep & c["ldate"].between("2011-01-01", "2025-11-30")].copy()
    c["cgroup"] = _group(c["comp"])
    return c.drop_duplicates(["odino", "cgroup"]).reset_index(drop=True)


def label(c: pd.DataFrame, r: pd.DataFrame) -> pd.Series:
    """1 = recall within 365 days, 0 = none, -1 = a recall for this vehicle and component group already existed."""
    key = ["make", "model", "year", "cgroup"]
    dates = r.groupby(key)["rcdate"].apply(lambda s: np.sort(s.to_numpy())).to_dict()
    out = np.zeros(len(c), dtype=int)
    for i, (k, t) in enumerate(zip(map(tuple, c[key].to_numpy()), c["ldate"].to_numpy(), strict=True)):
        d = dates.get(k)
        if d is None:
            continue
        j = np.searchsorted(d, t, side="right")
        if j > 0:
            out[i] = -1
        elif d[0] <= t + HORIZON.to_timedelta64():
            out[i] = 1
    return pd.Series(out, index=c.index)


def _past_counts(df: pd.DataFrame, key: list[str], days: int) -> np.ndarray:
    """Complaints for the same key received in the `days` before (not on) the complaint's date."""
    out = np.zeros(len(df))
    w = np.timedelta64(days, "D")
    for idx in df.groupby(key, sort=False).indices.values():
        t = df["ldate"].to_numpy()[idx]
        s = np.sort(t)
        out[idx] = np.searchsorted(s, t, side="left") - np.searchsorted(s, t - w, side="left")
    return out


def add_features(c: pd.DataFrame, text_fit_before: str = "2015-01-01", seed: int = 0) -> pd.DataFrame:
    from sklearn.decomposition import TruncatedSVD
    from sklearn.feature_extraction.text import TfidfVectorizer

    c = c.copy()
    c["age_days"] = (c["ldate"] - pd.to_datetime((c["year"] - 1).astype(int).astype(str) + "-10-01")).dt.days
    c["miles"] = pd.to_numeric(c["miles"], errors="coerce").fillna(0).clip(0, 400_000)
    for col in ["injured", "deaths"]:
        c[col] = pd.to_numeric(c[col], errors="coerce").fillna(0)
    for col in FLAG_COLS:
        c[col] = (c[col] == "Y").astype(float)
    mmy = ["make", "model", "year"]
    c["vol_comp_90"] = _past_counts(c, [*mmy, "cgroup"], 90)
    c["vol_mmy_90"] = _past_counts(c, mmy, 90)
    c["comp_share_90"] = c["vol_comp_90"] / c["vol_mmy_90"].clip(lower=1)
    # "recall" in the text is masked: owners often mention recalls they heard about
    text = c["text"].fillna("").str.replace(r"\w*RECALL\w*", " ", regex=True, case=False)
    fit = text[c["ldate"] < pd.Timestamp(text_fit_before)]
    fit = fit.sample(min(len(fit), 150_000), random_state=seed)
    vec = TfidfVectorizer(min_df=20, max_features=50_000, sublinear_tf=True, stop_words="english")
    svd = TruncatedSVD(N_TEXT, random_state=seed).fit(vec.fit_transform(fit))
    c[TEXT_COLS] = svd.transform(vec.transform(text))
    return c


def load_cases() -> pd.DataFrame:
    c = load_complaints()
    c["y_recall"] = label(c, load_recalls())
    c = c[c["y_recall"] >= 0]
    return add_features(c).sort_values("ldate", kind="stable").reset_index(drop=True)


def targets(cases: pd.DataFrame, n: int, min_cases: int = 500, min_pos: int = 20,
            years: tuple[int, int] = (2016, 2022)) -> list[tuple]:
    """Newest qualifying model year per model line, with a predecessor year and enough positives in 3 years."""
    early = cases[cases["age_days"] <= 3 * 365 + 90]
    pos = early.groupby(["make", "model", "year"])["y_recall"].sum()
    cnt = cases.groupby(["make", "model", "year"]).size()
    cnt = cnt[pos.reindex(cnt.index).fillna(0) >= min_pos]
    cnt = cnt[(cnt >= min_cases) & cnt.index.get_level_values(2).isin(range(years[0], years[1] + 1))]
    have = set(cases.groupby(["make", "model", "year"]).size().index)
    out = [k for k in cnt.sort_values(ascending=False).index if (k[0], k[1], k[2] - 1) in have]
    seen, picked = set(), []
    for k in out:
        if (k[0], k[1]) not in seen:
            seen.add((k[0], k[1]))
            picked.append(k)
    return picked[:n]


def cold_start_split(cases: pd.DataFrame, target: tuple, mode: str, max_ctx: int, max_pred: int, max_test: int,
                     seed: int = 0) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(context, test) for a new model year. Context labels must be known (complaint + 365 days < first test
    complaint). mode="family" adds predecessor model years of the same model line, "no_family" drops the model line.
    """
    make, model, year = target
    is_t = (cases["make"] == make) & (cases["model"] == model) & (cases["year"] == year)
    tgt = cases[is_t]
    t_pred = tgt["ldate"].min()
    test = tgt[tgt["ldate"] <= t_pred + pd.Timedelta(days=3 * 365)]
    if len(test) > max_test:
        test = test.sample(max_test, random_state=seed)
    known = cases[(cases["ldate"] + HORIZON < t_pred) & (cases["ldate"] >= t_pred - pd.Timedelta(days=4 * 365))]
    line = (known["make"] == make) & (known["model"] == model)
    pred = known[line]
    pred = pred.sample(min(len(pred), max_pred), random_state=seed) if mode == "family" else pred.iloc[:0]
    other = known[~line]
    other = other.sample(min(len(other), max_ctx - len(pred)), random_state=seed)
    ctx = pd.concat([other, pred]).sort_values("ldate", kind="stable")
    assert (ctx["ldate"] + HORIZON < test["ldate"].min()).all()
    return ctx, test.sort_values("ldate", kind="stable")
