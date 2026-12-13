"""v13: on a drive model never seen in training, does SMART telemetry beat a maker/capacity/age rule? (Backblaze)

After scripts/get_backblaze.py. Unit = drive on the first day of a month; y = drive fails within the next 30 days.
Leave-one-model-out: context = all OTHER models' 2023 snapshots (labels known before 2024), test = the held-out
model's 2024 snapshots (all failures + a random 20k of the rest; AUC is unaffected by negative subsampling).
    uv run python scripts/run_v13_backblaze.py
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from ramp_transfer.models import fit_predict_proba
from ramp_transfer.stats import backoff_rate, mean_ci, paired_auc_ci, safe_auc

ROOT = Path(__file__).resolve().parents[1]
DIR = ROOT / "data" / "raw" / "backblaze"
OUT = ROOT / "results" / "v13"
COUNTERS = [5, 10, 187, 188, 197, 198, 199]
TELE_RAW = [*COUNTERS, 12, 192, 193, 194, 241, 242]
TELE_NORM = [1, 3, 5, 7, 187, 197]
METHODS = ["rule", "catboost|meta", "catboost|meta+tele", "catboost|tele", "tabicl|meta", "tabicl|meta+tele"]
PAIRS = [("catboost|meta+tele", "rule", "telemetry + metadata vs rule"),
         ("catboost|meta+tele", "catboost|meta", "telemetry value (CatBoost)"),
         ("tabicl|meta+tele", "tabicl|meta", "telemetry value (TabICL)"),
         ("tabicl|meta+tele", "catboost|meta+tele", "TabICL vs CatBoost"),
         ("catboost|meta", "rule", "metadata model vs rule")]


def maker(model: pd.Series) -> pd.Series:
    m = model.str.upper()
    return np.select([m.str.startswith("ST"), m.str.startswith("TOSHIBA"), m.str.startswith("HGST"),
                      m.str.startswith("WDC") | m.str.startswith("WD")], ["seagate", "toshiba", "hgst", "wdc"],
                     "other")


def load() -> pd.DataFrame:
    cols = (["date", "serial_number", "model", "capacity_bytes", "smart_9_raw"]
            + [f"smart_{i}_raw" for i in TELE_RAW] + [f"smart_{i}_normalized" for i in TELE_NORM])
    s = pd.read_parquet(DIR / "snapshots.parquet", columns=cols).sort_values(["serial_number", "date"])
    num = cols[3:]
    s[num] = s[num].astype("float32")
    s["model"] = s["model"].astype("category")
    s["serial_number"] = s["serial_number"].astype("category")
    f = pd.read_parquet(DIR / "failures.parquet").set_index("serial_number")["date"]
    fd = s["serial_number"].map(f)
    s = s[~(fd <= s["date"])].copy()  # already failed on/before the snapshot day
    fd = s["serial_number"].map(f)
    s["y"] = ((fd > s["date"]) & (fd <= s["date"] + pd.Timedelta(days=30))).astype(int)
    s["maker"] = pd.Categorical(maker(s["model"].astype(str)))
    s["cap_tb"] = (s["capacity_bytes"].clip(lower=0) / 1e12).round(0)
    s["age_d"] = s["smart_9_raw"] / 24
    s["age_bin"] = pd.cut(s["age_d"], [-1, 180, 365, 730, 1460, 2190, 1e9]).astype(str)
    g = s.groupby("serial_number", observed=True)
    for i in COUNTERS:
        c = f"smart_{i}_raw"
        s[f"d30_{i}"] = s[c] - g[c].shift(1)
        s[f"nz_{i}"] = (s[c] > 0).astype(float)
    for i in TELE_RAW:
        s[f"smart_{i}_raw"] = np.log1p(s[f"smart_{i}_raw"].clip(lower=0))
    # keep every failure and 20 % of the other drive-months (AUC is invariant to negative subsampling)
    keep = (s["y"] == 1).to_numpy() | (np.random.default_rng(1).random(len(s)) < 0.2)
    return s[keep].reset_index(drop=True)


def feats(df: pd.DataFrame) -> dict[str, list[str]]:
    meta = ["maker_code", "cap_tb", "age_d"]
    tele = ([f"smart_{i}_raw" for i in TELE_RAW] + [f"smart_{i}_normalized" for i in TELE_NORM]
            + [f"d30_{i}" for i in COUNTERS] + [f"nz_{i}" for i in COUNTERS])
    return {"meta": meta, "tele": tele, "meta+tele": meta + tele}


def run_target(s: pd.DataFrame, model: str, max_train_neg: int, max_ctx: int, rng) -> tuple[list, list]:
    ctx = s[(s["model"] != model) & (s["date"] < "2024-01-01")]
    te = s[(s["model"] == model) & (s["date"] >= "2024-01-01")]
    if te["y"].sum() < 15:
        return [], []
    neg = te.index[te["y"] == 0]
    te = te.loc[te.index[te["y"] == 1].union(rng.choice(neg, min(20000, len(neg)), replace=False))]
    cneg = ctx.index[ctx["y"] == 0]
    ctx = ctx.loc[ctx.index[ctx["y"] == 1].union(rng.choice(cneg, min(max_train_neg, len(cneg)), replace=False))]
    y, yc = te["y"].to_numpy(), ctx["y"].to_numpy()
    fs = feats(s)
    p = {"rule": backoff_rate(ctx, te, "y", [["age_bin"], ["age_bin", "maker"], ["age_bin", "maker", "cap_tb"]])}
    for name, cols in fs.items():
        p[f"catboost|{name}"] = fit_predict_proba("catboost", ctx[cols].to_numpy(float), yc, te[cols].to_numpy(float))
    # TabICL: all context positives + random negatives up to max_ctx
    pos = np.flatnonzero(yc == 1)
    sub = np.concatenate([pos, rng.choice(np.flatnonzero(yc == 0), max_ctx - len(pos), replace=False)])
    for name in ["meta", "meta+tele"]:
        cols = fs[name]
        p[f"tabicl|{name}"] = fit_predict_proba("tabicl", ctx[cols].to_numpy(float)[sub], yc[sub],
                                                te[cols].to_numpy(float))
    rows = [dict(model=model, method=k, auc=safe_auc(y, v), n_test=len(te), n_pos=int(y.sum())) for k, v in p.items()]
    prs = [dict(model=model, pair=lab, **dict(zip(["diff", "lo", "hi"], paired_auc_ci(y, p[a], p[b]), strict=True)))
           for a, b, lab in PAIRS]
    print(model, {r["method"]: round(r["auc"], 3) for r in rows}, flush=True)
    return rows, prs


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-models", type=int, default=20)
    ap.add_argument("--max-train-neg", type=int, default=200000)
    ap.add_argument("--max-ctx", type=int, default=10000)
    a = ap.parse_args()
    s = load()
    s["maker_code"] = s["maker"].map({m: i for i, m in enumerate(sorted(s["maker"].unique()))}).astype(float)
    top = s[s["date"] >= "2024-01-01"].groupby("model")["y"].sum().sort_values(ascending=False)
    OUT.mkdir(parents=True, exist_ok=True)
    part = OUT / "partial"
    part.mkdir(exist_ok=True)
    for m in top.index[: a.n_models]:
        f = part / (m.replace(" ", "_") + ".pkl")
        if not f.exists():
            pd.to_pickle(run_target(s, m, a.max_train_neg, a.max_ctx, np.random.default_rng(0)), f)
    res = [pd.read_pickle(part / (m.replace(" ", "_") + ".pkl")) for m in top.index[: a.n_models]]
    cls = pd.DataFrame([r for rows, _ in res for r in rows])
    pairs = pd.DataFrame([p for _, prs in res for p in prs])
    cls.to_csv(OUT / "cls.csv", index=False)
    pairs.to_csv(OUT / "pairs.csv", index=False)
    agg = cls.groupby("method")["auc"].agg(["median", "mean", "count"]).reset_index().sort_values("median")
    pr = []
    for lab, g in pairs.groupby("pair", sort=False):
        m_, lo, hi = mean_ci(g["diff"].to_numpy())
        pr.append(dict(pair=lab, mean_diff=m_, lo=lo, hi=hi, wins=int((g["lo"] > 0).sum()),
                       losses=int((g["hi"] < 0).sum()), n=len(g)))
    cell = lambda v: f"{v:.3f}" if isinstance(v, float) else str(v).replace("|", "\\|")  # noqa: E731
    fmt = lambda d: "\n".join(["| " + " | ".join(d.columns) + " |", "|" + "---|" * len(d.columns)]  # noqa: E731
                              + ["| " + " | ".join(cell(v) for v in r) + " |" for r in d.itertuples(index=False)])
    md = ["# v13: Backblaze, held-out drive models (train: other models 2023, test: held-out model 2024)", "",
          "y = drive fails within 30 days of a monthly snapshot. Rule = smoothed failure rate per age bin, maker "
          "and capacity (drive-months as denominator).", "", fmt(agg), "",
          "## Paired AUC differences (mean over held-out models, 95 % CI; wins/losses = per-model CI excludes 0)",
          "", fmt(pd.DataFrame(pr)), ""]
    (OUT / "summary.md").write_text("\n".join(md))
    print("\n".join(md))


if __name__ == "__main__":
    main()
