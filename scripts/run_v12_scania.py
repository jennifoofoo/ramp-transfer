"""v12: does truck telemetry beat a spec/age rule for verified repairs on unseen truck variants? (SCANIA Component X)

Data (CC BY 4.0, https://researchdata.se/en/catalogue/dataset/2024-34/3) in data/raw/scania/:
train_operational_readouts.csv, train_specifications.csv, train_tte.csv.
Per vehicle one random evaluation time t* from its readouts (as in SCANIA's validation protocol);
y = Component X repaired within the next H time steps. Healthy vehicles with less than H steps of follow-up
after t* are dropped (label unknown). Split: 5-fold GroupKFold over the full spec tuple (test variants unseen).
    uv run python scripts/run_v12_scania.py
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold

from ramp_transfer.models import fit_predict_proba
from ramp_transfer.stats import backoff_rate, paired_auc_ci, safe_auc

ROOT = Path(__file__).resolve().parents[1]
DIR = ROOT / "data" / "raw" / "scania"
OUT = ROOT / "results" / "v12"
SPEC = [f"Spec_{i}" for i in range(8)]


def build(h: int, seed: int = 0) -> tuple[pd.DataFrame, list[str]]:
    ro = pd.read_csv(DIR / "train_operational_readouts.csv", dtype="float32").sort_values(["vehicle_id", "time_step"])
    ro["vehicle_id"] = ro["vehicle_id"].astype(int)
    tte = pd.read_csv(DIR / "train_tte.csv").set_index("vehicle_id")
    spec = pd.read_csv(DIR / "train_specifications.csv").set_index("vehicle_id")
    tele = [c for c in ro.columns if c not in ("vehicle_id", "time_step")]
    rng = np.random.default_rng(seed)
    pick = ro.groupby("vehicle_id").cumcount()
    n = ro.groupby("vehicle_id")["time_step"].transform("size")
    k = ro["vehicle_id"].map(pd.Series(rng.random(ro["vehicle_id"].nunique()),
                                       index=ro["vehicle_id"].unique()))
    sel = pick == np.floor(k * n).astype(int)
    prev = ro.groupby("vehicle_id")[tele].shift(1)
    snap = ro[sel].copy()
    snap[[f"d_{c}" for c in tele]] = (snap[tele].to_numpy() - prev[sel].to_numpy())
    snap = snap.join(tte, on="vehicle_id").join(spec, on="vehicle_id")
    left = snap["length_of_study_time_step"] - snap["time_step"]
    snap["y"] = ((snap["in_study_repair"] == 1) & (left <= h)).astype(int)
    snap = snap[(snap["in_study_repair"] == 1) | (left > h)].reset_index(drop=True)
    snap["age_bin"] = pd.cut(snap["time_step"], [-1, 50, 100, 150, 200, 300, 1e9]).astype(str)
    snap["variant"] = snap[SPEC].astype(str).agg("|".join, axis=1)
    return snap, tele + [f"d_{c}" for c in tele]


def codes(tr: pd.DataFrame, te: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    m = {c: {v: i for i, v in enumerate(sorted(tr[c].unique()))} for c in SPEC}
    f = lambda d: np.column_stack([d[c].map(m[c]).fillna(-1).to_numpy(float) for c in SPEC]  # noqa: E731
                                  + [d["time_step"].to_numpy(float)])
    return f(tr), f(te)


def run(h: int, max_ctx: int) -> pd.DataFrame:
    df, tele = build(h)
    print(df.shape, df["y"].mean().round(4), df["variant"].nunique(), flush=True)
    preds = {k: np.zeros(len(df)) for k in ["rule_age", "rule_age_spec", "catboost|meta", "catboost|meta+tele",
                                             "catboost|tele", "tabicl|meta", "tabicl|meta+tele"]}
    rng = np.random.default_rng(0)
    for f, (i_tr, i_te) in enumerate(GroupKFold(5).split(df, groups=df["variant"])):
        tr, te = df.iloc[i_tr], df.iloc[i_te]
        preds["rule_age"][i_te] = backoff_rate(tr, te, "y", [["age_bin"]])
        preds["rule_age_spec"][i_te] = backoff_rate(tr, te, "y", [["age_bin"], ["age_bin", "Spec_0"]])
        m_tr, m_te = codes(tr, te)
        t_tr, t_te = tr[tele].to_numpy(float), te[tele].to_numpy(float)
        x = {"meta": (m_tr, m_te), "tele": (t_tr, t_te),
             "meta+tele": (np.column_stack([m_tr, t_tr]), np.column_stack([m_te, t_te]))}
        y = tr["y"].to_numpy()
        for name, (a, b) in x.items():
            preds[f"catboost|{name}"][i_te] = fit_predict_proba("catboost", a, y, b)
        sub = rng.choice(len(tr), min(max_ctx, len(tr)), replace=False)
        for name in ["meta", "meta+tele"]:
            a, b = x[name]
            preds[f"tabicl|{name}"][i_te] = fit_predict_proba("tabicl", a[sub], y[sub], b)
        print(f"H={h} fold {f}", {k: round(safe_auc(te['y'].to_numpy(), v[i_te]), 3) for k, v in preds.items()},
              flush=True)
    y = df["y"].to_numpy()
    rows = [dict(h=h, method=k, auc=safe_auc(y, p), n=len(df), pos=float(y.mean())) for k, p in preds.items()]
    pairs = [("catboost|meta+tele", "rule_age_spec", "telemetry + spec vs rule"),
             ("catboost|meta+tele", "catboost|meta", "telemetry value (CatBoost)"),
             ("tabicl|meta+tele", "tabicl|meta", "telemetry value (TabICL)"),
             ("tabicl|meta+tele", "catboost|meta+tele", "TabICL vs CatBoost"),
             ("catboost|meta", "rule_age_spec", "spec model vs rule")]
    pr = [dict(h=h, pair=lab, **dict(zip(["diff", "lo", "hi"], paired_auc_ci(y, preds[a], preds[b]), strict=True)))
          for a, b, lab in pairs]
    return pd.DataFrame(rows), pd.DataFrame(pr)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-ctx", type=int, default=8000)
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    res = []
    for h in (48, 24):
        f = OUT / f"partial_h{h}.pkl"
        if not f.exists():
            pd.to_pickle(run(h, a.max_ctx), f)
        res.append(pd.read_pickle(f))
    cls, prs = zip(*res, strict=True)
    cls, prs = pd.concat(cls), pd.concat(prs)
    OUT.mkdir(parents=True, exist_ok=True)
    cls.to_csv(OUT / "cls.csv", index=False)
    prs.to_csv(OUT / "pairs.csv", index=False)
    cell = lambda v: f"{v:.3f}" if isinstance(v, float) else str(v).replace("|", "\\|")  # noqa: E731
    fmt = lambda d: "\n".join(["| " + " | ".join(d.columns) + " |", "|" + "---|" * len(d.columns)]  # noqa: E731
                              + ["| " + " | ".join(cell(v) for v in r) + " |" for r in d.itertuples(index=False)])
    md = ["# v12: SCANIA Component X, unseen truck variants (5-fold GroupKFold over the spec tuple)", "",
          "y = workshop-verified Component X repair within H time steps after a random evaluation time t*.", "",
          fmt(cls.sort_values(["h", "auc"])), "", "## Paired AUC differences (95 % bootstrap CI)", "", fmt(prs), ""]
    (OUT / "summary.md").write_text("\n".join(md))
    print("\n".join(md))


if __name__ == "__main__":
    main()
