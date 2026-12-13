"""v9 (Track C): recall early warning for new model years from NHTSA complaints (text + structured fields).

For each held-out model year: context = complaints whose 365-day label is known before its first complaint,
with or without predecessor years of the same model line; test = its complaints in the first 3 years.
Questions: does complaint text add signal, do predecessor years add signal, TabICL vs CatBoost vs heuristics.

Quick CPU run:   uv run python scripts/run_v9_nhtsa.py --quick
Report:          uv run python scripts/run_v9_nhtsa.py --report
Sentence embeddings instead of TF-IDF (after scripts/embed_nhtsa.py):
                 uv run python scripts/run_v9_nhtsa.py --text emb
LLM-extracted fields instead of TF-IDF (after scripts/llm_extract_nhtsa.py):
                 uv run python scripts/run_v9_nhtsa.py --text llm
"""

from __future__ import annotations

import argparse
import glob
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

from ramp_transfer import nhtsa as nh
from ramp_transfer.models import fit_predict_proba
from ramp_transfer.stats import backoff_rate, mean_ci, paired_auc_ci, safe_auc

OUT_DEFAULT = Path(__file__).resolve().parents[1] / "results" / "v9"
CACHE = nh.DIR / "cases.pkl"
CFG = {True: dict(n_targets=3, max_ctx=1500, max_pred=500, max_test=400),
       False: dict(n_targets=30, max_ctx=4000, max_pred=1000, max_test=1000)}
# (model, feature set, context mode)
METHODS = [("catboost", "full", "family"), ("catboost", "no_text", "family"), ("catboost", "full", "no_family"),
           ("tabicl", "full", "family"), ("tabicl", "no_text", "family"), ("tabicl", "full", "no_family"),
           ("tabicl", "text_only", "family")]
PAIRS = [("tabicl|full|family", "catboost|full|family", "TabICL vs CatBoost"),
         ("tabicl|full|family", "tabicl|no_text|family", "text value (TabICL)"),
         ("catboost|full|family", "catboost|no_text|family", "text value (CatBoost)"),
         ("tabicl|full|family", "tabicl|full|no_family", "predecessor value (TabICL)"),
         ("catboost|full|family", "catboost|full|no_family", "predecessor value (CatBoost)"),
         ("tabicl|full|family", "base_volume", "TabICL vs volume heuristic")]


def load(cache: Path = CACHE) -> pd.DataFrame:
    if cache.exists():
        return pd.read_pickle(cache)
    c = nh.load_cases().drop(columns=["text"])
    c.to_pickle(cache)
    return c


def use_embeddings(cases: pd.DataFrame, path: Path = nh.DIR / "emb_bge_small.npz",
                   fit_before: str = "2015-01-01") -> pd.DataFrame:
    """Replace the TF-IDF/SVD text columns by a PCA of bge-small sentence embeddings (PCA fit on pre-2015 rows)."""
    from sklearn.decomposition import PCA

    z = np.load(path)
    idx, emb = z["idx"], z["emb"].astype(np.float32)
    fit = cases.loc[idx, "ldate"].to_numpy() < np.datetime64(fit_before)
    pca = PCA(nh.N_TEXT, random_state=0).fit(emb[fit])
    cases = cases.copy()
    cases[nh.TEXT_COLS] = np.nan
    cases.loc[idx, nh.TEXT_COLS] = pca.transform(emb)
    return cases


LLM_PAIRS = [("base_llm", "base_comp", "LLM component rule vs component rule"),
             ("catboost|full|family", "base_comp", "CatBoost + LLM fields vs component rule"),
             ("tabicl|full|family", "base_comp", "TabICL + LLM fields vs component rule")]


def use_llm(cases: pd.DataFrame, path: Path = nh.DIR / "llm_fields.jsonl") -> pd.DataFrame:
    """Replace the text columns by one-hot LLM component / failure mode, severity, flags and repair attempts."""
    f = pd.read_json(path, lines=True).set_index("idx")
    num = f.drop(columns=["component", "failure_mode", "summary"], errors="ignore").astype(float)
    cat = pd.get_dummies(f[["component", "failure_mode"]], prefix=["llm_c", "llm_m"], dtype=float)
    llm = pd.concat([num.add_prefix("llm_"), cat], axis=1)
    cases = cases.drop(columns=nh.TEXT_COLS).copy()
    nh.TEXT_COLS = list(llm.columns)
    cases[nh.TEXT_COLS] = np.nan
    cases.loc[llm.index, nh.TEXT_COLS] = llm.to_numpy()
    cases["llm_component"] = f["component"].reindex(cases.index).fillna("none")
    cases["llm_mode"] = f["failure_mode"].reindex(cases.index).fillna("none")
    PAIRS.extend(p for p in LLM_PAIRS if p not in PAIRS)
    return cases


def feature_frame(df: pd.DataFrame, groups: list[str], target: tuple) -> pd.DataFrame:
    x = df[nh.STRUCT + nh.TEXT_COLS].copy()
    for g in groups:
        x[f"g_{g}"] = (df["cgroup"] == g).astype(float)
    x["same_line"] = ((df["make"] == target[0]) & (df["model"] == target[1])).astype(float)
    return x


def columns(x: pd.DataFrame, fset: str) -> list[str]:
    struct = [c for c in x.columns if c not in nh.TEXT_COLS]
    return {"full": list(x.columns), "no_text": struct, "text_only": nh.TEXT_COLS}[fset]


def within_group_auc(te: pd.DataFrame, y: np.ndarray, p: np.ndarray, min_n: int = 30) -> float:
    aucs = [safe_auc(y[m], p[m]) for g in te["cgroup"].unique() if (m := (te["cgroup"] == g).to_numpy()).sum() >= min_n]
    aucs = [a for a in aucs if np.isfinite(a)]
    return float(np.mean(aucs)) if aucs else float("nan")


def run_job(cases: pd.DataFrame, target: tuple, cfg: dict, out: Path) -> None:
    name = "_".join(str(v) for v in target).replace(" ", "-").replace("/", "-").replace(".0", "")
    t0 = time.time()
    groups = cases["cgroup"].value_counts().index[:20].tolist()
    preds, rows = {}, []
    splits = {m: nh.cold_start_split(cases, target, m, cfg["max_ctx"], cfg["max_pred"], cfg["max_test"])
              for m in ["family", "no_family"]}
    te = splits["family"][1]
    y = te["y_recall"].to_numpy()
    ctx = splits["family"][0]
    rate = ctx.groupby("cgroup")["y_recall"].mean()
    preds["base_comp"] = te["cgroup"].map(rate).fillna(ctx["y_recall"].mean()).to_numpy(float)
    preds["base_volume"] = te["vol_comp_90"].to_numpy(float)
    if "llm_component" in te:
        preds["base_llm"] = backoff_rate(ctx, te, "y_recall", [["llm_component"], ["llm_component", "llm_mode"]])
    n_pred = int(((ctx["make"] == target[0]) & (ctx["model"] == target[1])).sum())
    x_te = feature_frame(te, groups, target)
    for model, fset, mode in METHODS:
        c = splits[mode][0]
        x_c = feature_frame(c, groups, target)
        cols = columns(x_c, fset)
        preds[f"{model}|{fset}|{mode}"] = fit_predict_proba(model, x_c[cols].to_numpy(float),
                                                            c["y_recall"].to_numpy(), x_te[cols].to_numpy(float))
    for k, p in preds.items():
        rows.append(dict(target=name, method=k, n_ctx=len(ctx), n_pred=n_pred,
                         n_test=len(te), pos_rate=float(y.mean()), auc=safe_auc(y, p),
                         ap=float(average_precision_score(y, p)) if 0 < y.sum() < len(y) else float("nan"),
                         within_group_auc=within_group_auc(te, y, p)))
    pr = [dict(target=name, pair=lab, **dict(zip(["diff", "lo", "hi"], paired_auc_ci(y, preds[a], preds[b]),
                                                strict=True)))
          for a, b, lab in PAIRS if 0 < y.sum() < len(y)]
    out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(out / f"cls_{name}.csv", index=False)
    pd.DataFrame(pr).to_csv(out / f"pairs_{name}.csv", index=False)
    print(f"{name}: n_test={len(te)} pos={y.mean():.3f} {time.time() - t0:.0f}s", flush=True)


def _load(out: Path, prefix: str) -> pd.DataFrame:
    files = sorted(glob.glob(str(out / f"{prefix}_*.csv")))
    frames = [pd.read_csv(f) for f in files if Path(f).stat().st_size > 1]
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def _fmt(df: pd.DataFrame) -> str:
    cell = lambda v: f"{v:.3f}" if isinstance(v, float) else str(v).replace("|", "\\|")  # noqa: E731
    lines = ["| " + " | ".join(df.columns) + " |", "|" + "---|" * len(df.columns)]
    return "\n".join(lines + ["| " + " | ".join(cell(v) for v in r) + " |" for r in df.itertuples(index=False)])


def report(out: Path = OUT_DEFAULT) -> None:
    cls, pairs = _load(out, "cls"), _load(out, "pairs")
    if not len(cls):
        return
    agg = cls.groupby("method").agg(auc_median=("auc", "median"), auc_mean=("auc", "mean"),
                                    ap_mean=("ap", "mean"), within_group_auc=("within_group_auc", "median"),
                                    n_targets=("target", "nunique")).reset_index().sort_values("auc_median")
    pos = cls.drop_duplicates("target")[["pos_rate", "n_test"]].mean()
    md = ["# v9 / Track C: NHTSA recall early warning for new model years", "",
          f"{cls['target'].nunique()} held-out model years, mean test positive rate {pos['pos_rate']:.3f}, "
          f"mean test size {pos['n_test']:.0f}. AP = average precision (base rate = positive rate).", "",
          _fmt(agg), ""]
    if len(pairs):
        rows = []
        for lab, g in pairs.groupby("pair", sort=False):
            m, lo, hi = mean_ci(g["diff"].to_numpy())
            rows.append(dict(pair=lab, mean_diff=m, lo=lo, hi=hi, wins=int((g["lo"] > 0).sum()),
                             losses=int((g["hi"] < 0).sum()), n=len(g)))
        md += ["## Paired AUC differences (mean over model years, 95 % bootstrap CI; wins/losses = per-target CI "
               "excludes 0)", "", _fmt(pd.DataFrame(rows)), ""]
    (out / "summary.md").write_text("\n".join(md))
    print("\n".join(md))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--report", action="store_true")
    ap.add_argument("--out", type=Path)
    ap.add_argument("--text", choices=["tfidf", "emb", "llm"], default="tfidf")
    a = ap.parse_args()
    suffix = ("" if a.text == "tfidf" else f"_{a.text}") + ("_quick" if a.quick else "")
    out = a.out or OUT_DEFAULT.parent / f"v9{suffix}"
    if not a.report:
        cfg = CFG[a.quick]
        cases = load()
        if a.text == "emb":
            cases = use_embeddings(cases)
        if a.text == "llm":
            cases = use_llm(cases)
        for t in nh.targets(cases, cfg["n_targets"]):
            run_job(cases, t, cfg, out)
    report(out)


if __name__ == "__main__":
    main()
