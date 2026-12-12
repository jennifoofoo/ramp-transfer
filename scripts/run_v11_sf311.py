"""v11: do reporter photos predict a wasted crew trip? SF 311 street and sidewalk cleaning, 2025.

Target y_no_work: crew closed the request as "No Work Needed" / "Unable to Locate" (vs "Resolved").
Methods: rule (no-work rate per request detail x neighbourhood from all earlier labelled requests, incl. those
without a downloaded photo), CatBoost on intake fields (photo cases / all cases), image-only logistic regression,
CatBoost and TabICL on intake fields + frozen DINOv2 photo embeddings (PCA fitted on the training fold).
Splits: "time" = last 30 % of photo cases with a 14-day gap; "new_area" = 5-fold GroupKFold over neighbourhood.

  uv run python scripts/get_sf311.py --meta --images 10000
  uv run python scripts/run_v11_sf311.py --embed
  uv run python scripts/run_v11_sf311.py
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from run_v10_tudobonus import _fmt, catboost, within_auc
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler

from ramp_transfer import sf311
from ramp_transfer.models import fit_predict_proba
from ramp_transfer.stats import paired_auc_ci, safe_auc
from ramp_transfer.vision import embed_paths

OUT = Path(__file__).resolve().parents[1] / "results" / "v11"
EMB = sf311.DIR / "emb_dinov2_small.npz"
N_PCA = 32
Y = "y_no_work"
PAIRS = [("catboost|tab+img", "rule", "photo + intake vs rule"),
         ("catboost|tab+img", "catboost|tab_all", "photo + intake vs intake (all requests)"),
         ("catboost|tab+img", "catboost|tab", "image value (CatBoost)"),
         ("tabicl|tab+img", "tabicl|tab", "image value (TabICL)"),
         ("img_only", "rule", "photo only vs rule")]


def embed() -> None:
    c = sf311.load_cases()
    ids = c.loc[c["has_img"], "service_request_id"].tolist()
    e = embed_paths([sf311.DIR / "img" / f"{i}.jpg" for i in ids])
    np.savez(EMB, ids=np.array(ids), emb=e.astype(np.float32))
    print(EMB, e.shape)


def codes_frame(df: pd.DataFrame, codes: dict) -> np.ndarray:
    cat = np.column_stack([df[c].map(codes[c]).fillna(-1).to_numpy(float) for c in sf311.CAT])
    return np.column_stack([cat, df[sf311.NUM].to_numpy(float)])


def run_fold(pool, tr, te, emb, use_tabicl: bool, max_pool: int = 30_000) -> dict:
    cols = [*sf311.CAT, *sf311.NUM]
    p = {"rule": sf311.rule_rate(pool, te)}
    p["catboost|tab"] = catboost(tr[cols], tr[Y], te[cols], sf311.CAT)
    big = pool.sample(min(len(pool), max_pool), random_state=0)
    p["catboost|tab_all"] = catboost(big[cols], big[Y], te[cols], sf311.CAT)
    e_tr = np.stack([emb[i] for i in tr["service_request_id"]])
    e_te = np.stack([emb[i] for i in te["service_request_id"]])
    sc = StandardScaler().fit(e_tr)
    pca = PCA(N_PCA, random_state=0).fit(sc.transform(e_tr))
    z_tr, z_te = pca.transform(sc.transform(e_tr)), pca.transform(sc.transform(e_te))
    p["img_only"] = LogisticRegression(C=0.1, max_iter=2000).fit(sc.transform(e_tr), tr[Y]).predict_proba(
        sc.transform(e_te))[:, 1]
    zc = [f"z{i}" for i in range(N_PCA)]
    xi_tr = pd.concat([tr[cols].reset_index(drop=True), pd.DataFrame(z_tr, columns=zc)], axis=1)
    xi_te = pd.concat([te[cols].reset_index(drop=True), pd.DataFrame(z_te, columns=zc)], axis=1)
    p["catboost|tab+img"] = catboost(xi_tr, tr[Y], xi_te, sf311.CAT)
    if use_tabicl:
        codes = {c: {v: k for k, v in enumerate(pool[c].unique())} for c in sf311.CAT}
        t_tr, t_te = codes_frame(tr, codes), codes_frame(te, codes)
        p["tabicl|tab"] = fit_predict_proba("tabicl", t_tr, tr[Y].to_numpy(), t_te)
        p["tabicl|tab+img"] = fit_predict_proba("tabicl", np.column_stack([t_tr, z_tr]), tr[Y].to_numpy(),
                                                np.column_stack([t_te, z_te]))
    return p


def splits(c: pd.DataFrame, gap_days: int = 14):
    img = c[c["has_img"]]
    cut = img["t"].iloc[int(len(img) * 0.7)]
    known = cut - pd.Timedelta(days=gap_days)
    yield "time", 0, c[c["t"] < known], img[img["t"] < known], img[img["t"] >= cut]
    for k, (a, b) in enumerate(GroupKFold(5).split(img, groups=img["analysis_neighborhood"])):
        te = img.iloc[b]
        yield "new_area", k, c[~c["analysis_neighborhood"].isin(set(te["analysis_neighborhood"]))], img.iloc[a], te


def report(n_img: int, n_all: int) -> None:
    cls, pr = pd.read_csv(OUT / "cls.csv"), pd.read_csv(OUT / "pairs.csv")
    agg = cls.sort_values(["split", "auc"])[["split", "method", "auc", "within_detail_auc", "n_train", "n_pool",
                                             "n_test", "pos"]]
    md = ["# v11: do reporter photos predict a wasted crew trip? (SF 311 street cleaning 2025)", "",
          f"{n_img} requests with a downloaded photo (DINOv2-small embedding), {n_all} labelled requests in total "
          "(rule and tab_all also use requests without a downloaded photo). within_detail_auc = mean AUC inside a "
          "request detail (e.g. 'Bulky Items'). new_area AUC is on pooled out-of-fold predictions.", "",
          _fmt(agg), "", "## Paired AUC differences (95 % case-bootstrap CI)", "", _fmt(pr), ""]
    (OUT / "summary.md").write_text("\n".join(md))
    print("\n".join(md))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--embed", action="store_true")
    ap.add_argument("--no-tabicl", action="store_true")
    ap.add_argument("--report", action="store_true")
    a = ap.parse_args()
    if a.embed:
        embed()
        return
    c = sf311.load_cases()
    z = np.load(EMB)
    emb = dict(zip(z["ids"].tolist(), z["emb"], strict=True))
    c["has_img"] &= c["service_request_id"].isin(emb)
    if a.report:
        report(int(c["has_img"].sum()), len(c))
        return
    oof: dict[str, list] = {}
    for split, k, pool, tr, te in splits(c):
        p = run_fold(pool, tr, te, emb, not a.no_tabicl)
        yt = te[Y].to_numpy()
        print(split, k, {m: round(safe_auc(yt, v), 3) for m, v in p.items()}, flush=True)
        oof.setdefault(split, []).append((yt, p, len(tr), len(pool), te["service_details"].to_numpy()))
    rows, pairs = [], []
    for split, parts in oof.items():
        yt = np.concatenate([q[0] for q in parts])
        p = {m: np.concatenate([q[1][m] for q in parts]) for m in parts[0][1]}
        det = np.concatenate([q[4] for q in parts])
        rows += [dict(split=split, method=m, n_train=int(np.mean([q[2] for q in parts])),
                      n_pool=int(np.mean([q[3] for q in parts])), n_test=len(yt), pos=float(yt.mean()),
                      auc=safe_auc(yt, v), within_detail_auc=within_auc(yt, v, det)) for m, v in p.items()]
        pairs += [dict(split=split, pair=lab, **dict(zip(["diff", "lo", "hi"],
                                                         paired_auc_ci(yt, p[m1], p[m2], n_boot=1000), strict=True)))
                  for m1, m2, lab in PAIRS if m1 in p and m2 in p]
    OUT.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(OUT / "cls.csv", index=False)
    pd.DataFrame(pairs).to_csv(OUT / "pairs.csv", index=False)
    report(int(c["has_img"].sum()), len(c))


if __name__ == "__main__":
    main()
