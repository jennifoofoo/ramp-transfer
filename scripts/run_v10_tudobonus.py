"""v10: do photos beat intake rules? TudoBonus refurbished appliances, target = remanufacturing grade.

Methods per split: rule (smoothed grade rate per SKU, all labelled history incl. units without photos),
CatBoost on intake metadata (photo units / all units), image-only logistic regression, CatBoost and TabICL on
metadata + frozen DINOv2 image embeddings (PCA fitted on the training fold only).
Splits: "time" = last 30 % of photo units by created_at; "new_sku" = 5-fold GroupKFold over SKU.

  uv run python scripts/get_tudobonus.py          # images
  uv run python scripts/run_v10_tudobonus.py --embed
  uv run python scripts/run_v10_tudobonus.py
  uv run python scripts/run_v10_tudobonus.py --report
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler

from ramp_transfer import tudobonus as tb
from ramp_transfer.models import fit_predict_proba
from ramp_transfer.stats import paired_auc_ci, safe_auc

OUT = Path(__file__).resolve().parents[1] / "results" / "v10"
EMB = tb.DIR / "emb_dinov2_small.npz"
N_PCA = 32
TARGETS = ["y_excellent", "y_good"]
PAIRS = [("catboost|tab+img", "rule", "photos + metadata vs rule"),
         ("catboost|tab+img", "catboost|tab_all", "photos + metadata vs metadata (all units)"),
         ("catboost|tab+img", "catboost|tab", "image value (CatBoost)"),
         ("tabicl|tab+img", "tabicl|tab", "image value (TabICL)"),
         ("img_only", "rule", "photos only vs rule")]


def embed(model_name: str = "facebook/dinov2-small", batch: int = 32) -> None:
    import torch
    from PIL import Image
    from transformers import AutoImageProcessor, AutoModel

    cases = tb.load_cases()
    ids = cases.loc[cases["has_img"], "interaction_id"].tolist()
    proc, model = AutoImageProcessor.from_pretrained(model_name), AutoModel.from_pretrained(model_name).eval()
    torch.set_num_threads(8)
    paths = [(i, p) for i in ids for p in tb.images(i)]
    out = []
    with torch.no_grad():
        for s in range(0, len(paths), batch):
            ims = [Image.open(p).convert("RGB") for _, p in paths[s:s + batch]]
            h = model(**proc(images=ims, return_tensors="pt")).last_hidden_state
            out.append(torch.cat([h[:, 0], h[:, 1:].mean(1)], 1).numpy())
            if s % (batch * 20) == 0:
                print(f"{s}/{len(paths)}", flush=True)
    e = np.concatenate(out)
    owner = np.array([i for i, _ in paths])
    per = np.stack([e[owner == i].mean(0) for i in ids])
    np.savez(EMB, ids=np.array(ids), emb=per.astype(np.float32))
    print(EMB, per.shape)


def tab_frame(df: pd.DataFrame, codes: dict[str, dict]) -> np.ndarray:
    cat = np.column_stack([df[c].map(codes[c]).fillna(-1).to_numpy(float) for c in tb.CAT])
    return np.column_stack([cat, df[[*tb.NUM, "month"]].to_numpy(float)])


def catboost(x_tr: pd.DataFrame, y_tr, x_te: pd.DataFrame, cats: list[str]) -> np.ndarray:
    from catboost import CatBoostClassifier

    m = CatBoostClassifier(iterations=400, learning_rate=0.05, depth=6, verbose=0, thread_count=8,
                           random_seed=0, cat_features=cats)
    return m.fit(x_tr, y_tr).predict_proba(x_te)[:, 1]


def run_fold(pool: pd.DataFrame, tr: pd.DataFrame, te: pd.DataFrame, emb: dict, y: str, use_tabicl: bool) -> dict:
    p = {"rule": tb.rule_rate(pool, te, y)}
    cols = [*tb.CAT, *tb.NUM, "month"]
    p["catboost|tab"] = catboost(tr[cols], tr[y], te[cols], tb.CAT)
    p["catboost|tab_all"] = catboost(pool[cols], pool[y], te[cols], tb.CAT)
    e_tr, e_te = np.stack([emb[i] for i in tr["interaction_id"]]), np.stack([emb[i] for i in te["interaction_id"]])
    sc = StandardScaler().fit(e_tr)
    pca = PCA(N_PCA, random_state=0).fit(sc.transform(e_tr))
    z_tr, z_te = pca.transform(sc.transform(e_tr)), pca.transform(sc.transform(e_te))
    lr = LogisticRegression(C=0.1, max_iter=2000).fit(sc.transform(e_tr), tr[y])
    p["img_only"] = lr.predict_proba(sc.transform(e_te))[:, 1]
    zc = [f"z{i}" for i in range(N_PCA)]
    xi_tr = pd.concat([tr[cols].reset_index(drop=True), pd.DataFrame(z_tr, columns=zc)], axis=1)
    xi_te = pd.concat([te[cols].reset_index(drop=True), pd.DataFrame(z_te, columns=zc)], axis=1)
    p["catboost|tab+img"] = catboost(xi_tr, tr[y], xi_te, tb.CAT)
    if use_tabicl:
        codes = {c: {v: k for k, v in enumerate(pool[c].unique())} for c in tb.CAT}
        t_tr, t_te = tab_frame(tr, codes), tab_frame(te, codes)
        p["tabicl|tab"] = fit_predict_proba("tabicl", t_tr, tr[y].to_numpy(), t_te)
        p["tabicl|tab+img"] = fit_predict_proba("tabicl", np.column_stack([t_tr, z_tr]), tr[y].to_numpy(),
                                                np.column_stack([t_te, z_te]))
    return p


def splits(cases: pd.DataFrame):
    img = cases[cases["has_img"]]
    cut = img["created_at"].iloc[int(len(img) * 0.7)]
    yield "time", 0, cases[cases["created_at"] < cut], img[img["created_at"] < cut], img[img["created_at"] >= cut]
    for k, (a, b) in enumerate(GroupKFold(5).split(img, groups=img["sku"])):
        te = img.iloc[b]
        yield "new_sku", k, cases[~cases["sku"].isin(set(te["sku"]))], img.iloc[a], te


def within_auc(y: np.ndarray, p: np.ndarray, group: np.ndarray, min_n: int = 30) -> float:
    """Mean AUC inside each product type: does the method rank units of the same type, or only the types?"""
    a = [safe_auc(y[m], p[m]) for g in np.unique(group) if (m := group == g).sum() >= min_n]
    a = [v for v in a if np.isfinite(v)]
    return float(np.mean(a)) if a else float("nan")


def _fmt(df: pd.DataFrame) -> str:
    cell = lambda v: f"{v:.3f}" if isinstance(v, float) else str(v).replace("|", "\\|")  # noqa: E731
    lines = ["| " + " | ".join(df.columns) + " |", "|" + "---|" * len(df.columns)]
    return "\n".join(lines + ["| " + " | ".join(cell(v) for v in r) + " |" for r in df.itertuples(index=False)])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--embed", action="store_true")
    ap.add_argument("--no-tabicl", action="store_true")
    ap.add_argument("--report", action="store_true")
    a = ap.parse_args()
    if a.embed:
        embed()
        return
    cases = tb.load_cases()
    z = np.load(EMB)
    emb = dict(zip(z["ids"].tolist(), z["emb"], strict=True))
    cases["has_img"] &= cases["interaction_id"].isin(emb)
    if a.report:
        report(int(cases["has_img"].sum()), len(cases))
        return
    rows, pairs = [], []
    for y in TARGETS:
        oof: dict[str, list] = {}
        for split, k, pool, tr, te in splits(cases):
            p = run_fold(pool, tr, te, emb, y, not a.no_tabicl)
            yt = te[y].to_numpy()
            print(y, split, k, {m: round(safe_auc(yt, v), 3) for m, v in p.items()}, flush=True)
            # new_sku folds are pooled into one out-of-fold prediction per unit
            oof.setdefault(split, []).append((yt, p, len(tr), len(pool), te["product_type"].to_numpy()))
        for split, parts in oof.items():
            yt = np.concatenate([q[0] for q in parts])
            p = {m: np.concatenate([q[1][m] for q in parts]) for m in parts[0][1]}
            ptype = np.concatenate([q[4] for q in parts])
            rows += [dict(target=y, split=split, method=m, n_train=int(np.mean([q[2] for q in parts])),
                          n_pool=int(np.mean([q[3] for q in parts])), n_test=len(yt), pos=float(yt.mean()),
                          auc=safe_auc(yt, v), within_type_auc=within_auc(yt, v, ptype)) for m, v in p.items()]
            pairs += [dict(target=y, split=split, pair=lab,
                           **dict(zip(["diff", "lo", "hi"], paired_auc_ci(yt, p[m1], p[m2], n_boot=1000),
                                      strict=True)))
                      for m1, m2, lab in PAIRS if m1 in p and m2 in p]
    OUT.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(OUT / "cls.csv", index=False)
    pd.DataFrame(pairs).to_csv(OUT / "pairs.csv", index=False)
    report(int(cases["has_img"].sum()), len(cases))


def report(n_img: int, n_all: int) -> None:
    cls, pr = pd.read_csv(OUT / "cls.csv"), pd.read_csv(OUT / "pairs.csv")
    agg = cls.sort_values(["target", "split", "auc"])[["target", "split", "method", "auc", "within_type_auc",
                                                        "n_train", "n_pool", "n_test", "pos"]]
    md = ["# v10: do photos beat intake rules? (TudoBonus refurbished appliances)", "",
          f"{n_img} photo units (mean of DINOv2-small embeddings over ~4-6 photos), {n_all} labelled units in "
          "total (rule and tab_all also use units without photos). Targets: y_excellent = grade Excellent, "
          "y_good = lowest grade Good. new_sku AUC is on pooled out-of-fold predictions.", "", _fmt(agg), "",
          "## Paired AUC differences (95 % case-bootstrap CI)", "", _fmt(pr), ""]
    (OUT / "summary.md").write_text("\n".join(md))
    print("\n".join(md))


if __name__ == "__main__":
    main()
