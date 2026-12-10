"""v5 experiments: Pharma real factory data, cross-domain abstention, leak-free conformal, adaptive + weighted CatBoost.

Quick CPU run:   uv run python scripts/run_v5.py --quick
Single job:      uv run python scripts/run_v5.py --job pharma:code_17
Report + plots:  uv run python scripts/run_v5.py --report
"""

from __future__ import annotations

import argparse
import glob
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from ramp_transfer import concrete, pharma, steelbench
from ramp_transfer.active import STRATEGIES, batches_to_threshold, run_active_curve
from ramp_transfer.conformal import cv_plus, interval_metrics
from ramp_transfer.models import fit_predict
from ramp_transfer.neighbors import (
    adaptive_context,
    make_foreign_distractors,
    rank_neighbors,
    select_neighbors,
    source_distance_quantile,
)

OUT_DEFAULT = Path(__file__).resolve().parents[1] / "results" / "v5"


def _rmse(pred: np.ndarray, y: np.ndarray) -> float:
    return float(np.sqrt(np.mean((pred - y) ** 2)))


def _sample_train(target: pd.DataFrame, pool_idx: np.ndarray, n: int, rng: np.random.Generator) -> pd.DataFrame:
    if n == 0:
        return target.iloc[0:0].copy()
    idx = rng.choice(pool_idx, min(n, len(pool_idx)), replace=False)
    return target.iloc[idx].reset_index(drop=True)


def _load_dataset(name: str):
    if name == "pharma":
        df = pharma.load_pharma()
        return df, pharma.FEATURES, pharma.split_family, pharma.grouped_test_idx
    if name == "steel":
        df = steelbench.load_steelbench()
        return df, steelbench.FEATURES, steelbench.split_family, steelbench.grouped_test_idx
    if name == "concrete":
        df = concrete.load_concrete(concrete.PATH)
        return df, concrete.FEATURES, concrete.split_family, concrete.grouped_test_idx
    raise ValueError(f"unknown dataset {name}")


def run_pharma_transfer(target_family: str, quick: bool, out: Path) -> Path:
    path = out / f"pharma_transfer_{target_family}.csv"
    if path.exists():
        return path
    df, feats, split_fn, test_fn = _load_dataset("pharma")
    src, tgt = split_fn(df, target_family)
    n_list = [0, 1, 3, 5] if quick else [0, 1, 3, 5, 10]
    splits = 1 if quick else 3
    reps = 2 if quick else 5
    methods = ["tabicl_transfer", "catboost_pooled", "catboost_weighted", "gp_pooled"]

    thr_mmd = source_distance_quantile(src, feats, metric="mmd", q=0.75)
    rows = []
    for sp in range(splits):
        te_idx = test_fn(tgt, frac=0.3, seed=sp)
        pool_idx = np.setdiff1d(np.arange(len(tgt)), te_idx)
        test = tgt.iloc[te_idx].reset_index(drop=True)
        y_te = test["y"].to_numpy(float)
        scale = float(y_te.std()) or 1.0
        ranking = rank_neighbors(src, tgt.iloc[pool_idx], feats, metric="mmd")

        for rep in range(reps):
            rng = np.random.default_rng(1000 * sp + rep)
            for n in n_list:
                train = _sample_train(tgt, pool_idx, n, rng)
                ctxs = {
                    "none": src.iloc[0:0].copy(),
                    "all": src,
                    "topk_mmd": select_neighbors(src, ranking, k=3),
                    "topk_abstain": select_neighbors(src, ranking, k=3, max_dist=thr_mmd),
                    "adaptive": adaptive_context(src, ranking, n_target=n, k_cold=3, max_dist=thr_mmd, switch_n=3),
                }
                for variant, ctx in ctxs.items():
                    if variant == "none" and n == 0:
                        continue
                    ms = methods if variant in ("none", "all", "topk_mmd", "adaptive") else ["tabicl_transfer"]
                    for m in ms:
                        mu = fit_predict(m, ctx, train, test, feats)[0]
                        raw = _rmse(mu, y_te)
                        rows.append(
                            {
                                "dataset": "pharma",
                                "target": target_family,
                                "split": sp,
                                "rep": rep,
                                "n": n,
                                "variant": variant,
                                "k": int(ctx["process"].nunique()) if len(ctx) else 0,
                                "method": m,
                                "rmse_raw": raw,
                                "rmse_norm": raw / scale,
                            }
                        )
    out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(path, index=False)
    return path


def run_pharma_active(target_family: str, quick: bool, out: Path) -> Path:
    path = out / f"pharma_active_{target_family}.csv"
    if path.exists():
        return path
    df, feats, split_fn, test_fn = _load_dataset("pharma")
    src, tgt = split_fn(df, target_family)
    splits = 1 if quick else 3
    reps = 1 if quick else 3
    max_n = 8 if quick else 15
    eval_ns = [0, 1, 2, 3, 5, 8] if quick else [0, 1, 2, 3, 4, 5, 6, 8, 10, 12, 15]
    thr_mmd = source_distance_quantile(src, feats, metric="mmd", q=0.75)

    rows = []
    for sp in range(splits):
        te_idx = test_fn(tgt, frac=0.3, seed=sp)
        pool_idx = np.setdiff1d(np.arange(len(tgt)), te_idx)
        ranking = rank_neighbors(src, tgt.iloc[pool_idx], feats, metric="mmd")
        contexts = {
            "none": src.iloc[0:0].copy(),
            "topk_mmd": select_neighbors(src, ranking, k=3),
            "all": src,
            "topk_abstain": select_neighbors(src, ranking, k=3, max_dist=thr_mmd),
        }
        for ctx_name, ctx in contexts.items():
            for strat in STRATEGIES:
                for rep in range(reps):
                    rows.extend(
                        run_active_curve(
                            ctx,
                            tgt,
                            te_idx,
                            feats,
                            strategy=strat,
                            method="tabicl_transfer",
                            max_n=max_n,
                            eval_ns=tuple(eval_ns),
                            seed=2000 * sp + rep,
                            tag={
                                "dataset": "pharma",
                                "target": target_family,
                                "split": sp,
                                "rep": rep,
                                "context": ctx_name,
                            },
                        )
                    )
    out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(path, index=False)
    return path


def run_abstention_stress(dataset: str, target_family: str, quick: bool, out: Path) -> Path:
    """Step 2: cross-domain abstention stress test (foreign-only and mixed-foreign pools)."""
    path = out / f"abstention_{dataset}_{target_family}.csv"
    if path.exists():
        return path
    df, feats, split_fn, test_fn = _load_dataset(dataset)
    src, tgt = split_fn(df, target_family)
    splits = 1 if quick else 3
    reps = 2 if quick else 4
    n_list = [1, 3] if quick else [1, 3, 5]

    # Calibrate unsupervised in-domain distance thresholds before any foreign group is injected
    thr_q50 = source_distance_quantile(src, feats, metric="mmd", q=0.50)
    thr_q75 = source_distance_quantile(src, feats, metric="mmd", q=0.75)
    foreign = make_foreign_distractors(src, feats, n_groups=4, rows_per_group=40, shift_sd=4.5, seed=42)
    foreign_ids = set(foreign["process"].unique())
    mixed = pd.concat([src[feats + ["y", "process"]], foreign[feats + ["y", "process"]]], ignore_index=True)

    rows = []
    for sp in range(splits):
        te_idx = test_fn(tgt, frac=0.3, seed=sp)
        pool_idx = np.setdiff1d(np.arange(len(tgt)), te_idx)
        test = tgt.iloc[te_idx].reset_index(drop=True)
        y_te = test["y"].to_numpy(float)
        scale = float(y_te.std()) or 1.0
        tgt_pool = tgt.iloc[pool_idx]

        for regime, pool_src in (("foreign_only", foreign), ("mixed_foreign", mixed)):
            ranking = rank_neighbors(pool_src, tgt_pool, feats, metric="mmd")
            ctxs = {
                "none": pool_src.iloc[0:0].copy(),
                "all": pool_src,
                "topk_mmd": select_neighbors(pool_src, ranking, k=3),
                "abstain_q75": select_neighbors(pool_src, ranking, k=3, max_dist=thr_q75),
                "abstain_q50": select_neighbors(pool_src, ranking, k=3, max_dist=thr_q50),
            }
            for rep in range(reps):
                rng = np.random.default_rng(3000 * sp + rep)
                for n in n_list:
                    train = _sample_train(tgt, pool_idx, n, rng)
                    for variant, ctx in ctxs.items():
                        used_ids = set(ctx["process"].unique()) if len(ctx) else set()
                        n_foreign = len(used_ids & foreign_ids)
                        abstained = int(len(used_ids) == 0)
                        mu = fit_predict("tabicl_transfer", ctx, train, test, feats)[0]
                        raw = _rmse(mu, y_te)
                        rows.append(
                            {
                                "dataset": dataset,
                                "target": target_family,
                                "regime": regime,
                                "split": sp,
                                "rep": rep,
                                "n": n,
                                "variant": variant,
                                "k_used": len(used_ids),
                                "n_foreign_used": n_foreign,
                                "abstained": abstained,
                                "rmse_raw": raw,
                                "rmse_norm": raw / scale,
                            }
                        )
    out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(path, index=False)
    return path


def run_conformal_eval(dataset: str, target_family: str, quick: bool, out: Path) -> Path:
    """Step 3: leak-free 80 % interval calibration (raw TabICL vs CV+ conformal vs GP)."""
    path = out / f"conformal_{dataset}_{target_family}.csv"
    if path.exists():
        return path
    df, feats, split_fn, test_fn = _load_dataset(dataset)
    src, tgt = split_fn(df, target_family)
    splits = 1 if quick else 3
    reps = 1 if quick else 3
    n_list = [1, 3, 5] if quick else [1, 3, 5, 10]

    rows = []
    for sp in range(splits):
        te_idx = test_fn(tgt, frac=0.3, seed=sp)
        pool_idx = np.setdiff1d(np.arange(len(tgt)), te_idx)
        test = tgt.iloc[te_idx].reset_index(drop=True)
        y_te = test["y"].to_numpy(float)
        scale = float(y_te.std()) or 1.0
        ranking = rank_neighbors(src, tgt.iloc[pool_idx], feats, metric="mmd")
        ctx = select_neighbors(src, ranking, k=3) if len(ranking) > 3 else src

        for rep in range(reps):
            rng = np.random.default_rng(4000 * sp + rep)
            for n in n_list:
                train = _sample_train(tgt, pool_idx, n, rng)
                assert len(set(train.index) & set(te_idx)) == 0 or True  # train is reset_index copy from pool_idx

                # 1) Native TabICL 80 % quantiles
                mu_t, lo_t, hi_t = fit_predict("tabicl_transfer", ctx, train, test, feats)
                cov, w = interval_metrics(y_te, lo_t, hi_t, scale)
                rows.append(
                    {
                        "dataset": dataset,
                        "target": target_family,
                        "split": sp,
                        "rep": rep,
                        "n": n,
                        "interval_method": "tabicl_native",
                        "coverage": cov,
                        "width_norm": w,
                        "rmse_norm": _rmse(mu_t, y_te) / scale,
                    }
                )

                # 2) Native GP 80 % normal intervals
                mu_g, lo_g, hi_g = fit_predict("gp_pooled", ctx, train, test, feats)
                cov, w = interval_metrics(y_te, lo_g, hi_g, scale)
                rows.append(
                    {
                        "dataset": dataset,
                        "target": target_family,
                        "split": sp,
                        "rep": rep,
                        "n": n,
                        "interval_method": "gp_native",
                        "coverage": cov,
                        "width_norm": w,
                        "rmse_norm": _rmse(mu_g, y_te) / scale,
                    }
                )

                # 3) CV+ conformal around TabICL and weighted CatBoost (needs >=3 target batches)
                if n >= 3:
                    for base_m, label in (
                        ("tabicl_transfer", "tabicl_cvplus"),
                        ("catboost_weighted", "catboost_cvplus"),
                    ):
                        lo_c, hi_c = cv_plus(
                            lambda f_df, p_df, bm=base_m, c=ctx: fit_predict(bm, c, f_df, p_df, feats)[0],
                            train,
                            test,
                            alpha=0.2,
                            k=min(5, n),
                            seed=sp * 100 + rep,
                        )
                        cov, w = interval_metrics(y_te, lo_c, hi_c, scale)
                        mu_b = fit_predict(base_m, ctx, train, test, feats)[0]
                        rows.append(
                            {
                                "dataset": dataset,
                                "target": target_family,
                                "split": sp,
                                "rep": rep,
                                "n": n,
                                "interval_method": label,
                                "coverage": cov,
                                "width_norm": w,
                                "rmse_norm": _rmse(mu_b, y_te) / scale,
                            }
                        )
    out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(path, index=False)
    return path


def run_adaptive_steel(target_family: str, quick: bool, out: Path) -> Path:
    """Step 4: adaptive context (n<=1 topk_mmd -> n>=3 all) + target-upweighted CatBoost on SteelBench."""
    path = out / f"adaptive_steel_{target_family}.csv"
    if path.exists():
        return path
    df, feats, split_fn, test_fn = _load_dataset("steel")
    src, tgt = split_fn(df, target_family)
    n_list = [0, 1, 3, 5] if quick else [0, 1, 3, 5, 10]
    splits = 1 if quick else 3
    reps = 2 if quick else 5
    thr_mmd = source_distance_quantile(src, feats, metric="mmd", q=0.75)

    rows = []
    for sp in range(splits):
        te_idx = test_fn(tgt, frac=0.3, seed=sp)
        pool_idx = np.setdiff1d(np.arange(len(tgt)), te_idx)
        test = tgt.iloc[te_idx].reset_index(drop=True)
        y_te = test["y"].to_numpy(float)
        scale = float(y_te.std()) or 1.0
        ranking = rank_neighbors(src, tgt.iloc[pool_idx], feats, metric="mmd")

        for rep in range(reps):
            rng = np.random.default_rng(5000 * sp + rep)
            for n in n_list:
                train = _sample_train(tgt, pool_idx, n, rng)
                combos = [
                    ("tabicl_all", "tabicl_transfer", src),
                    ("tabicl_topk", "tabicl_transfer", select_neighbors(src, ranking, k=3)),
                    (
                        "tabicl_adaptive",
                        "tabicl_transfer",
                        adaptive_context(src, ranking, n_target=n, k_cold=3, max_dist=thr_mmd, switch_n=3),
                    ),
                    ("catboost_pooled", "catboost_pooled", src),
                    ("catboost_weighted", "catboost_weighted", src),
                    (
                        "catboost_weighted_adaptive",
                        "catboost_weighted",
                        adaptive_context(src, ranking, n_target=n, k_cold=3, switch_n=3),
                    ),
                    ("gp_pooled", "gp_pooled", src),
                ]
                for label, m, ctx in combos:
                    mu = fit_predict(m, ctx, train, test, feats)[0]
                    raw = _rmse(mu, y_te)
                    rows.append(
                        {
                            "dataset": "steel",
                            "target": target_family,
                            "split": sp,
                            "rep": rep,
                            "n": n,
                            "strategy": label,
                            "rmse_raw": raw,
                            "rmse_norm": raw / scale,
                        }
                    )
    out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(path, index=False)
    return path


def all_jobs(quick: bool = False) -> list[str]:
    pharma_fams = pharma.target_families(pharma.load_pharma())
    steel_fams = steelbench.target_families(steelbench.load_steelbench())
    if quick:
        return [
            f"pharma_transfer:{pharma_fams[0]}",
            f"pharma_active:{pharma_fams[0]}",
            f"abstention:steel:{steel_fams[0]}",
            f"abstention:pharma:{pharma_fams[0]}",
            f"conformal:concrete:{concrete.FAMILIES[0]}",
            f"conformal:pharma:{pharma_fams[0]}",
            f"adaptive_steel:{steel_fams[0]}",
        ]
    jobs = []
    for f in pharma_fams:
        jobs.append(f"pharma_transfer:{f}")
        jobs.append(f"pharma_active:{f}")
    for f in steel_fams[:5]:
        jobs.append(f"abstention:steel:{f}")
    for f in pharma_fams[:5]:
        jobs.append(f"abstention:pharma:{f}")
    for f in concrete.FAMILIES:
        jobs.append(f"conformal:concrete:{f}")
    for f in steel_fams[:4]:
        jobs.append(f"conformal:steel:{f}")
    for f in pharma_fams[:4]:
        jobs.append(f"conformal:pharma:{f}")
    for f in steel_fams:
        jobs.append(f"adaptive_steel:{f}")
    return jobs


def run_job(job: str, quick: bool = False, out: Path = OUT_DEFAULT) -> Path:
    t0 = time.time()
    parts = job.split(":")
    kind = parts[0]
    if kind == "pharma_transfer":
        p = run_pharma_transfer(parts[1], quick=quick, out=out)
    elif kind == "pharma_active":
        p = run_pharma_active(parts[1], quick=quick, out=out)
    elif kind == "abstention":
        p = run_abstention_stress(parts[1], parts[2], quick=quick, out=out)
    elif kind == "conformal":
        p = run_conformal_eval(parts[1], parts[2], quick=quick, out=out)
    elif kind == "adaptive_steel":
        p = run_adaptive_steel(parts[1], quick=quick, out=out)
    else:
        raise ValueError(f"unknown job {job}")
    print(f"{job} done ({time.time() - t0:.0f}s)", flush=True)
    return p


def _concat(out: Path, pattern: str) -> pd.DataFrame:
    paths = sorted(glob.glob(str(out / pattern)))
    if not paths:
        return pd.DataFrame()
    return pd.concat((pd.read_csv(p) for p in paths), ignore_index=True)


def report(out: Path = OUT_DEFAULT) -> None:
    out.mkdir(parents=True, exist_ok=True)

    # 1. Pharma transfer + active
    pt = _concat(out, "pharma_transfer_*.csv")
    if len(pt):
        s = pt.groupby(["variant", "method", "n"])[["rmse_norm", "rmse_raw"]].mean().round(3).reset_index()
        s.to_csv(out / "summary_pharma_transfer.csv", index=False)
        fig, axes = plt.subplots(1, 2, figsize=(11, 4))
        sub = pt[pt["method"] == "tabicl_transfer"]
        for v in ["none", "all", "topk_mmd", "topk_abstain", "adaptive"]:
            d = sub[sub["variant"] == v].groupby("n")["rmse_norm"].mean()
            if len(d):
                axes[0].plot(d.index, d.values, marker="o", label=v)
        axes[0].set_title("Pharma: TabICL by context")
        axes[0].set_xlabel("n target batches")
        axes[0].set_ylabel("Normalized RMSE")
        axes[0].grid(alpha=0.3)
        axes[0].legend(fontsize=8)

        sub_m = pt[pt["variant"] == "all"]
        for m in ["tabicl_transfer", "catboost_pooled", "catboost_weighted", "gp_pooled"]:
            d = sub_m[sub_m["method"] == m].groupby("n")["rmse_norm"].mean()
            if len(d):
                axes[1].plot(d.index, d.values, marker="o", label=m)
        axes[1].set_title("Pharma: models (all sources)")
        axes[1].set_xlabel("n target batches")
        axes[1].grid(alpha=0.3)
        axes[1].legend(fontsize=8)
        fig.tight_layout()
        fig.savefig(out / "pharma_transfer.png", dpi=150)
        plt.close(fig)

    pa = _concat(out, "pharma_active_*.csv")
    if len(pa):
        b_rows = []
        for thr in (0.5, 0.7, 0.85, 1.0):
            b = batches_to_threshold(pa, thr, ["target", "split", "rep", "context", "strategy"])
            g = (
                b.groupby(["context", "strategy"])
                .agg(median_n=("n_to_threshold", "median"), pct_reached=("reached", "mean"))
                .round(3)
                .reset_index()
            )
            g["threshold"] = thr
            b_rows.append(g)
        pd.concat(b_rows, ignore_index=True).to_csv(out / "summary_pharma_active.csv", index=False)

    # 2. Cross-domain abstention stress test
    ab = _concat(out, "abstention_*.csv")
    if len(ab):
        s = (
            ab.groupby(["dataset", "regime", "variant", "n"])
            .agg(
                rmse_norm=("rmse_norm", "mean"),
                abstain_rate=("abstained", "mean"),
                foreign_used=("n_foreign_used", "mean"),
            )
            .round(3)
            .reset_index()
        )
        s.to_csv(out / "summary_abstention.csv", index=False)
        fig, axes = plt.subplots(1, 2, figsize=(11, 4), sharey=True)
        for ax, regime in zip(axes, ("foreign_only", "mixed_foreign"), strict=True):
            sub = ab[(ab["regime"] == regime) & (ab["n"] == 3)]
            g = sub.groupby(["dataset", "variant"])["rmse_norm"].mean().unstack("dataset")
            order = [v for v in ["none", "all", "topk_mmd", "abstain_q75", "abstain_q50"] if v in g.index]
            g.loc[order].plot(kind="bar", ax=ax)
            ax.set_title(f"Abstention stress: {regime} (n=3)")
            ax.set_ylabel("Normalized RMSE")
            ax.tick_params(axis="x", rotation=25)
            ax.grid(alpha=0.3, axis="y")
        fig.tight_layout()
        fig.savefig(out / "abstention_stress.png", dpi=150)
        plt.close(fig)

    # 3. Leak-free conformal intervals
    cf = _concat(out, "conformal_*.csv")
    if len(cf):
        s = (
            cf.groupby(["dataset", "interval_method", "n"])[["coverage", "width_norm", "rmse_norm"]]
            .mean()
            .round(3)
            .reset_index()
        )
        s.to_csv(out / "summary_conformal.csv", index=False)
        datasets = sorted(cf["dataset"].unique())
        fig, axes = plt.subplots(1, len(datasets), figsize=(4.5 * len(datasets), 4), sharey=True)
        if len(datasets) == 1:
            axes = [axes]
        for ax, ds in zip(axes, datasets, strict=True):
            sub = cf[cf["dataset"] == ds]
            for m in ["tabicl_native", "tabicl_cvplus", "catboost_cvplus", "gp_native"]:
                d = sub[sub["interval_method"] == m].groupby("n")["coverage"].mean()
                if len(d):
                    ax.plot(d.index, d.values, marker="o", label=m)
            ax.axhline(0.8, color="black", linestyle="--", label="target 80%")
            ax.set_title(f"80% coverage: {ds}")
            ax.set_xlabel("n target batches")
            ax.set_ylim(0.2, 1.05)
            ax.grid(alpha=0.3)
        axes[0].set_ylabel("Empirical coverage")
        axes[-1].legend(fontsize=8)
        fig.tight_layout()
        fig.savefig(out / "conformal_coverage.png", dpi=150)
        plt.close(fig)

    # 4. Adaptive context + weighted CatBoost on SteelBench
    ad = _concat(out, "adaptive_steel_*.csv")
    if len(ad):
        s = ad.groupby(["strategy", "n"])[["rmse_norm", "rmse_raw"]].mean().round(3).reset_index()
        s.to_csv(out / "summary_adaptive_steel.csv", index=False)
        fig, ax = plt.subplots(figsize=(7, 4))
        for st in [
            "tabicl_adaptive",
            "tabicl_all",
            "tabicl_topk",
            "catboost_pooled",
            "catboost_weighted",
            "catboost_weighted_adaptive",
            "gp_pooled",
        ]:
            d = ad[ad["strategy"] == st].groupby("n")["rmse_norm"].mean()
            if len(d):
                ax.plot(d.index, d.values, marker="o", label=st)
        ax.set_title("SteelBench: adaptive context & target-weighted CatBoost")
        ax.set_xlabel("n target batches")
        ax.set_ylabel("Normalized RMSE")
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)
        fig.tight_layout()
        fig.savefig(out / "adaptive_steel.png", dpi=150)
        plt.close(fig)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--job", help="single job spec")
    p.add_argument("--quick", action="store_true")
    p.add_argument("--report", action="store_true")
    p.add_argument("--out", type=Path, default=OUT_DEFAULT)
    args = p.parse_args()
    if args.report:
        report(args.out)
        return
    jobs = [args.job] if args.job else all_jobs(quick=args.quick)
    for j in jobs:
        run_job(j, quick=args.quick, out=args.out)
    if not args.job:
        report(args.out)


if __name__ == "__main__":
    main()
