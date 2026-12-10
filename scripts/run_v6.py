"""v6 experiments: Our Ramp-Transfer Stack vs Vanilla Open-Source TabICL.

1. Domain/physics feature engineering vs raw features (SteelBench & Pharma)
2. Go/No-Go batch-release simulation (false-release / scrap rate: vanilla quantiles vs CV+ stack)
3. Pharma Moat curve (1 plant with M=1..7 historical products)
4. Unified Vanilla-vs-Stack scorecard (--report)

Quick CPU run:   uv run python scripts/run_v6.py --quick
Single job:      uv run python scripts/run_v6.py --job physics_steel:carbon_steel
Report + plots:  uv run python scripts/run_v6.py --report
"""

from __future__ import annotations

import argparse
import glob
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from ramp_transfer import pharma, steelbench
from ramp_transfer.conformal import cv_plus, interval_metrics
from ramp_transfer.features import add_pharma_physics, add_steel_physics, release_decision_metrics
from ramp_transfer.models import fit_predict
from ramp_transfer.neighbors import adaptive_context, rank_neighbors, select_neighbors, source_distance_quantile

OUT_DEFAULT = Path(__file__).resolve().parents[1] / "results" / "v6"


def _rmse(pred: np.ndarray, y: np.ndarray) -> float:
    return float(np.sqrt(np.mean((pred - y) ** 2)))


def _sample_train(target: pd.DataFrame, pool_idx: np.ndarray, n: int, rng: np.random.Generator) -> pd.DataFrame:
    if n == 0:
        return target.iloc[0:0].copy()
    idx = rng.choice(pool_idx, min(n, len(pool_idx)), replace=False)
    return target.iloc[idx].reset_index(drop=True)


def _load(dataset: str):
    if dataset == "pharma":
        df = pharma.load_pharma()
        df_p, extra = add_pharma_physics(df)
        return df_p, list(pharma.FEATURES), list(pharma.FEATURES) + extra, pharma.split_family, pharma.grouped_test_idx
    if dataset == "steel":
        df = steelbench.load_steelbench()
        df_p, extra = add_steel_physics(df)
        return (
            df_p,
            list(steelbench.FEATURES),
            list(steelbench.FEATURES) + extra,
            steelbench.split_family,
            steelbench.grouped_test_idx,
        )
    raise ValueError(f"unknown dataset {dataset}")


def run_physics(dataset: str, target_family: str, quick: bool, out: Path) -> Path:
    path = out / f"physics_{dataset}_{target_family}.csv"
    if path.exists():
        return path
    df, raw_feats, phys_feats, split_fn, test_fn = _load(dataset)
    src, tgt = split_fn(df, target_family)
    n_list = [0, 1, 3, 5] if quick else [0, 1, 3, 5, 10]
    splits = 1 if quick else 3
    reps = 2 if quick else 4

    rows = []
    for feat_set, feats in [("raw", raw_feats), ("physics", phys_feats)]:
        thr = source_distance_quantile(src, feats, metric="mmd", q=0.75)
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
                        "vanilla_all": src,
                        "stack_adaptive": adaptive_context(
                            src, ranking, n_target=n, k_cold=3, max_dist=thr, switch_n=3
                        ),
                    }
                    for mode, ctx in ctxs.items():
                        mu = fit_predict("tabicl_transfer", ctx, train, test, feats)[0]
                        raw = _rmse(mu, y_te)
                        rows.append(
                            {
                                "dataset": dataset,
                                "target": target_family,
                                "feature_set": feat_set,
                                "mode": mode,
                                "split": sp,
                                "rep": rep,
                                "n": n,
                                "rmse_raw": raw,
                                "rmse_norm": raw / scale,
                            }
                        )
    out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(path, index=False)
    return path


def run_release(dataset: str, target_family: str, quick: bool, out: Path) -> Path:
    path = out / f"release_{dataset}_{target_family}.csv"
    if path.exists():
        return path
    df, raw_feats, phys_feats, split_fn, test_fn = _load(dataset)
    src, tgt = split_fn(df, target_family)
    n_list = [5] if quick else [5, 10]
    splits = 1 if quick else 3
    reps = 2 if quick else 4

    thr = source_distance_quantile(src, phys_feats, metric="mmd", q=0.75)
    rows = []
    for sp in range(splits):
        te_idx = test_fn(tgt, frac=0.3, seed=sp)
        pool_idx = np.setdiff1d(np.arange(len(tgt)), te_idx)
        test = tgt.iloc[te_idx].reset_index(drop=True)
        y_te = test["y"].to_numpy(float)
        scale = float(y_te.std()) or 1.0
        ranking = rank_neighbors(src, tgt.iloc[pool_idx], phys_feats, metric="mmd")
        # Leak-free lower spec threshold derived only from source neighbors (or USP-like 88% for Pharma)
        top_src = select_neighbors(src, ranking, k=3)
        spec_min = 88.0 if dataset == "pharma" else float(np.quantile(top_src["y"].to_numpy(float), 0.25))

        for rep in range(reps):
            rng = np.random.default_rng(2000 * sp + rep)
            for n in n_list:
                train = _sample_train(tgt, pool_idx, n, rng)
                ctx_adapt = adaptive_context(src, ranking, n_target=n, k_cold=3, max_dist=thr, switch_n=3)

                # 1. Vanilla open-source TabICL: raw features, all source rows, native uncalibrated quantiles
                mu_v, lo_v, hi_v = fit_predict("tabicl_transfer", src, train, test, raw_feats)
                # 2. Our stack: adaptive context, physics features, CV+ conformal bounds (alpha=0.2)
                mu_s = fit_predict("tabicl_transfer", ctx_adapt, train, test, phys_feats)[0]
                lo_s, hi_s = cv_plus(
                    lambda f, p, c=ctx_adapt: fit_predict("tabicl_transfer", c, f, p, phys_feats)[0],
                    train, test, alpha=0.2, seed=rep,
                )
                # 3. Weighted CatBoost + CV+ on the same stack context
                mu_c = fit_predict("catboost_weighted", ctx_adapt, train, test, phys_feats)[0]
                lo_c, hi_c = cv_plus(
                    lambda f, p, c=ctx_adapt: fit_predict("catboost_weighted", c, f, p, phys_feats)[0],
                    train, test, alpha=0.2, seed=rep,
                )

                for name, mu, lo, hi in [
                    ("vanilla_tabicl_raw", mu_v, lo_v, hi_v),
                    ("stack_tabicl_cvplus", mu_s, lo_s, hi_s),
                    ("stack_catboost_cvplus", mu_c, lo_c, hi_c),
                ]:
                    cov, width = interval_metrics(y_te, lo, hi, scale)
                    rel = release_decision_metrics(y_te, lo, spec_min)
                    rows.append(
                        {
                            "dataset": dataset,
                            "target": target_family,
                            "split": sp,
                            "rep": rep,
                            "n": n,
                            "system": name,
                            "spec_min": spec_min,
                            "rmse_norm": _rmse(mu, y_te) / scale,
                            "cov80": cov,
                            "width_norm": width,
                            **rel,
                        }
                    )
    out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(path, index=False)
    return path


def run_moat_pharma(target_family: str, quick: bool, out: Path) -> Path:
    path = out / f"moat_pharma_{target_family}.csv"
    if path.exists():
        return path
    df, raw_feats, _, split_fn, test_fn = _load("pharma")
    src, tgt = split_fn(df, target_family)
    src_fams = sorted(src["family"].unique())
    m_list = [1, 4, len(src_fams)] if quick else [1, 2, 4, 7, len(src_fams)]
    m_list = sorted(set(min(m, len(src_fams)) for m in m_list))
    n_list = [0, 3] if quick else [0, 1, 3, 5]
    draws = 2 if quick else 5

    te_idx = test_fn(tgt, frac=0.3, seed=0)
    pool_idx = np.setdiff1d(np.arange(len(tgt)), te_idx)
    test = tgt.iloc[te_idx].reset_index(drop=True)
    y_te = test["y"].to_numpy(float)
    scale = float(y_te.std()) or 1.0

    rows = []
    for m in m_list:
        n_draws = 1 if m == len(src_fams) else draws
        for d in range(n_draws):
            rng = np.random.default_rng(500 * m + d)
            chosen = list(rng.choice(src_fams, m, replace=False)) if m < len(src_fams) else src_fams
            sub_src = src[src["family"].isin(chosen)].reset_index(drop=True)
            ranking = rank_neighbors(sub_src, tgt.iloc[pool_idx], raw_feats, metric="mmd")
            for n in n_list:
                train = _sample_train(tgt, pool_idx, n, rng)
                for mode, ctx in [
                    ("all", sub_src),
                    ("adaptive", adaptive_context(sub_src, ranking, n_target=n, k_cold=min(3, m), switch_n=3)),
                ]:
                    mu = fit_predict("tabicl_transfer", ctx, train, test, raw_feats)[0]
                    rows.append(
                        {
                            "dataset": "pharma",
                            "target": target_family,
                            "M": m,
                            "draw": d,
                            "n": n,
                            "mode": mode,
                            "rmse_norm": _rmse(mu, y_te) / scale,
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
            f"physics_pharma:{pharma_fams[0]}",
            f"physics_steel:{steel_fams[0]}",
            f"release_pharma:{pharma_fams[0]}",
            f"release_steel:{steel_fams[0]}",
            f"moat_pharma:{pharma_fams[0]}",
        ]
    return (
        [f"physics_pharma:{f}" for f in pharma_fams]
        + [f"physics_steel:{f}" for f in steel_fams]
        + [f"release_pharma:{f}" for f in pharma_fams[:5]]
        + [f"release_steel:{f}" for f in steel_fams[:5]]
        + [f"moat_pharma:{f}" for f in pharma_fams]
    )


def run_job(job: str, quick: bool = False, out: Path = OUT_DEFAULT) -> Path:
    t0 = time.time()
    kind, arg = job.split(":", 1)
    if kind == "physics_pharma":
        p = run_physics("pharma", arg, quick, out)
    elif kind == "physics_steel":
        p = run_physics("steel", arg, quick, out)
    elif kind == "release_pharma":
        p = run_release("pharma", arg, quick, out)
    elif kind == "release_steel":
        p = run_release("steel", arg, quick, out)
    elif kind == "moat_pharma":
        p = run_moat_pharma(arg, quick, out)
    else:
        raise ValueError(f"unknown job {job}")
    print(f"{job} done ({time.time() - t0:.0f}s)", flush=True)
    return p


def _concat(out: Path, pattern: str) -> pd.DataFrame | None:
    files = sorted(glob.glob(str(out / pattern)))
    if not files:
        return None
    return pd.concat([pd.read_csv(f) for f in files], ignore_index=True)


def report(out: Path = OUT_DEFAULT) -> None:
    df_ph = _concat(out, "physics_*.csv")
    if df_ph is not None:
        tab = (
            df_ph.groupby(["dataset", "feature_set", "mode", "n"])
            .agg(rmse_norm=("rmse_norm", "mean"), rmse_raw=("rmse_raw", "mean"))
            .reset_index()
        )
        tab.to_csv(out / "summary_physics.csv", index=False)
        fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.0))
        for ax, ds in zip(axes, ["pharma", "steel"], strict=False):
            sub = tab[tab["dataset"] == ds]
            for (fs, mode), g in sub.groupby(["feature_set", "mode"]):
                ls = "-" if fs == "physics" else "--"
                ax.plot(g["n"], g["rmse_norm"], marker="o", linestyle=ls, label=f"{mode} ({fs})")
            ax.set_title(f"{ds.capitalize()}: Physics vs Raw Features")
            ax.set_xlabel("Target batches n")
            ax.set_ylabel("Normalized RMSE")
            ax.legend(fontsize=8)
            ax.grid(alpha=0.3)
        fig.tight_layout()
        fig.savefig(out / "physics_lift.png", dpi=150)
        plt.close(fig)

    df_rel = _concat(out, "release_*.csv")
    if df_rel is not None:
        tab = (
            df_rel.groupby(["dataset", "system", "n"])
            .agg(
                rmse_norm=("rmse_norm", "mean"),
                cov80=("cov80", "mean"),
                width_norm=("width_norm", "mean"),
                release_rate=("release_rate", "mean"),
                false_release_rate=("false_release_rate", "mean"),
                oos_caught_rate=("oos_caught_rate", "mean"),
            )
            .reset_index()
        )
        tab.to_csv(out / "summary_release.csv", index=False)
        fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.0))
        for ax, ds in zip(axes, ["pharma", "steel"], strict=False):
            sub = tab[(tab["dataset"] == ds) & (tab["n"] == tab["n"].min())]
            x = np.arange(len(sub))
            ax.bar(x - 0.18, sub["false_release_rate"] * 100, width=0.35, label="False release / scrap (%)")
            ax.bar(x + 0.18, sub["oos_caught_rate"] * 100, width=0.35, label="OOS caught (%)")
            ax.set_xticks(x)
            ax.set_xticklabels(sub["system"], rotation=15, ha="right", fontsize=8)
            ax.set_title(f"{ds.capitalize()} Go/No-Go (n={int(sub['n'].iloc[0])})")
            ax.set_ylabel("Percent (%)")
            ax.legend(fontsize=8)
            ax.grid(axis="y", alpha=0.3)
        fig.tight_layout()
        fig.savefig(out / "release_safety.png", dpi=150)
        plt.close(fig)

    df_m = _concat(out, "moat_pharma_*.csv")
    if df_m is not None:
        tab = df_m.groupby(["mode", "M", "n"])["rmse_norm"].mean().reset_index()
        tab.to_csv(out / "summary_moat_pharma.csv", index=False)
        fig, ax = plt.subplots(figsize=(6.0, 4.0))
        for (mode, n), g in tab[tab["n"].isin([0, 3])].groupby(["mode", "n"]):
            ls = "-" if mode == "adaptive" else "--"
            ax.plot(g["M"], g["rmse_norm"], marker="o", linestyle=ls, label=f"{mode}, n={n}")
        ax.set_title("Pharma Data Moat (Historical Product Families M)")
        ax.set_xlabel("Historical families M")
        ax.set_ylabel("Normalized RMSE")
        ax.legend(fontsize=8)
        ax.grid(alpha=0.3)
        fig.tight_layout()
        fig.savefig(out / "pharma_moat.png", dpi=150)
        plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--job", type=str, default=None)
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--report", action="store_true")
    ap.add_argument("--out", type=Path, default=OUT_DEFAULT)
    args = ap.parse_args()
    if args.report:
        report(args.out)
    elif args.job:
        run_job(args.job, quick=args.quick, out=args.out)
    else:
        for j in all_jobs(quick=args.quick):
            run_job(j, quick=args.quick, out=args.out)
        report(args.out)


if __name__ == "__main__":
    main()
