"""v4 experiments: pre-batch-1 neighbor selection + abstention, library_size curve, and first-batch selection.

Quick CPU check:  uv run python scripts/run_v4.py --quick
Full single job:  uv run python scripts/run_v4.py --job neighbors:steelbench:carbon_steel
Report + plots:   uv run python scripts/run_v4.py --report
"""

import argparse
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from ramp_transfer import steelbench, synth
from ramp_transfer.active import STRATEGIES, batches_to_threshold, run_active_curve
from ramp_transfer.experiment import _sample_train_idx, split_target
from ramp_transfer.models import fit_predict
from ramp_transfer.neighbors import oracle_ranking, rank_neighbors, select_neighbors, source_distance_quantile

OUT = Path(__file__).resolve().parents[1] / "results" / "v4"
SYNTH_RHOS = [0.95, 0.85, 0.6, 0.3, 0.0, -0.3, -0.6, -0.8]


def _eval_rmse(
    method: str, source: pd.DataFrame, train: pd.DataFrame, test: pd.DataFrame, features: list[str]
) -> tuple[float, float]:
    y_te = test["y"].to_numpy(float)
    y_sd = float(y_te.std()) or 1.0
    mu = fit_predict(method, source, train, test, features)[0]
    if np.isnan(mu).all():
        return np.nan, np.nan
    raw = float(np.sqrt(np.mean((mu - y_te) ** 2)))
    return raw, raw / y_sd


def run_neighbors_steelbench(family: str, quick: bool = False, out: Path = OUT) -> Path:
    path = out / f"neighbors_steel_{family}.csv"
    if path.exists():
        return path
    df = steelbench.load_steelbench()
    src, tgt = steelbench.split_family(df, family)
    splits = range(1 if quick else 3)
    reps = 2 if quick else 5
    n_list = [0, 3] if quick else [0, 1, 3, 5]
    k_list = [1, 3] if quick else [1, 2, 3, 5]
    max_dist = source_distance_quantile(src, steelbench.FEATURES, metric="mmd", q=0.5)
    rows, t0 = [], time.time()

    for split in splits:
        test_idx = steelbench.grouped_test_idx(tgt, frac=0.3, seed=split)
        pool_idx = np.setdiff1d(np.arange(len(tgt)), test_idx)
        pool_x = tgt.iloc[pool_idx].drop(columns=["y"])  # never use test rows or target labels
        test = tgt.iloc[test_idx].reset_index(drop=True)
        rank_mmd = rank_neighbors(src, pool_x, steelbench.FEATURES, metric="mmd")
        rank_cent = rank_neighbors(src, pool_x, steelbench.FEATURES, metric="centroid")
        rank_meta = rank_neighbors(
            src, pool_x, steelbench.FEATURES, metric="meta_hybrid", meta_cols=steelbench.META_COLS
        )
        # Oracle upper bound computed at n=0 on TabICL (upper bound only, never used for selection)
        rank_orc = oracle_ranking(src, tgt.iloc[0:0], test, steelbench.FEATURES, method="tabicl_transfer")
        all_groups = sorted(src["process"].unique())
        min_d = rank_mmd[0][1]

        for n in n_list:
            for rep in range(reps):
                rng = np.random.default_rng(split * 10_000 + n * 100 + rep)
                tr_idx = _sample_train_idx(tgt, pool_idx, n, rng, "grade_id")
                assert set(tr_idx).isdisjoint(test_idx)
                train = tgt.iloc[tr_idx].reset_index(drop=True)

                variants: list[tuple[str, int, pd.DataFrame, list[str]]] = [
                    ("none", 0, src.iloc[0:0], ["tabicl_transfer", "catboost_pooled", "gp_pooled"]),
                    ("all", len(all_groups), src, ["tabicl_transfer", "catboost_pooled", "gp_pooled"]),
                ]
                for k in k_list:
                    r_pick = rng.choice(all_groups, size=min(k, len(all_groups)), replace=False)
                    models_k = ["tabicl_transfer", "catboost_pooled", "gp_pooled"] if k == 3 else ["tabicl_transfer"]
                    variants.extend(
                        [
                            ("topk_mmd", k, select_neighbors(src, rank_mmd, k), models_k),
                            ("topk_centroid", k, select_neighbors(src, rank_cent, k), ["tabicl_transfer"]),
                            ("topk_meta", k, select_neighbors(src, rank_meta, k), ["tabicl_transfer"]),
                            (
                                "topk_abstain",
                                k,
                                select_neighbors(src, rank_mmd, k, max_dist=max_dist),
                                ["tabicl_transfer"],
                            ),
                            (
                                "random_k",
                                k,
                                src[src["process"].isin(r_pick)].reset_index(drop=True),
                                ["tabicl_transfer"],
                            ),
                            ("oracle_k", k, select_neighbors(src, rank_orc, k), ["tabicl_transfer"]),
                        ]
                    )
                for variant, k, sub_src, methods in variants:
                    for m in methods:
                        raw, norm = _eval_rmse(m, sub_src, train, test, steelbench.FEATURES)
                        rows.append(
                            dict(
                                dataset="steelbench",
                                target=family,
                                split=split,
                                rep=rep,
                                n=n,
                                variant=variant,
                                k=k,
                                method=m,
                                n_ctx_groups=int(sub_src["process"].nunique()),
                                min_mmd=min_d,
                                abstain_thr=max_dist,
                                rmse_raw=raw,
                                rmse_norm=norm,
                            )
                        )
    out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(path, index=False)
    print(f"neighbors steelbench {family} done ({time.time() - t0:.0f}s)", flush=True)
    return path


def run_neighbors_synth(coupled: bool, quick: bool = False, out: Path = OUT) -> Path:
    tag = "coupled" if coupled else "uncoupled"
    path = out / f"neighbors_synth_{tag}.csv"
    if path.exists():
        return path
    seeds = range(2 if quick else 5)
    reps = 2 if quick else 5
    n_list = [0, 3] if quick else [0, 1, 3, 5]
    k_list = [1, 3] if quick else [1, 2, 3, 5]
    rows, t0 = [], time.time()

    for seed in seeds:
        fam = synth.make_multi_source(SYNTH_RHOS, n_per_source=80, n_target=120, meta_coupled=coupled, seed=seed)
        src, tgt = fam.source, fam.target
        test_idx, pool_idx = split_target(tgt, 50, seed=seed)
        pool_x = tgt.iloc[pool_idx].drop(columns=["y"])
        test = tgt.iloc[test_idx].reset_index(drop=True)
        rank_mmd = rank_neighbors(src, pool_x, synth.FEATURES, metric="mmd")
        rank_cent = rank_neighbors(src, pool_x, synth.FEATURES, metric="centroid")
        rank_orc = oracle_ranking(src, tgt.iloc[0:0], test, synth.FEATURES, method="tabicl_transfer")
        max_dist = source_distance_quantile(src, synth.FEATURES, metric="mmd", q=0.45)
        all_groups = sorted(src["process"].unique())

        for n in n_list:
            for rep in range(reps):
                rng = np.random.default_rng(seed * 10_000 + n * 100 + rep)
                tr_idx = rng.choice(pool_idx, n, replace=False) if n > 0 else np.array([], dtype=int)
                train = tgt.iloc[tr_idx].reset_index(drop=True)
                variants = [
                    ("none", 0, src.iloc[0:0]),
                    ("all", len(all_groups), src),
                ]
                for k in k_list:
                    r_pick = rng.choice(all_groups, size=k, replace=False)
                    variants.extend(
                        [
                            ("topk_mmd", k, select_neighbors(src, rank_mmd, k)),
                            ("topk_centroid", k, select_neighbors(src, rank_cent, k)),
                            ("topk_abstain", k, select_neighbors(src, rank_mmd, k, max_dist=max_dist)),
                            ("random_k", k, src[src["process"].isin(r_pick)].reset_index(drop=True)),
                            ("oracle_k", k, select_neighbors(src, rank_orc, k)),
                        ]
                    )
                for variant, k, sub_src in variants:
                    raw, norm = _eval_rmse("tabicl_transfer", sub_src, train, test, synth.FEATURES)
                    rows.append(
                        dict(
                            dataset=f"synth_{tag}",
                            target=f"seed_{seed}",
                            split=seed,
                            rep=rep,
                            n=n,
                            variant=variant,
                            k=k,
                            method="tabicl_transfer",
                            top1_rho=fam.source_rhos[int(rank_mmd[0][0])],
                            rmse_raw=raw,
                            rmse_norm=norm,
                        )
                    )
    out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(path, index=False)
    print(f"neighbors synth {tag} done ({time.time() - t0:.0f}s)", flush=True)
    return path


def run_library_size_steelbench(family: str, quick: bool = False, out: Path = OUT) -> Path:
    path = out / f"library_size_steel_{family}.csv"
    if path.exists():
        return path
    df = steelbench.load_steelbench()
    src, tgt = steelbench.split_family(df, family)
    all_groups = sorted(src["process"].unique())
    m_list = [0, 1, 3, len(all_groups)] if quick else [0, 1, 2, 4, 8, len(all_groups)]
    splits = range(1 if quick else 3)
    reps = 2 if quick else 5
    n_list = [0, 3] if quick else [0, 3, 5]
    rows, t0 = [], time.time()

    for split in splits:
        test_idx = steelbench.grouped_test_idx(tgt, frac=0.3, seed=split)
        pool_idx = np.setdiff1d(np.arange(len(tgt)), test_idx)
        pool_x = tgt.iloc[pool_idx].drop(columns=["y"])
        test = tgt.iloc[test_idx].reset_index(drop=True)
        for n in n_list:
            for rep in range(reps):
                rng = np.random.default_rng(split * 20_000 + n * 100 + rep)
                tr_idx = _sample_train_idx(tgt, pool_idx, n, rng, "grade_id")
                train = tgt.iloc[tr_idx].reset_index(drop=True)
                for m_size in m_list:
                    if m_size == 0:
                        lib_src = src.iloc[0:0]
                        raw, norm = _eval_rmse("tabicl_transfer", lib_src, train, test, steelbench.FEATURES)
                        for mode in ("all_in_pool", "topk3_from_pool"):
                            rows.append(
                                dict(
                                    target=family,
                                    split=split,
                                    rep=rep,
                                    n=n,
                                    library_size=0,
                                    mode=mode,
                                    rmse_raw=raw,
                                    rmse_norm=norm,
                                )
                            )
                        continue
                    lib_groups = rng.choice(all_groups, size=min(m_size, len(all_groups)), replace=False)
                    lib_src = src[src["process"].isin(lib_groups)].reset_index(drop=True)
                    ranking = rank_neighbors(lib_src, pool_x, steelbench.FEATURES, metric="mmd")
                    top_src = select_neighbors(lib_src, ranking, k=min(3, len(lib_groups)))
                    for mode, sub_src in [("all_in_pool", lib_src), ("topk3_from_pool", top_src)]:
                        raw, norm = _eval_rmse("tabicl_transfer", sub_src, train, test, steelbench.FEATURES)
                        rows.append(
                            dict(
                                target=family,
                                split=split,
                                rep=rep,
                                n=n,
                                library_size=m_size,
                                mode=mode,
                                rmse_raw=raw,
                                rmse_norm=norm,
                            )
                        )
    out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(path, index=False)
    print(f"library_size steelbench {family} done ({time.time() - t0:.0f}s)", flush=True)
    return path


def run_active_steelbench(family: str, quick: bool = False, out: Path = OUT) -> Path:
    path = out / f"active_steel_{family}.csv"
    if path.exists():
        return path
    df = steelbench.load_steelbench()
    src, tgt = steelbench.split_family(df, family)
    splits = range(1 if quick else 3)
    reps = 1 if quick else 3
    max_n = 10 if quick else 15
    eval_ns = (0, 1, 2, 3, 5, 8, 10) if quick else (0, 1, 2, 3, 4, 5, 6, 8, 10, 12, 15)
    max_dist = source_distance_quantile(src, steelbench.FEATURES, metric="mmd", q=0.5)
    rows, t0 = [], time.time()

    for split in splits:
        test_idx = steelbench.grouped_test_idx(tgt, frac=0.3, seed=split)
        pool_idx = np.setdiff1d(np.arange(len(tgt)), test_idx)
        pool_x = tgt.iloc[pool_idx].drop(columns=["y"])
        rank_mmd = rank_neighbors(src, pool_x, steelbench.FEATURES, metric="mmd")
        ctx_map = {
            "none": src.iloc[0:0],
            "topk_abstain": select_neighbors(src, rank_mmd, k=3, max_dist=max_dist),
            "topk_mmd": select_neighbors(src, rank_mmd, k=3),
        }
        for ctx_name, ctx_src in ctx_map.items():
            for strat in STRATEGIES:
                for rep in range(reps):
                    rows += run_active_curve(
                        ctx_src,
                        tgt,
                        test_idx,
                        steelbench.FEATURES,
                        strategy=strat,
                        method="tabicl_transfer",
                        max_n=max_n,
                        eval_ns=eval_ns,
                        seed=split * 100 + rep,
                        tag=dict(target=family, split=split, rep=rep, context=ctx_name),
                    )
    out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(path, index=False)
    print(f"active steelbench {family} done ({time.time() - t0:.0f}s)", flush=True)
    return path


def all_jobs(quick: bool = False) -> list[str]:
    df = steelbench.load_steelbench()
    fams = ["carbon_steel", "stainless_austenitic"] if quick else steelbench.target_families(df)
    jobs = [f"neighbors:steelbench:{f}" for f in fams]
    jobs += ["neighbors:synth:coupled", "neighbors:synth:uncoupled"]
    jobs += [f"library_size:steelbench:{f}" for f in fams]
    jobs += [f"active:steelbench:{f}" for f in fams]
    return jobs


def run_job(job: str, quick: bool = False, out: Path = OUT) -> Path:
    exp, ds, arg = job.split(":")
    if exp == "neighbors" and ds == "steelbench":
        return run_neighbors_steelbench(arg, quick=quick, out=out)
    if exp == "neighbors" and ds == "synth":
        return run_neighbors_synth(coupled=(arg == "coupled"), quick=quick, out=out)
    if exp == "library_size" and ds == "steelbench":
        return run_library_size_steelbench(arg, quick=quick, out=out)
    if exp == "active" and ds == "steelbench":
        return run_active_steelbench(arg, quick=quick, out=out)
    raise ValueError(f"unknown job {job}")


def report(out: Path = OUT) -> None:
    # 1. SteelBench neighbors plot + summary CSV
    steel_files = sorted(out.glob("neighbors_steel_*.csv"))
    if steel_files:
        df = pd.concat((pd.read_csv(p) for p in steel_files), ignore_index=True)
        t = df[df["method"] == "tabicl_transfer"]
        summary = t.groupby(["n", "variant", "k"])["rmse_norm"].agg(["mean", "median"]).reset_index().round(3)
        summary.to_csv(out / "summary_neighbors_steelbench.csv", index=False)
        fig, axes = plt.subplots(1, 2, figsize=(11, 4), sharey=True)
        for ax, n_val in zip(axes, [0, 3], strict=False):
            sub = t[t["n"] == n_val]
            if sub.empty:
                continue
            for var, label, ls in [
                ("oracle_k", "oracle_k", "--"),
                ("topk_mmd", "topk_mmd (CRUMB)", "-"),
                ("topk_abstain", "topk_abstain", "-"),
                ("topk_centroid", "topk_centroid", ":"),
                ("random_k", "random_k", "-."),
            ]:
                g = sub[sub["variant"] == var].groupby("k")["rmse_norm"].mean()
                if not g.empty:
                    ax.plot(g.index, g.values, marker="o", linestyle=ls, label=label)
            for ref, col in [("all", "gray"), ("none", "black")]:
                rv = sub[sub["variant"] == ref]["rmse_norm"].mean()
                if np.isfinite(rv):
                    ax.axhline(rv, color=col, linestyle="--", alpha=0.7, label=ref)
            ax.set_title(f"SteelBench (n={n_val} target batches)")
            ax.set_xlabel("k neighbors")
            ax.grid(alpha=0.3)
        axes[0].set_ylabel("Normalized RMSE (mean across families)")
        axes[-1].legend(fontsize=8)
        fig.tight_layout()
        fig.savefig(out / "neighbors_steelbench.png", dpi=150)
        plt.close(fig)

    # 2. Synth coupled vs uncoupled plot
    synth_files = sorted(out.glob("neighbors_synth_*.csv"))
    if synth_files:
        sdf = pd.concat((pd.read_csv(p) for p in synth_files), ignore_index=True)
        sdf.groupby(["dataset", "n", "variant", "k"])["rmse_norm"].mean().reset_index().round(3).to_csv(
            out / "summary_neighbors_synth.csv", index=False
        )
        fig, axes = plt.subplots(1, 2, figsize=(11, 4), sharey=True)
        for ax, ds in zip(axes, ["synth_coupled", "synth_uncoupled"], strict=False):
            sub = sdf[(sdf["dataset"] == ds) & (sdf["n"] == 3)]
            if sub.empty:
                continue
            for var, ls in [("oracle_k", "--"), ("topk_mmd", "-"), ("topk_abstain", "-"), ("random_k", "-.")]:
                g = sub[sub["variant"] == var].groupby("k")["rmse_norm"].mean()
                if not g.empty:
                    ax.plot(g.index, g.values, marker="o", linestyle=ls, label=var)
            for ref, col in [("all", "gray"), ("none", "black")]:
                rv = sub[sub["variant"] == ref]["rmse_norm"].mean()
                if np.isfinite(rv):
                    ax.axhline(rv, color=col, linestyle="--", alpha=0.7, label=ref)
            ax.set_title(f"{ds} (n=3)")
            ax.set_xlabel("k neighbors")
            ax.grid(alpha=0.3)
        axes[0].set_ylabel("Normalized RMSE")
        axes[-1].legend(fontsize=8)
        fig.tight_layout()
        fig.savefig(out / "neighbors_synth.png", dpi=150)
        plt.close(fig)

    # 3. Library size curve plot
    library_size_files = sorted(out.glob("library_size_steel_*.csv"))
    if library_size_files:
        mdf = pd.concat((pd.read_csv(p) for p in library_size_files), ignore_index=True)
        mdf.groupby(["n", "mode", "library_size"])["rmse_norm"].mean().reset_index().round(3).to_csv(
            out / "summary_library_size.csv", index=False
        )
        fig, ax = plt.subplots(figsize=(7, 4))
        for n_val, marker in [(0, "o"), (3, "s"), (5, "^")]:
            for mode, ls in [("all_in_pool", "--"), ("topk3_from_pool", "-")]:
                g = mdf[(mdf["n"] == n_val) & (mdf["mode"] == mode)].groupby("library_size")["rmse_norm"].mean()
                if not g.empty:
                    ax.plot(g.index, g.values, marker=marker, linestyle=ls, label=f"n={n_val}, {mode}")
        ax.set_title("Error vs library size on SteelBench (10 target families)")
        ax.set_xlabel("Available historical families in library (M)")
        ax.set_ylabel("Normalized RMSE")
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)
        fig.tight_layout()
        fig.savefig(out / "library_size.png", dpi=150)
        plt.close(fig)

    # 4. Active learning / DoE plot + batches-to-threshold table
    act_files = sorted(out.glob("active_steel_*.csv"))
    if act_files:
        adf = pd.concat((pd.read_csv(p) for p in act_files), ignore_index=True)
        btt_rows = []
        for thr in (0.4, 0.5, 0.6):
            b = batches_to_threshold(adf, thr, ["target", "split", "rep", "context", "strategy"])
            s = (
                b.groupby(["context", "strategy"])
                .agg(
                    median_n=("n_to_threshold", "median"),
                    mean_n=("n_to_threshold", "mean"),
                    pct_reached=("reached", "mean"),
                )
                .reset_index()
            )
            s["threshold"] = thr
            btt_rows.append(s)
        pd.concat(btt_rows, ignore_index=True).round(3).to_csv(out / "summary_batches_to_threshold.csv", index=False)
        fig, axes = plt.subplots(1, 2, figsize=(11, 4), sharey=True)
        for ax, ctx in zip(axes, ["none", "topk_abstain"], strict=False):
            sub = adf[adf["context"] == ctx]
            for strat in STRATEGIES:
                g = sub[sub["strategy"] == strat].groupby("n")["rmse_norm"].mean()
                if not g.empty:
                    ax.plot(g.index, g.values, marker="o", label=strat)
            ax.set_title(f"SteelBench first batches ({ctx})")
            ax.set_xlabel("n target batches")
            ax.grid(alpha=0.3)
        axes[0].set_ylabel("Normalized RMSE")
        axes[-1].legend(fontsize=8)
        fig.tight_layout()
        fig.savefig(out / "active_batches.png", dpi=150)
        plt.close(fig)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--job", help="single job spec: <exp>:<dataset>:<arg>")
    p.add_argument("--quick", action="store_true")
    p.add_argument("--report", action="store_true")
    p.add_argument("--out", type=Path, default=OUT)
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
