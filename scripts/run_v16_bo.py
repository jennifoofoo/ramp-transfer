"""v16: Bayesian Optimization with TabICL quantiles vs. Gaussian Process vs. CatBoost vs. Random."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from ramp_transfer.bo import load_bo_benchmarks, run_pool_bo
from ramp_transfer.concrete import FAMILIES as CONCRETE_FAMILIES
from ramp_transfer.concrete import FEATURES as CONCRETE_FEATURES
from ramp_transfer.concrete import load_concrete, split_family

RESULTS_DIR = Path("results/v16")


def _df_md(df: pd.DataFrame) -> str:
    cols = [str(c) for c in df.columns]
    lines = ["| " + " | ".join(cols) + " |", "| " + " | ".join(["---"] * len(cols)) + " |"]
    for row in df.itertuples(index=False):
        vals = [f"{v:.4f}" if isinstance(v, (float, np.floating)) else str(v) for v in row]
        lines.append("| " + " | ".join(vals) + " |")
    return "\n".join(lines)


def run_exp1_scratch(seeds: list[int], n_init: int, n_steps: int) -> pd.DataFrame:
    benches = load_bo_benchmarks()
    methods = ["random", "catboost_ei", "gp_ei", "tabicl_ei"]
    all_rows: list[dict] = []

    for bname, (df, feats, label) in benches.items():
        x = df[feats].to_numpy(float)
        y = df["y"].to_numpy(float)
        for m in methods:
            for s in seeds:
                rows = run_pool_bo(x, y, method=m, n_init=n_init, n_steps=n_steps, seed=s)
                for r in rows:
                    r["benchmark"] = bname
                    r["label"] = label
                all_rows.extend(rows)
            print(f"[Exp1] {bname:10s} | {m:12s} done ({len(seeds)} seeds)", flush=True)

    return pd.DataFrame(all_rows)


def run_exp2_transfer(seeds: list[int], n_init: int, n_steps: int) -> pd.DataFrame:
    conc = load_concrete()
    all_rows: list[dict] = []

    for fam in CONCRETE_FAMILIES:
        src_df, tgt_df = split_family(conc, fam)
        x_src = src_df[CONCRETE_FEATURES].to_numpy(float)
        y_src = src_df["y"].to_numpy(float)
        x_tgt = tgt_df[CONCRETE_FEATURES].to_numpy(float)
        y_tgt = tgt_df["y"].to_numpy(float)

        # Subsample source slightly if needed for fast CPU TabICL context (all ~770 rows fit easily!)
        configs = [
            ("random", "random", False),
            ("gp_ei", "gp_ei", False),
            ("tabicl_ei", "tabicl_ei", False),
            ("catboost_transfer_ei", "catboost_ei", True),
            ("tabicl_transfer_ei", "tabicl_ei", True),
        ]
        for tag, base_m, use_src in configs:
            for s in seeds:
                rows = run_pool_bo(
                    x_tgt,
                    y_tgt,
                    method=base_m,
                    n_init=n_init,
                    n_steps=n_steps,
                    seed=s,
                    x_source=x_src if use_src else None,
                    y_source=y_src if use_src else None,
                )
                for r in rows:
                    r["method"] = tag
                    r["family"] = fam
                all_rows.extend(rows)
        print(f"[Exp2] concrete family={fam:14s} done ({len(seeds)} seeds)", flush=True)

    return pd.DataFrame(all_rows)


def _make_plots(exp1: pd.DataFrame, exp2: pd.DataFrame) -> None:
    colors = {
        "random": "#8c8c8c",
        "catboost_ei": "#0f766e",
        "catboost_transfer_ei": "#0f766e",
        "gp_ei": "#c2357d",
        "tabicl_ei": "#1d4ed8",
        "tabicl_transfer_ei": "#1d4ed8",
    }
    labels = {
        "random": "Random",
        "catboost_ei": "CatBoost EI",
        "catboost_transfer_ei": "CatBoost Transfer EI",
        "gp_ei": "Gaussian Process EI",
        "tabicl_ei": "TabICL Quantile EI",
        "tabicl_transfer_ei": "TabICL Transfer EI",
    }

    benches = ["concrete", "yacht", "airfoil"]
    fig, axes = plt.subplots(1, 4, figsize=(16, 4.0), dpi=160)

    for ax, b in zip(axes[:3], benches, strict=True):
        sub = exp1[exp1["benchmark"] == b]
        for m in ["random", "catboost_ei", "gp_ei", "tabicl_ei"]:
            g = sub[sub["method"] == m].groupby("n_obs")["norm_regret"].agg(["mean", "sem"]).reset_index()
            lw = 2.4 if m == "tabicl_ei" else 1.7
            ax.plot(g["n_obs"], g["mean"], label=labels[m], color=colors[m], linewidth=lw)
            ax.fill_between(g["n_obs"], g["mean"] - g["sem"], g["mean"] + g["sem"], color=colors[m], alpha=0.12)
        ax.set_title(sub["label"].iloc[0], fontsize=10, fontweight="bold")
        ax.set_xlabel("Observed trials (n)")
        if b == "concrete":
            ax.set_ylabel("Normalized simple regret (↓ better)")
        ax.grid(alpha=0.25)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    ax = axes[3]
    for m, ls in [
        ("random", ":"),
        ("gp_ei", "--"),
        ("tabicl_ei", "--"),
        ("catboost_transfer_ei", "-"),
        ("tabicl_transfer_ei", "-"),
    ]:
        g = exp2[exp2["method"] == m].groupby("n_obs")["norm_regret"].agg(["mean", "sem"]).reset_index()
        lw = 2.5 if m == "tabicl_transfer_ei" else 1.6
        ax.plot(g["n_obs"], g["mean"], label=labels[m], color=colors[m], linestyle=ls, linewidth=lw)
        ax.fill_between(g["n_obs"], g["mean"] - g["sem"], g["mean"] + g["sem"], color=colors[m], alpha=0.1)
    ax.set_title("Concrete Transfer BO (4 families)", fontsize=10, fontweight="bold")
    ax.set_xlabel("New-family trials (n)")
    ax.grid(alpha=0.25)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(fontsize=8, frameon=False, loc="upper right")
    axes[0].legend(fontsize=8, frameon=False, loc="upper right")

    fig.tight_layout()
    fig.savefig(RESULTS_DIR / "bo_benchmark.png", bbox_inches="tight")
    plt.close(fig)


def _write_summary(exp1: pd.DataFrame, exp2: pd.DataFrame) -> None:
    # Final step & mid-step summary
    n_max1 = int(exp1["n_obs"].max())
    n_mid1 = int(sorted(exp1["n_obs"].unique())[len(exp1["n_obs"].unique()) // 2])
    t1 = (
        exp1[exp1["n_obs"].isin([n_mid1, n_max1])]
        .groupby(["benchmark", "n_obs", "method"])["norm_regret"]
        .mean()
        .unstack("method")
        .reset_index()
    )

    n_max2 = int(exp2["n_obs"].max())
    t2 = (
        exp2[exp2["n_obs"].isin([5, 10, n_max2])]
        .groupby(["n_obs", "method"])["norm_regret"]
        .mean()
        .unstack("method")
        .reset_index()
    )

    md = [
        "# v16 — Bayesian Optimization: TabICL Quantile EI vs. Gaussian Process vs. CatBoost",
        "",
        "Metric: **Normalized Simple Regret** `(y_opt - best_y) / (y_opt - y_min)` — "
        "**lower is better** (0.000 = global optimum found).",
        "",
        "## Experiment 1: From-Scratch BO on 3 Engineering Benchmarks",
        "",
        _df_md(t1),
        "",
        "## Experiment 2: Transfer BO across 4 Concrete Binder Families",
        "",
        _df_md(t2),
        "",
    ]
    (RESULTS_DIR / "summary.md").write_text("\n".join(md))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true", help="Fast CPU run (3 seeds, 20 BO steps)")
    args = ap.parse_args()

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    seeds = [0, 1, 2] if args.quick else [0, 1, 2, 3, 4]
    n_steps1 = 20 if args.quick else 25
    n_steps2 = 15 if args.quick else 20

    exp1 = run_exp1_scratch(seeds=seeds, n_init=5, n_steps=n_steps1)
    exp1.to_csv(RESULTS_DIR / "exp1_bo_scratch.csv", index=False)

    exp2 = run_exp2_transfer(seeds=seeds, n_init=3, n_steps=n_steps2)
    exp2.to_csv(RESULTS_DIR / "exp2_bo_transfer.csv", index=False)

    _make_plots(exp1, exp2)
    _write_summary(exp1, exp2)
    print(f"Saved v16 results to {RESULTS_DIR}", flush=True)


if __name__ == "__main__":
    main()
