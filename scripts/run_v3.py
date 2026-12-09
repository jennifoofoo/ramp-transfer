"""v3 robustness check on concrete: mixture-grouped splits, 5 test splits per family, n = 0..20,
CatBoost and TabPFN as extra rivals, paired bootstrap CIs.

Jobs are '<family>:<split>'. --methods tabpfn runs only TabPFN (needs a local licence token).
"""

import argparse
from pathlib import Path

import pandas as pd

from ramp_transfer import concrete
from ramp_transfer.experiment import Config, learning_curve
from ramp_transfer.models import METHODS
from ramp_transfer.stats import STRONG, paired_ratio_ci

OUT = Path(__file__).resolve().parents[1] / "results" / "v3"
N_SPLITS = 5
JOBS = [f"{f}:{s}" for f in concrete.FAMILIES for s in range(N_SPLITS)]
CFG = dict(n_list=[0, 1, 3, 5, 10, 20], reps=10, conformal_reps=0)


def run_job(job: str, methods: list[str], out: Path = OUT) -> Path:
    family, split = job.split(":")
    suffix = "_tabpfn" if methods == ["tabpfn_transfer"] else ""
    path = out / f"{family}_{split}{suffix}.csv"
    if path.exists():
        return path
    src, tgt = concrete.split_family(concrete.load_concrete(), family)
    test_idx = concrete.grouped_test_idx(tgt, 0.3, seed=int(split))
    cfg = Config(**CFG, methods=methods, seed=int(split))
    rows = learning_curve(src, tgt, concrete.FEATURES, cfg, {"target": family, "split": int(split)}, test_idx)
    out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(path, index=False)
    return path


def report(out: Path = OUT) -> None:
    from ramp_transfer.plots import learning_curve as plot_curve

    df = pd.concat(pd.read_csv(p) for p in sorted(out.glob("*.csv")) if not p.name.startswith("ci_"))
    df.to_csv(out / "all_runs.tsv", sep="\t", index=False)
    core = ["tabicl_transfer", "tabicl_gated", "delta_gp", "gp_pooled", "catboost_pooled", "tabpfn_transfer"]
    plot_curve(df[df["n"] > 0], out / "concrete_v3_curve.png", panel="target", methods=[*core, "tabicl_target"])
    rivals = [m for m in STRONG if m in set(df["method"])]
    for ours in ["tabicl_transfer", "tabicl_gated"]:
        ci = paired_ratio_ci(df, ours, rivals)
        ci.to_csv(out / f"ci_{ours}.csv", index=False)
        print(f"== {ours} vs best strong rival (ratio < 1 = ours better)\n{ci.to_string(index=False)}")
    target_only = ["gp_target", "tabicl_target", "catboost_target"]
    ci = paired_ratio_ci(df[df["n"] >= 1], "tabicl_transfer", target_only)
    ci.to_csv(out / "ci_vs_target_only.csv", index=False)
    print(f"== tabicl_transfer vs best target-only\n{ci.to_string(index=False)}")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--job")
    p.add_argument("--methods", default="main", choices=["main", "tabpfn"])
    p.add_argument("--report", action="store_true")
    args = p.parse_args()
    if args.report:
        report()
        return
    methods = ["tabpfn_transfer"] if args.methods == "tabpfn" else [m for m in METHODS if m != "gbm_target"]
    jobs = [args.job] if args.job else JOBS
    for j in jobs:
        print(run_job(j, methods), flush=True)


if __name__ == "__main__":
    main()
