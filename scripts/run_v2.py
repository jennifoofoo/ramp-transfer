"""v2 experiment: clean controls, strong baselines, gated TabICL, concrete families.

Run one job per process (parallel on a big machine), then --report to merge, plot and decide.
Jobs: synth:<rho> or concrete:<family>. Finished jobs are skipped.
"""

import argparse
from pathlib import Path

import pandas as pd

from ramp_transfer import concrete, synth
from ramp_transfer.experiment import Config, decide, learning_curve, split_target
from ramp_transfer.plots import coverage
from ramp_transfer.plots import learning_curve as plot_curve

OUT = Path(__file__).resolve().parents[1] / "results" / "v2"
SYNTH_JOBS = [f"synth:{r}" for r in Config().rhos]
CONCRETE_JOBS = [f"concrete:{f}" for f in concrete.FAMILIES]
CORE = ["tabicl_target", "tabicl_transfer", "tabicl_gated", "delta_gp", "gp_pooled", "gp_target"]


def run_job(job: str, cfg: Config) -> pd.DataFrame:
    kind, arg = job.split(":")
    if kind == "synth":
        fam = synth.make_family(float(arg), seed=cfg.seed)
        test_idx, _ = split_target(fam.target, cfg.n_test, cfg.seed)
        rows = learning_curve(fam.source, fam.target, synth.FEATURES, cfg, {"rho": float(arg)}, test_idx)
    else:
        src, tgt = concrete.split_family(concrete.load_concrete(), arg)
        test_idx, _ = split_target(tgt, 100, cfg.seed)
        rows = learning_curve(src, tgt, concrete.FEATURES, cfg, {"target": arg}, test_idx)
    return pd.DataFrame(rows)


def report() -> None:
    synth_df = pd.concat(pd.read_csv(OUT / f"{j.replace(':', '_')}.csv") for j in SYNTH_JOBS)
    conc_df = pd.concat(pd.read_csv(OUT / f"{j.replace(':', '_')}.csv") for j in CONCRETE_JOBS)
    plot_curve(synth_df, OUT / "synth_curve.png", methods=CORE)
    plot_curve(conc_df, OUT / "concrete_curve.png", panel="target", methods=CORE)
    coverage(synth_df, OUT / "synth_coverage.png")
    for name, df, keys in [("synth", synth_df, ("rho", "n")), ("concrete", conc_df, ("target", "n"))]:
        table = decide(df, keys)
        table.to_csv(OUT / f"decision_{name}.csv")
        print(f"== {name}\n{table.to_string()}")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--job", help="e.g. synth:0.0 or concrete:slag")
    p.add_argument("--report", action="store_true")
    p.add_argument("--reps", type=int, default=20)
    p.add_argument("--conformal-reps", type=int, default=5)
    args = p.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    if args.report:
        report()
        return
    path = OUT / f"{args.job.replace(':', '_')}.csv"
    if path.exists():
        print(f"{args.job} already done")
        return
    cfg = Config(reps=args.reps, conformal_reps=args.conformal_reps)
    run_job(args.job, cfg).to_csv(path, index=False)
    print("DONE", args.job)


if __name__ == "__main__":
    main()
