"""Run the synthetic transfer experiment and write plots + raw results.

Each rho is saved to results/partial/ as soon as it finishes; reruns skip finished rhos.
"""

import argparse
from pathlib import Path

import pandas as pd

from ramp_transfer.experiment import Config, decide, run
from ramp_transfer.plots import coverage, learning_curve

OUT = Path(__file__).resolve().parents[1] / "results"


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--reps", type=int, default=30)
    p.add_argument("--conformal-reps", type=int, default=10)
    p.add_argument("--quick", action="store_true", help="tiny run for a smoke check")
    args = p.parse_args()

    cfg = Config(reps=args.reps, conformal_reps=args.conformal_reps)
    if args.quick:
        cfg = Config(rhos=[0.9, 0.0], n_list=[3, 10], reps=2, conformal_reps=1)

    part_dir = OUT / ("partial_quick" if args.quick else "partial")
    part_dir.mkdir(parents=True, exist_ok=True)
    for rho in cfg.rhos:
        path = part_dir / f"rho_{rho}.csv"
        if path.exists():
            print(f"rho={rho} already done, skipping", flush=True)
            continue
        run(Config(**{**cfg.__dict__, "rhos": [rho]})).to_csv(path, index=False)

    df = pd.concat(pd.read_csv(part_dir / f"rho_{r}.csv") for r in cfg.rhos)
    df.to_csv(OUT / "synth_results.csv", index=False)
    learning_curve(df, OUT / "learning_curve.png")
    coverage(df, OUT / "coverage.png")
    table = decide(df)
    table.to_csv(OUT / "decision.csv")
    print(table.to_string())


if __name__ == "__main__":
    main()
