"""Real-data check: low-loading electrodes as prior knowledge for the new high-loading product."""

from pathlib import Path

from ramp_transfer.experiment import Config, learning_curve
from ramp_transfer.real import FEATURES, load_calendering, split_by_loading

OUT = Path(__file__).resolve().parents[1] / "results"


def main() -> None:
    import pandas as pd

    df = load_calendering()
    print(df[["electrode_id", "roll_temp", "target_density", "cal_density", "y"]].to_string())
    source, target = split_by_loading(df)
    cfg = Config(n_list=[1, 2, 3, 5], reps=30, conformal_reps=0)
    res = pd.DataFrame(learning_curve(source, target, FEATURES, cfg, {"data": "nmc622_L_to_H"}))
    res.to_csv(OUT / "real_results.csv", index=False)
    print(res.groupby(["method", "n"])["rmse_norm"].median().unstack().round(2).to_string())


if __name__ == "__main__":
    main()
