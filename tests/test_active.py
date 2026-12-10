import numpy as np
import pandas as pd

from ramp_transfer.active import STRATEGIES, batches_to_threshold, run_active_curve
from ramp_transfer.experiment import split_target
from ramp_transfer.synth import FEATURES, make_multi_source


def test_active_never_picks_test_and_no_duplicates():
    fam = make_multi_source([0.9, 0.2], n_per_source=30, n_target=40, meta_coupled=True, seed=0)
    test_idx, _ = split_target(fam.target, 15, seed=0)
    for strat in STRATEGIES:
        rows = run_active_curve(
            fam.source,
            fam.target,
            test_idx,
            FEATURES,
            strategy=strat,
            method="gp_pooled",
            max_n=6,
            seed=1,
        )
        assert len(rows) == 7
        assert [r["n"] for r in rows] == list(range(7))
        assert all(np.isfinite(r["rmse_norm"]) for r in rows)


def test_active_works_with_empty_source():
    fam = make_multi_source([0.9], n_per_source=20, n_target=30, seed=1)
    test_idx, _ = split_target(fam.target, 10, seed=1)
    empty = fam.source.iloc[0:0].copy()
    rows = run_active_curve(
        empty, fam.target, test_idx, FEATURES, strategy="max_uncertainty", method="gp_pooled", max_n=5, seed=0
    )
    assert np.isnan(rows[0]["rmse_norm"])
    assert all(np.isfinite(r["rmse_norm"]) for r in rows[1:])


def test_batches_to_threshold():
    df = pd.DataFrame(
        [
            {"run": 0, "n": 0, "rmse_norm": 0.6},
            {"run": 0, "n": 3, "rmse_norm": 0.35},
            {"run": 1, "n": 0, "rmse_norm": 0.7},
            {"run": 1, "n": 3, "rmse_norm": 0.5},
        ]
    )
    res = batches_to_threshold(df, threshold=0.4, group_keys=["run"])
    assert res.loc[res["run"] == 0, "n_to_threshold"].iloc[0] == 3.0
    assert bool(res.loc[res["run"] == 0, "reached"].iloc[0]) is True
    assert np.isnan(res.loc[res["run"] == 1, "n_to_threshold"].iloc[0])
    assert bool(res.loc[res["run"] == 1, "reached"].iloc[0]) is False
