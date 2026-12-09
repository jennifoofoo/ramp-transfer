import numpy as np
import pandas as pd

from ramp_transfer.stats import paired_ratio_ci


def _frame(effect: float) -> pd.DataFrame:
    rng = np.random.default_rng(0)
    rows = []
    for split in range(5):
        for rep in range(10):
            base = 1 + rng.normal(0, 0.05)
            rows.append(dict(target="a", n=3, split=split, rep=rep, method="rival", rmse_norm=base))
            rows.append(dict(target="a", n=3, split=split, rep=rep, method="ours", rmse_norm=base * effect))
    return pd.DataFrame(rows)


def test_ci_excludes_one_for_clear_win_and_covers_one_for_no_effect():
    win = paired_ratio_ci(_frame(0.7), "ours", ["rival"], n_boot=300).iloc[0]
    assert win.ci_hi < 1 and abs(win.ratio - 0.7) < 0.01
    tie = paired_ratio_ci(_frame(1.0), "ours", ["rival"], n_boot=300).iloc[0]
    assert tie.ci_lo <= 1 <= tie.ci_hi
