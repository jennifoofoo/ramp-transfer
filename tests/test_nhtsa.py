import numpy as np
import pandas as pd

from ramp_transfer import nhtsa as nh


def _c(rows):
    return pd.DataFrame(rows, columns=["make", "model", "year", "cgroup", "ldate"]).assign(
        ldate=lambda d: pd.to_datetime(d["ldate"]))


def test_label_is_early_warning_only():
    c = _c([("A", "X", 2018, "ENGINE", "2018-01-01"),   # recall 100 days later -> 1
            ("A", "X", 2018, "ENGINE", "2018-06-01"),   # recall already filed -> -1
            ("A", "X", 2018, "AIR", "2018-01-01"),      # other component -> 0
            ("A", "X", 2017, "ENGINE", "2016-01-01")])  # recall for 2017 > 365 days later -> 0
    r = pd.DataFrame(dict(make=["A", "A"], model=["X", "X"], year=[2018, 2017], cgroup=["ENGINE", "ENGINE"],
                          rcdate=pd.to_datetime(["2018-04-11", "2018-01-01"])))
    assert nh.label(c, r).tolist() == [1, -1, 0, 0]


def test_past_counts_use_only_earlier_days():
    c = _c([("A", "X", 2018, "E", d) for d in ["2018-01-01", "2018-01-01", "2018-01-10", "2018-06-01"]])
    assert nh._past_counts(c, ["make", "model", "year", "cgroup"], 90).tolist() == [0, 0, 2, 0]


def test_split_context_labels_known_before_test():
    rng = np.random.default_rng(0)
    n = 3000
    df = pd.DataFrame(dict(make=rng.choice(["A", "B"], n), model=rng.choice(["X", "Y"], n),
                           year=rng.choice([2016, 2017, 2018], n), cgroup="E",
                           ldate=pd.Timestamp("2014-01-01") + pd.to_timedelta(rng.integers(0, 2500, n), "D"),
                           y_recall=rng.integers(0, 2, n)))
    df = df[df["ldate"].dt.year >= df["year"] - 1].sort_values("ldate")
    for mode in ["family", "no_family"]:
        ctx, te = nh.cold_start_split(df, ("A", "X", 2018), mode, 500, 100, 200)
        assert (ctx["ldate"] + nh.HORIZON < te["ldate"].min()).all()
        assert not ((ctx["make"] == "A") & (ctx["model"] == "X") & (ctx["year"] == 2018)).any()
        line = ((ctx["make"] == "A") & (ctx["model"] == "X")).sum()
        assert (line > 0) == (mode == "family")
