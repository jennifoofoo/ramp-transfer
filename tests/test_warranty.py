"""Leakage guards for the sp2020 cold-start setup (v8)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from ramp_transfer import warranty as w
from ramp_transfer.conformal import cqr, selective_threshold
from ramp_transfer.stats import clopper_pearson


def _events(n_cases: int = 60, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    rows = []
    for i in range(n_cases):
        t = pd.Timestamp("2018-01-02 09:00") + pd.Timedelta(days=int(i * 2))
        dev, sp = ["AB1", "AB2", "AB3"][i % 3], ["E", "L"][i % 2]
        recv = t + pd.Timedelta(days=int(rng.integers(1, 5)), hours=3)
        done = recv + pd.Timedelta(days=int(rng.integers(1, 20)))
        ev = [("Creation", t), ("NoteHotline", t + pd.Timedelta(minutes=5)), ("DeviceReceived", recv),
              ("Completed", done), ("InDelivery", done.normalize())]
        if i % 4 == 0:
            ev.append(("StockEntry", recv.normalize()))  # date-only stamp before DeviceReceived
        rows += [(f"Case{i}", a, ts.strftime("%Y-%m-%d %H:%M:%S.0000000"), int(i % 5 == 0), dev, sp) for a, ts in ev]
    df = pd.DataFrame(rows, columns=["CASE_ID", "ACTIVITY", "TIMESTAMP", "REPAIR_IN_TIME_5D", "DEVICETYPE",
                                     "SERVICEPOINT"])
    df["TIMESTAMP"] = pd.to_datetime(df["TIMESTAMP"].str[:19])
    return df


def test_features_ignore_outcome_activities():
    ev = _events()
    base = w.build_cases(ev)
    noisy = pd.concat([ev, ev[ev["ACTIVITY"] == "DeviceReceived"].assign(
        ACTIVITY="Approved", TIMESTAMP=lambda d: d["TIMESTAMP"] - pd.Timedelta(hours=1))])
    other = w.build_cases(noisy.sort_values(["CASE_ID", "TIMESTAMP"]))
    cols = [c for c in w.BASE_FEATURES if not c.startswith("open")]
    pd.testing.assert_frame_equal(base[cols], other.loc[base.index, cols])
    assert base.loc["Case0", "y_needs_part"] == 1 and base.loc["Case1", "y_needs_part"] == 0


@pytest.mark.parametrize("n", [0, 3, 6])
def test_cold_start_split_is_strictly_temporal(n):
    cases = w.build_cases(_events(90))
    kw = dict(max_ctx=1000, max_test=1000, test_start=pd.Timestamp("2018-01-01"), horizon_days=10)
    src, tr, te = w.cold_start_split(cases, "AB1", n, n_max=6, **kw)
    t_pred = te["t0"].min()
    assert (src["device"] != "AB1").all()
    assert (src["t0"] < t_pred - pd.Timedelta(days=10)).all()  # censoring embargo
    assert (src["done"] < t_pred).all() and (tr["done"] < t_pred).all()
    assert len(tr) == n and set(tr.index).isdisjoint(te.index)
    first = cases[cases["device"] == "AB1"].sort_values("t0").iloc[:n]
    assert list(tr.index) == list(first.index)  # first n claims in time order, not random
    _, _, te6 = w.cold_start_split(cases, "AB1", 6, n_max=6, **kw)
    assert list(te.index) == list(te6.index)  # same test set for every n


def test_selective_threshold_bounds_error():
    rng = np.random.default_rng(0)
    conf = rng.uniform(0.5, 1, 3000)
    ok = rng.random(3000) < conf
    cut = selective_threshold(conf, ok, max_err=0.05)
    acc = conf >= cut
    assert acc.any() and clopper_pearson(int((~ok[acc]).sum()), int(acc.sum()))[1] <= 0.05


def test_cqr_reaches_nominal_coverage():
    rng = np.random.default_rng(1)
    y_cal, y_te = rng.normal(size=2000), rng.normal(size=2000)
    lo, hi = cqr(np.full(2000, -0.2), np.full(2000, 0.2), y_cal, np.full(2000, -0.2), np.full(2000, 0.2), 0.2)
    assert 0.77 < np.mean((y_te >= lo) & (y_te <= hi)) < 0.83


def test_real_split_if_present():
    if not w.PATH.exists():
        pytest.skip("sp2020 raw data not present")
    cases = w.load_cases()
    assert set(w.CLS_TARGETS) <= set(cases.columns)
    for dev in w.eligible_devices(cases, 300)[:3] + w.late_launches(cases)[:1]:
        src, tr, te = w.cold_start_split(cases, dev, 10, 30, 3000, 500)
        assert (src["done"] < te["t0"].min()).all() and (tr["done"] < te["t0"].min()).all()


def test_online_selective_tracks_error_under_drift():
    from ramp_transfer.conformal import online_selective, selective_threshold

    rng = np.random.default_rng(0)
    n = 6000
    conf = rng.uniform(0.5, 1.0, n)
    shift = np.arange(n) >= n // 3
    p_err = np.where(shift, 1.6 * (1 - conf), 0.5 * (1 - conf))
    correct = rng.uniform(size=n) > p_err
    cal = slice(0, 1000)
    thr0 = selective_threshold(conf[cal], correct[cal], 0.05)
    t = np.arange(n, dtype=float)
    auto, _ = online_selective(conf, correct, t, t + 50, thr0, alpha=0.05, gamma=0.02)
    late = shift & (np.arange(n) >= n // 2)
    static_err = (~correct[late & (conf >= thr0)]).mean()
    online_err = (~correct[late & auto]).mean()
    assert static_err > 0.07 and online_err < 0.05 and auto[late].mean() > 0.01
