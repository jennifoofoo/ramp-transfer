import importlib.util

import numpy as np
import pandas as pd
import pytest

from ramp_transfer.conformal import cv_plus
from ramp_transfer.experiment import Config, run, split_target
from ramp_transfer.synth import FEATURES, make_family


def _tabicl_cached() -> bool:
    if importlib.util.find_spec("huggingface_hub") is None:
        return False
    from huggingface_hub import try_to_load_from_cache

    hit = try_to_load_from_cache("jingang/TabICL", "tabicl-regressor-v2-20260212.ckpt")
    return isinstance(hit, str)


def test_generator_is_deterministic():
    a, b = make_family(0.6, seed=3), make_family(0.6, seed=3)
    pd.testing.assert_frame_equal(a.target, b.target)
    pd.testing.assert_frame_equal(a.source, b.source)


def _best_source_r2(rho: float, seed: int) -> tuple[float, float]:
    """R2 of the target's clean signal from a linear mix of the source signals (true functions)."""
    from sklearn.ensemble import HistGradientBoostingRegressor
    from sklearn.linear_model import LinearRegression

    fam = make_family(rho, n_per_source=600, n_target=600, noise=0.0, seed=seed)
    t = fam.target
    preds = []
    for k in sorted(fam.source["process"].unique()):
        s = fam.source[fam.source["process"] == k]
        preds.append(HistGradientBoostingRegressor().fit(s[FEATURES[:6]], s["y_clean"]).predict(t[FEATURES[:6]]))
    x = np.column_stack(preds)
    lr = LinearRegression().fit(x, t["y_clean"])
    return lr.score(x, t["y_clean"]), float(np.corrcoef(x.mean(axis=1), t["y_clean"])[0, 1])


def test_rho_controls_similarity_exactly():
    r2_hi, corr_hi = np.mean([_best_source_r2(0.9, s) for s in range(4)], axis=0)
    r2_0, corr_0 = np.mean([_best_source_r2(0.0, s) for s in range(4)], axis=0)
    _, corr_neg = np.mean([_best_source_r2(-0.6, s) for s in range(4)], axis=0)
    assert r2_hi > 0.5
    assert r2_0 < 0.15  # neighbors carry (almost) no information at rho = 0
    assert corr_neg < -0.3  # misleading neighbors


def test_cv_plus_coverage_on_iid_data():
    rng = np.random.default_rng(0)
    covs = []
    for _ in range(40):
        x = rng.normal(size=60)
        df = pd.DataFrame({"x": x, "y": 2 * x + rng.normal(size=60)})
        train, test = df.iloc[:30], df.iloc[30:]

        def mean_fn(tr, te):
            b = np.polyfit(tr["x"], tr["y"], 1)
            return np.polyval(b, te["x"])

        lo, hi = cv_plus(mean_fn, train, test, alpha=0.2)
        covs.append(np.mean((test["y"] >= lo) & (test["y"] <= hi)))
    assert 0.74 <= np.mean(covs) <= 0.9


def test_no_leak_between_test_and_train_pool():
    fam = make_family(0.6)
    test_idx, pool_idx = split_target(fam.target, 60, seed=0)
    assert set(test_idx).isdisjoint(pool_idx)
    assert len(test_idx) + len(pool_idx) == len(fam.target)


def _smoke(methods):
    cfg = Config(rhos=[0.9], n_list=[3, 5], reps=2, conformal_reps=1, methods=methods)
    df = run(cfg, verbose=False)
    assert len(df) == 2 * 2 * len(methods)
    assert df["rmse_norm"].notna().all()
    assert df.loc[df["n"] == 5, "cov_conformal"].notna().any()


def test_runner_smoke_classic_methods():
    _smoke(["gbm_target", "gp_target", "gbm_pooled", "delta_gp", "gp_pooled"])


@pytest.mark.skipif(not _tabicl_cached(), reason="TabICL weights not downloaded")
def test_runner_smoke_tabicl():
    _smoke(["tabicl_target", "tabicl_transfer", "tabicl_gated"])


def test_transfer_methods_work_with_zero_target_batches():
    cfg = Config(
        rhos=[0.9], n_list=[0], reps=1, conformal_reps=0, methods=["gbm_pooled", "delta_gp", "catboost_pooled"]
    )
    df = run(cfg, verbose=False)
    assert df["rmse_norm"].notna().all()


def test_runner_smoke_catboost():
    _smoke(["catboost_target", "catboost_pooled"])
