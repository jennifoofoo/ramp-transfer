"""Tests for v5 components: Pharma loader, cross-domain abstention, adaptive context, weighted CatBoost, conformal."""

import numpy as np
import pytest

from ramp_transfer.conformal import cv_plus, interval_metrics
from ramp_transfer.models import fit_predict
from ramp_transfer.neighbors import (
    adaptive_context,
    make_foreign_distractors,
    rank_neighbors,
    select_neighbors,
    source_distance_quantile,
)
from ramp_transfer.pharma import DIR as PHARMA_DIR
from ramp_transfer.pharma import FEATURES as PHARMA_FEATURES
from ramp_transfer.pharma import grouped_test_idx, load_pharma, split_family, target_families
from ramp_transfer.synth import SHARED as SYNTH_FEATURES
from ramp_transfer.synth import make_multi_source


def test_pharma_loader_and_lot_split():
    if not (PHARMA_DIR / "Laboratory.csv").exists():
        pytest.skip("Pharma dataset not downloaded locally")
    df = load_pharma()
    assert df.columns.is_unique
    fams = target_families(df)
    assert len(fams) >= 6
    src, tgt = split_family(df, fams[0])
    assert fams[0] not in set(src["family"])
    te_idx = grouped_test_idx(tgt, seed=0)
    tr_idx = np.setdiff1d(np.arange(len(tgt)), te_idx)
    assert len(set(tgt.iloc[te_idx]["api_lot"]) & set(tgt.iloc[tr_idx]["api_lot"])) == 0


def test_foreign_distractors_trigger_abstention():
    fam = make_multi_source([0.9, 0.7, 0.4, 0.1, -0.2, -0.5], n_per_source=40, meta_coupled=True, seed=0)
    feats = list(SYNTH_FEATURES)
    foreign = make_foreign_distractors(fam.source, feats, n_groups=4, shift_sd=5.0, seed=1)
    # Calibrate threshold on clean in-domain source, then evaluate against foreign-only pool
    thr = source_distance_quantile(fam.source, feats, metric="mmd", q=0.75)
    ranking = rank_neighbors(foreign, fam.target.iloc[:20], feats, metric="mmd")
    picked = select_neighbors(foreign, ranking, k=3, max_dist=thr)
    assert len(picked) == 0


def test_adaptive_context_switches_at_n3():
    fam = make_multi_source([0.9, 0.7, 0.4, 0.1, -0.2, -0.5], n_per_source=30, meta_coupled=True, seed=1)
    feats = list(SYNTH_FEATURES)
    ranking = rank_neighbors(fam.source, fam.target.iloc[:20], feats, metric="mmd")
    cold = adaptive_context(fam.source, ranking, n_target=1, k_cold=2, switch_n=3)
    warm = adaptive_context(fam.source, ranking, n_target=3, k_cold=2, switch_n=3)
    assert cold["process"].nunique() == 2
    assert warm["process"].nunique() == 6


def test_catboost_weighted_runs_and_no_nan():
    fam = make_multi_source([0.9, 0.5, 0.1, -0.3], n_per_source=30, meta_coupled=True, seed=2)
    feats = list(SYNTH_FEATURES)
    mu, _, _ = fit_predict("catboost_weighted", fam.source, fam.target.iloc[:3], fam.target.iloc[3:20], feats)
    assert mu.shape == (17,)
    assert np.all(np.isfinite(mu))


def test_cv_plus_intervals_no_test_leakage():
    fam = make_multi_source([0.9, 0.5, 0.1], n_per_source=25, meta_coupled=True, seed=3)
    feats = list(SYNTH_FEATURES)
    tr = fam.target.iloc[:10].copy()
    te = fam.target.iloc[10:30].copy()
    te_seen = []

    def mean_fn(fit_df, pred_df):
        te_seen.append(set(fit_df.index) & set(te.index))
        return fit_predict("gbm_pooled", fam.source, fit_df, pred_df, feats)[0]

    lo, hi = cv_plus(mean_fn, tr, te, alpha=0.2, k=5, seed=0)
    assert all(len(s) == 0 for s in te_seen)
    cov, width = interval_metrics(te["y"].to_numpy(float), lo, hi, scale=float(te["y"].std()))
    assert 0.0 <= cov <= 1.0
    assert width > 0.0


def test_pharma_features_exclude_release_tests():
    for forbidden in ("dissolution_av", "dissolution_min", "resodual_solvent", "impurities_total", "impurity_o"):
        assert forbidden not in PHARMA_FEATURES
