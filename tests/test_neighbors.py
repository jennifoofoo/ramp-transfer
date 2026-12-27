import numpy as np
import pytest

from ramp_transfer import steelbench
from ramp_transfer.neighbors import oracle_ranking, rank_neighbors, select_neighbors, source_distance_quantile
from ramp_transfer.synth import FEATURES, make_multi_source


def test_ranking_does_not_use_target_labels():
    fam = make_multi_source([0.9, 0.3, -0.5], n_per_source=40, n_target=50, meta_coupled=True, seed=0)
    r1 = rank_neighbors(fam.source, fam.target.drop(columns=["y"]), FEATURES, metric="mmd")
    tgt_perm = fam.target.copy()
    tgt_perm["y"] = np.random.default_rng(7).permutation(tgt_perm["y"].to_numpy())
    r2 = rank_neighbors(fam.source, tgt_perm, FEATURES, metric="mmd")
    assert [g for g, _ in r1] == [g for g, _ in r2]
    assert np.allclose([d for _, d in r1], [d for _, d in r2])


def test_coupled_synth_ranks_closest_rho_first():
    for metric in ("centroid", "mmd"):
        hits = 0
        for seed in range(5):
            fam = make_multi_source([0.95, 0.2, -0.6], n_per_source=60, n_target=60, meta_coupled=True, seed=seed)
            top = rank_neighbors(fam.source, fam.target, FEATURES, metric=metric)[0][0]
            hits += int(top == 0)
        assert hits >= 4


def test_abstention_returns_empty_when_all_far():
    fam = make_multi_source([0.9, 0.2, -0.6], n_per_source=40, n_target=40, meta_coupled=True, seed=0)
    ranking = rank_neighbors(fam.source, fam.target, FEATURES, metric="mmd")
    empty = select_neighbors(fam.source, ranking, k=2, max_dist=0.0)
    assert len(empty) == 0
    thr = source_distance_quantile(fam.source, FEATURES, metric="mmd", q=0.5)
    assert thr > 0


def test_oracle_beats_or_matches_worst_neighbor():
    fam = make_multi_source([0.95, -0.7], n_per_source=50, n_target=60, meta_coupled=True, seed=0)
    train, test = fam.target.iloc[:5].reset_index(drop=True), fam.target.iloc[5:].reset_index(drop=True)
    orc = oracle_ranking(fam.source, train, test, FEATURES, method="catboost_pooled")
    assert orc[0][1] <= orc[-1][1]
    assert orc[0][0] == 0


@pytest.mark.skipif(not steelbench.PATH.exists(), reason="steelbench data not downloaded")
def test_steelbench_loader_and_grouped_split():
    df = steelbench.load_steelbench()
    fams = steelbench.target_families(df)
    assert len(fams) == 8  # families with >= 30 rows once duplicates are dropped
    for f in fams[:3]:
        src, tgt = steelbench.split_family(df, f)
        assert f not in set(src["family"])
        te = steelbench.grouped_test_idx(tgt, frac=0.3, seed=0)
        tr = np.setdiff1d(np.arange(len(tgt)), te)
        assert set(te).isdisjoint(tr)
        if tgt["grade_id"].nunique() >= 10:
            assert set(tgt.iloc[te]["grade_id"]).isdisjoint(set(tgt.iloc[tr]["grade_id"]))


@pytest.mark.skipif(not steelbench.PATH.exists(), reason="steelbench data not downloaded")
def test_steelbench_has_no_duplicate_rows():
    df = steelbench.load_steelbench()
    assert not df.duplicated([*steelbench.FEATURES, "y"]).any()
