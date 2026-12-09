import pytest

from ramp_transfer.concrete import FAMILIES, PATH, load_concrete, split_family

pytestmark = pytest.mark.skipif(not PATH.exists(), reason="concrete data not downloaded")


def test_families_partition_the_data():
    df = load_concrete()
    assert len(df) == 1005  # 1030 rows minus 25 exact duplicates
    assert set(df["family"]) == set(FAMILIES)
    src, tgt = split_family(df, "slag")
    assert len(src) + len(tgt) == len(df)
    assert set(tgt["family"]) == {"slag"} and "slag" not in set(src["family"])


def test_grouped_split_keeps_mixtures_apart():
    from ramp_transfer.concrete import grouped_test_idx

    _, tgt = split_family(load_concrete(), "slag")
    test_idx = grouped_test_idx(tgt, 0.3, seed=1)
    pool = tgt.drop(index=test_idx)
    assert set(tgt.loc[test_idx, "mix_id"]).isdisjoint(pool["mix_id"])
    assert 0.2 < len(test_idx) / len(tgt) < 0.45
