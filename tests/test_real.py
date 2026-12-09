import pytest

from ramp_transfer.real import DEFAULT_DIR, TABLE, load_calendering, split_by_loading

pytestmark = pytest.mark.skipif(not (DEFAULT_DIR / TABLE).exists(), reason="pilot data not downloaded")


def test_loader_shape_and_split():
    df = load_calendering()
    assert len(df) == 18
    assert df["y"].between(-0.5, 0.5).all()
    low, high = split_by_loading(df)
    assert len(low) == len(high) == 9
    assert set(low["process"]) == {0} and set(high["process"]) == {1}
