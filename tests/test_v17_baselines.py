import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from ramp_transfer.models import BASELINES, fit_predict

spec = importlib.util.spec_from_file_location("v17", Path(__file__).parents[1] / "scripts" / "run_v17_baselines.py")
v17 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(v17)

SRC = pd.DataFrame({"x": 0.0, "process": [0, 0, 0, 0, 1, 1], "y": [1.0, 3, 1, 3, 9, 11]})
TEST = pd.DataFrame({"x": [0.0, 1], "process": 2, "y": [5.0, 7]})


def pred(method, ys, test=TEST):
    train = pd.DataFrame({"x": 0.0, "process": 2, "y": np.array(ys, float)})
    return fit_predict(method, SRC, train, test, ["x"])[0]


def test_values():
    assert pred("source_mean", [])[0] == 6  # products count equally: (2 + 10) / 2
    assert pred("shrunk_mean", [])[0] == 6
    assert pred("target_mean", [4, 6])[0] == 5
    w = 32 / (32 + (4 / 3 + 2) / 2)
    assert pred("shrunk_mean", [8])[0] == pytest.approx(w * 8 + (1 - w) * 6)


@pytest.mark.parametrize("m", BASELINES)
def test_ignores_test_labels(m):
    np.testing.assert_array_equal(pred(m, [4, 6]), pred(m, [4, 6], TEST.assign(y=99.0)))


def test_error_parts_add_up():
    rng = np.random.default_rng(0)
    e = v17.errors(rng.normal(size=50) + 1, rng.normal(size=50))
    assert e["total"] ** 2 == pytest.approx(e["level"] ** 2 + e["rest"] ** 2)
    assert v17.errors(np.full(4, 2.5), np.arange(1.0, 5))["total"] == pytest.approx(1)
