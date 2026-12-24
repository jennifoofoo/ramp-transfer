"""Unit tests for v16 Bayesian Optimization utilities."""

import numpy as np

from ramp_transfer.bo import (
    expected_improvement_gaussian,
    expected_improvement_quantiles,
    run_pool_bo,
)


def test_ei_monotonic_in_mean():
    mu = np.array([0.0, 1.0, 2.0])
    sd = np.array([0.5, 0.5, 0.5])
    ei = expected_improvement_gaussian(mu, sd, best_y=1.0)
    assert ei[2] > ei[1] > ei[0] >= 0.0


def test_quantile_ei_prefers_higher_upper_tail():
    q_low = np.linspace(0.0, 1.0, 19)
    q_high = np.linspace(0.5, 2.0, 19)
    ei = expected_improvement_quantiles(np.vstack([q_low, q_high]), best_y=1.0)
    assert ei[1] > ei[0] == 0.0


def test_run_pool_bo_random_and_gp_monotone_best():
    rng = np.random.default_rng(0)
    x = rng.normal(size=(40, 3))
    y = -(x[:, 0] ** 2 + x[:, 1] ** 2) + 0.5 * x[:, 2]
    rows = run_pool_bo(x, y, method="gp_ei", n_init=4, n_steps=6, seed=0)
    assert len(rows) == 7
    bests = [r["best_y"] for r in rows]
    assert all(b2 >= b1 - 1e-12 for b1, b2 in zip(bests[:-1], bests[1:], strict=True))
    assert rows[-1]["n_obs"] == 10
