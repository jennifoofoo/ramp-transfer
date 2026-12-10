"""Tests for v6 physics features and Go/No-Go release-decision metrics."""

from __future__ import annotations

import numpy as np
import pytest

from ramp_transfer import pharma, steelbench
from ramp_transfer.features import add_pharma_physics, add_steel_physics, release_decision_metrics


def test_steel_physics_features():
    if not steelbench.PATH.exists():
        pytest.skip("steelbench raw data not present")
    df = steelbench.load_steelbench()
    out, extra = add_steel_physics(df)
    assert set(extra).issubset(out.columns)
    assert out.columns.is_unique
    assert np.isfinite(out["C_eq"]).all()
    assert np.isfinite(out["alloy_total"]).all()


def test_pharma_physics_features():
    if not (pharma.DIR / "Laboratory.csv").exists():
        pytest.skip("pharma raw data not present")
    df = pharma.load_pharma()
    out, extra = add_pharma_physics(df)
    assert set(extra).issubset(out.columns)
    assert out.columns.is_unique
    assert np.isfinite(out["moisture_total"]).all()


def test_release_decision_metrics():
    y = np.array([85.0, 87.0, 90.0, 92.0, 95.0])
    # Conservative lower bounds: only releases the two highest (both in-spec >= 88)
    lo_safe = np.array([82.0, 84.0, 86.0, 89.0, 91.0])
    m_safe = release_decision_metrics(y, lo_safe, spec_min=88.0)
    assert m_safe["release_rate"] == pytest.approx(0.4)
    assert m_safe["false_release_rate"] == pytest.approx(0.0)
    assert m_safe["oos_caught_rate"] == pytest.approx(1.0)

    # Overconfident lower bounds: releases an out-of-spec batch (87.0 < 88.0)
    lo_risky = np.array([82.0, 88.5, 89.0, 90.0, 92.0])
    m_risky = release_decision_metrics(y, lo_risky, spec_min=88.0)
    assert m_risky["false_release_rate"] == pytest.approx(0.25)
    assert m_risky["oos_caught_rate"] == pytest.approx(0.5)
