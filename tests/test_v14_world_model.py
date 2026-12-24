"""Unit tests for v14 visual tabletop physics world model."""

import numpy as np

from ramp_transfer.world_model import (
    ALL_REGIMES,
    OBS_POS,
    OBS_R,
    PUCK_R,
    generate_episodes,
    render_frame,
    step_physics,
)


def test_physics_stays_in_arena_and_outside_bumper():
    rng = np.random.default_rng(42)
    for name, regime in ALL_REGIMES.items():
        rows = generate_episodes(regime, n_episodes=5, steps_per_ep=5, seed=int(rng.integers(1000)))
        assert len(rows) == 25, name
        for r in rows:
            assert PUCK_R - 1e-6 <= r["x1"] <= 1.0 - PUCK_R + 1e-6
            assert PUCK_R - 1e-6 <= r["y1"] <= 1.0 - PUCK_R + 1e-6
            d_obs = np.hypot(r["x1"] - OBS_POS[0], r["y1"] - OBS_POS[1])
            assert d_obs >= PUCK_R + OBS_R - 1e-5


def test_physics_regimes_differ_meaningfully():
    x_wood, y_wood, _ = step_physics(0.25, 0.25, 0.7, 0.0, ALL_REGIMES["wood"])
    x_ice, y_ice, _ = step_physics(0.25, 0.25, 0.7, 0.0, ALL_REGIMES["ice"])
    x_heavy, y_heavy, _ = step_physics(0.25, 0.25, 0.7, 0.0, ALL_REGIMES["heavy_slate"])
    assert x_ice > x_wood > x_heavy
    assert abs(y_wood - 0.25) < 1e-6


def test_render_frame_shape_and_variation():
    im1 = np.asarray(render_frame(0.2, 0.2, size=224))
    im2 = np.asarray(render_frame(0.8, 0.8, size=224))
    assert im1.shape == (224, 224, 3)
    assert im1.dtype == np.uint8
    assert not np.array_equal(im1, im2)
