"""Unit tests for v15 DINOv2 patch anomaly signature extraction."""

import numpy as np

from ramp_transfer.mvtec import SIGNATURE_COLS, extract_anomaly_signatures, patch_distance_maps


def test_patch_distance_zero_for_identical_reference():
    rng = np.random.default_rng(0)
    ref = rng.normal(size=(4, 16, 8)).astype(np.float32)
    ref /= np.linalg.norm(ref, axis=-1, keepdims=True)
    d = patch_distance_maps(ref[:2], ref)
    assert d.shape == (2, 16)
    assert np.allclose(d, 0.0, atol=1e-5)


def test_anomaly_signature_detects_localized_patch_defect():
    rng = np.random.default_rng(1)
    ref_p = rng.normal(size=(4, 16, 8)).astype(np.float32)
    ref_p /= np.linalg.norm(ref_p, axis=-1, keepdims=True)
    ref_c = rng.normal(size=(4, 8)).astype(np.float32)
    ref_c /= np.linalg.norm(ref_c, axis=-1, keepdims=True)

    # Image 0 is normal; image 1 has one flipped patch (localized defect)
    te_p = ref_p[:2].copy()
    te_p[1, 5] = -te_p[1, 5]
    te_c = ref_c[:2].copy()

    d = patch_distance_maps(te_p, ref_p)
    sig = extract_anomaly_signatures(d, te_c, ref_c)
    assert list(sig.columns) == SIGNATURE_COLS
    assert sig.loc[1, "max_d"] > sig.loc[0, "max_d"] + 0.1
    assert sig.loc[1, "peak_to_median"] > sig.loc[0, "peak_to_median"]
