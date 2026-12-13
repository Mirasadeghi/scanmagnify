"""Unit tests for 3D U-Net construction, spatial ops, and predictive uncertainty."""

from __future__ import annotations

import numpy as np
import torch

from model import (
    DEFAULT_MODEL_CONFIG,
    build_unet,
    compute_case_uncertainty,
    compute_normalized_entropy,
    normalize_volume,
    pad_to_divisible,
    predict_volume,
    select_default_slices,
    unpad_volume,
)


def test_unet_forward_shape_and_predict_range() -> None:
    model = build_unet(DEFAULT_MODEL_CONFIG)
    x = torch.randn((1, 1, 16, 16, 16), dtype=torch.float32)
    with torch.no_grad():
        logits = model(x)
    assert logits.shape == (1, 3, 16, 16, 16)

    raw_vol = np.random.default_rng(7).normal(100.0, 20.0, size=(15, 19, 17)).astype(np.float32)
    pred_mask, entropy_map, probs, latency_ms = predict_volume(
        model,
        raw_vol,
        device=torch.device("cpu"),
    )
    assert pred_mask.shape == raw_vol.shape
    assert entropy_map.shape == raw_vol.shape
    assert probs.shape == (3, *raw_vol.shape)
    assert set(np.unique(pred_mask)).issubset({0, 1, 2})
    assert latency_ms >= 0.0
    assert np.all((entropy_map >= 0.0) & (entropy_map <= 1.0 + 1e-6))


def test_pad_unpad_preserves_exact_grid() -> None:
    vol = np.arange(13 * 17 * 19, dtype=np.float32).reshape(13, 17, 19)
    padded, pad_widths = pad_to_divisible(vol, divisor=4)
    assert all(dim % 4 == 0 for dim in padded.shape)
    restored = unpad_volume(padded, pad_widths)
    assert np.array_equal(restored, vol)

    vol_4d = np.stack([vol, vol + 1.0, vol + 2.0], axis=0)
    padded_4d = np.pad(vol_4d, ((0, 0), *pad_widths), mode="constant")
    restored_4d = unpad_volume(padded_4d, pad_widths)
    assert np.array_equal(restored_4d, vol_4d)


def test_normalize_volume_zero_std_safe() -> None:
    constant = np.full((8, 8, 8), 42.0, dtype=np.float32)
    normed = normalize_volume(constant)
    assert np.allclose(normed, 0.0)


def test_normalized_entropy_properties() -> None:
    # Uniform probabilities over K=3 classes must yield normalized entropy == 1.0
    uniform = np.full((3, 4, 4, 4), 1.0 / 3.0, dtype=np.float32)
    h_uniform = compute_normalized_entropy(uniform)
    assert np.allclose(h_uniform, 1.0, atol=1e-6)

    # Near-certain prediction must yield near-zero entropy without NaN from exact 0s
    certain = np.zeros((3, 4, 4, 4), dtype=np.float32)
    certain[1, ...] = 1.0
    h_certain = compute_normalized_entropy(certain)
    assert np.all(np.isfinite(h_certain))
    assert np.allclose(h_certain, 0.0, atol=1e-6)

    # Mixed probabilities stay strictly within [0, 1]
    mixed = np.array(
        [
            [[[0.7]], [[0.0]]],
            [[[0.2]], [[0.5]]],
            [[[0.1]], [[0.5]]],
        ],
        dtype=np.float32,
    )
    h_mixed = compute_normalized_entropy(mixed)
    assert np.all(np.isfinite(h_mixed))
    assert np.all((h_mixed >= 0.0) & (h_mixed <= 1.0))


def test_case_uncertainty_dilated_fg_and_empty_safeguard() -> None:
    entropy_map = np.zeros((10, 10, 10), dtype=np.float32)
    # Background corners have high entropy (0.9) that should NOT dominate foreground score
    entropy_map[0:2, 0:2, 0:2] = 0.9
    pred_mask = np.zeros((10, 10, 10), dtype=np.uint8)
    pred_mask[5:7, 5:7, 5:7] = 1
    entropy_map[5:7, 5:7, 5:7] = 0.4

    score, is_empty = compute_case_uncertainty(pred_mask, entropy_map, dilation_iterations=1)
    assert not is_empty
    assert 0.0 < score < 0.4

    # Empty predicted foreground triggers explicit safeguard
    empty_pred = np.zeros((10, 10, 10), dtype=np.uint8)
    empty_score, is_empty_flag = compute_case_uncertainty(empty_pred, entropy_map)
    assert is_empty_flag is True
    assert empty_score == 1.0


def test_select_default_slices_uses_prediction_only() -> None:
    empty_mask = np.zeros((10, 12, 14), dtype=np.uint8)
    assert select_default_slices(empty_mask) == {"sagittal": 5, "coronal": 6, "axial": 7}

    mask = np.zeros((10, 12, 14), dtype=np.uint8)
    mask[2, 8, 11] = 2
    assert select_default_slices(mask) == {"sagittal": 2, "coronal": 8, "axial": 11}
