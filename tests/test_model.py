"""Unit tests for binary 3D U-Net construction, Task01 preprocessing, and entropy."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from model import (
    DEFAULT_MODEL_CONFIG,
    binarize_whole_tumour,
    build_unet,
    compute_brain_crop_bbox,
    compute_case_uncertainty,
    compute_normalized_entropy,
    crop_volume,
    extract_flair_channel,
    normalize_volume,
    pad_to_divisible,
    predict_volume,
    select_default_slices,
    uncrop_volume,
    unpad_volume,
)


def test_unet_forward_shape_and_predict_range() -> None:
    model = build_unet(DEFAULT_MODEL_CONFIG)
    x = torch.randn((1, 1, 16, 16, 16), dtype=torch.float32)
    with torch.no_grad():
        logits = model(x)
    assert logits.shape == (1, 2, 16, 16, 16)

    # Construct skull-stripped volume with zero border outside central brain box
    raw_vol = np.zeros((24, 24, 24), dtype=np.float32)
    raw_vol[6:18, 6:18, 6:18] = np.random.default_rng(7).uniform(50.0, 200.0, size=(12, 12, 12))
    pred_mask, entropy_map, probs, latency_ms = predict_volume(
        model,
        raw_vol,
        device=torch.device("cpu"),
    )
    assert pred_mask.shape == raw_vol.shape
    assert entropy_map.shape == raw_vol.shape
    assert probs.shape == (2, *raw_vol.shape)
    assert set(np.unique(pred_mask)).issubset({0, 1})
    assert latency_ms >= 0.0
    assert np.all((entropy_map >= 0.0) & (entropy_map <= 1.0 + 1e-6))
    # Outside crop margin (voxels 0..1), prediction must be strictly background and prob[0]==1
    assert np.all(pred_mask[:2, :2, :2] == 0)
    assert np.allclose(probs[0, :2, :2, :2], 1.0)


def test_extract_flair_and_binarize_whole_tumour() -> None:
    vol_4d = np.zeros((4, 5, 6, 4), dtype=np.float32)
    vol_4d[..., 0] = 3.5
    vol_4d[..., 1] = 9.0
    flair = extract_flair_channel(vol_4d, flair_index=0)
    assert flair.shape == (4, 5, 6)
    assert np.allclose(flair, 3.5)

    with pytest.raises(ValueError, match="out of bounds"):
        extract_flair_channel(vol_4d, flair_index=4)

    raw_lbl = np.array([[[0, 1], [2, 3]]], dtype=np.uint8)
    wt = binarize_whole_tumour(raw_lbl)
    assert wt.dtype == np.uint8
    assert np.array_equal(wt, np.array([[[0, 1], [1, 1]]], dtype=np.uint8))

    bad_lbl = np.array([[[0, 5]]], dtype=np.uint8)
    with pytest.raises(ValueError, match="Unexpected label values"):
        binarize_whole_tumour(bad_lbl)


def test_normalize_volume_nonzero_preserves_background() -> None:
    vol = np.zeros((6, 6, 6), dtype=np.float32)
    vol[2:4, 2:4, 2:4] = np.arange(1, 9, dtype=np.float32).reshape(2, 2, 2) * 10.0
    normed = normalize_volume(vol, nonzero_only=True)
    assert np.all(normed[vol == 0.0] == 0.0)
    fg = normed[vol > 0.0]
    assert float(fg.mean()) == pytest.approx(0.0, abs=1e-5)
    assert float(fg.std()) == pytest.approx(1.0, abs=1e-5)

    constant = np.full((6, 6, 6), 42.0, dtype=np.float32)
    assert np.allclose(normalize_volume(constant, nonzero_only=True), 0.0)


def test_brain_crop_uncrop_and_pad_unpad_roundtrip() -> None:
    full = np.zeros((20, 22, 18), dtype=np.float32)
    full[6:14, 5:16, 4:14] = 2.0
    bbox = compute_brain_crop_bbox(full, margin=2)
    assert bbox == (slice(4, 16), slice(3, 18), slice(2, 16))
    cropped = crop_volume(full, bbox)
    restored = uncrop_volume(cropped, bbox, full_shape=full.shape, fill_value=0.0)
    assert np.array_equal(restored, full)

    probs_crop = np.full((2, *cropped.shape), 0.5, dtype=np.float32)
    probs_full = uncrop_volume(
        probs_crop, bbox, full_shape=full.shape, fill_value=0.0, background_channel_one=True
    )
    assert probs_full[0, 0, 0, 0] == pytest.approx(1.0)
    assert probs_full[1, 0, 0, 0] == pytest.approx(0.0)

    padded, pad_widths = pad_to_divisible(cropped, divisor=4)
    assert all(dim % 4 == 0 for dim in padded.shape)
    assert np.array_equal(unpad_volume(padded, pad_widths), cropped)


def test_binary_normalized_entropy_properties() -> None:
    # Uniform probabilities over K=2 binary classes must yield normalized entropy == 1.0
    uniform = np.full((2, 4, 4, 4), 0.5, dtype=np.float32)
    h_uniform = compute_normalized_entropy(uniform)
    assert np.allclose(h_uniform, 1.0, atol=1e-6)

    # Near-certain prediction must yield near-zero entropy without NaN from exact 0s
    certain = np.zeros((2, 4, 4, 4), dtype=np.float32)
    certain[1, ...] = 1.0
    h_certain = compute_normalized_entropy(certain)
    assert np.all(np.isfinite(h_certain))
    assert np.allclose(h_certain, 0.0, atol=1e-6)

    mixed = np.array([[[[0.85]], [[0.5]]], [[[0.15]], [[0.5]]]], dtype=np.float32)
    h_mixed = compute_normalized_entropy(mixed)
    assert np.all(np.isfinite(h_mixed))
    assert h_mixed[1, 0, 0] == pytest.approx(1.0, abs=1e-6)
    assert 0.0 < float(h_mixed[0, 0, 0]) < 1.0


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

    empty_pred = np.zeros((10, 10, 10), dtype=np.uint8)
    empty_score, is_empty_flag = compute_case_uncertainty(empty_pred, entropy_map)
    assert is_empty_flag is True
    assert empty_score == 1.0


def test_select_default_slices_uses_prediction_or_brain_only() -> None:
    empty_mask = np.zeros((10, 12, 14), dtype=np.uint8)
    assert select_default_slices(empty_mask) == {"sagittal": 5, "coronal": 6, "axial": 7}

    brain = np.zeros((10, 12, 14), dtype=np.float32)
    brain[1:3, 2:4, 10:12] = 1.0
    assert select_default_slices(empty_mask, image=brain) == {
        "sagittal": 2,
        "coronal": 2,
        "axial": 10,
    }

    mask = np.zeros((10, 12, 14), dtype=np.uint8)
    mask[2, 8, 11] = 1
    assert select_default_slices(mask, image=brain) == {"sagittal": 2, "coronal": 8, "axial": 11}
