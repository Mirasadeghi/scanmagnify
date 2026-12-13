"""Shared 3D U-Net construction, preprocessing, inference, and predictive entropy."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

import nibabel as nib
import numpy as np
import torch
from monai.networks.nets import UNet
from scipy.ndimage import binary_dilation

DEFAULT_MODEL_CONFIG: dict[str, Any] = {
    "spatial_dims": 3,
    "in_channels": 1,
    "out_channels": 2,
    "channels": [16, 32, 64],
    "strides": [2, 2],
    "num_res_units": 2,
    "norm": "instance",
}

PAD_DIVISOR = 4
BRAIN_CROP_MARGIN = 4
DEFAULT_DILATION_ITERATIONS = 2


def build_unet(config: dict[str, Any] | None = None) -> torch.nn.Module:
    """Build the lightweight MONAI 3D U-Net used across training and inference."""
    cfg = dict(DEFAULT_MODEL_CONFIG)
    if config is not None:
        cfg.update(config)
    return UNet(
        spatial_dims=int(cfg["spatial_dims"]),
        in_channels=int(cfg["in_channels"]),
        out_channels=int(cfg["out_channels"]),
        channels=tuple(int(c) for c in cfg["channels"]),
        strides=tuple(int(s) for s in cfg["strides"]),
        num_res_units=int(cfg["num_res_units"]),
        norm=str(cfg["norm"]),
    )


def count_parameters(model: torch.nn.Module) -> int:
    """Return total trainable parameter count."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def extract_flair_channel(data: np.ndarray, flair_index: int = 0) -> np.ndarray:
    """Extract a single 3D FLAIR volume from a 4D MSD Task01 array."""
    arr = np.asarray(data, dtype=np.float32)
    if arr.ndim == 3:
        return np.ascontiguousarray(arr, dtype=np.float32)
    if arr.ndim == 4:
        if flair_index < 0 or flair_index >= arr.shape[-1]:
            raise ValueError(
                f"FLAIR channel index {flair_index} out of bounds for shape {arr.shape}"
            )
        return np.ascontiguousarray(arr[..., flair_index], dtype=np.float32)
    raise ValueError(f"Expected 3D or 4D MRI array, got shape {arr.shape}")


def binarize_whole_tumour(
    label: np.ndarray,
    valid_labels: tuple[int, ...] = (0, 1, 2, 3),
) -> np.ndarray:
    """Convert verified MSD Task01 tumour labels into binary Whole Tumour (0 or 1)."""
    lbl = np.asarray(label)
    if lbl.ndim != 3:
        raise ValueError(f"Expected 3D label array, got shape {lbl.shape}")
    unique_vals = set(np.unique(lbl).tolist())
    if not unique_vals.issubset(set(valid_labels)):
        raise ValueError(
            f"Unexpected label values {sorted(unique_vals)}; expected subset of {valid_labels}"
        )
    return (lbl > 0).astype(np.uint8)


def load_nifti_canonical(
    path: str | Path,
    dtype: np.dtype | type = np.float32,
) -> tuple[np.ndarray, tuple[float, float, float], np.ndarray]:
    """Load a NIfTI volume in canonical RAS+ orientation.

    Returns (array, spacing_mm, affine).
    """
    nii = nib.as_closest_canonical(nib.load(str(path)))
    data = np.asarray(nii.dataobj, dtype=dtype)
    zooms = tuple(float(z) for z in nii.header.get_zooms()[:3])
    return data, zooms, np.asarray(nii.affine, dtype=np.float64)


def normalize_volume(volume: np.ndarray, nonzero_only: bool = True) -> np.ndarray:
    """Apply per-volume z-score normalization in float32, preserving zero background."""
    arr = np.asarray(volume, dtype=np.float32)
    if not nonzero_only:
        mean = float(arr.mean())
        std = float(arr.std())
        if std < 1e-8:
            return arr - mean
        return (arr - mean) / std

    fg_mask = arr != 0.0
    if not np.any(fg_mask):
        return np.zeros_like(arr, dtype=np.float32)

    fg_vals = arr[fg_mask]
    mean = float(fg_vals.mean())
    std = float(fg_vals.std())
    out = np.zeros_like(arr, dtype=np.float32)
    if std < 1e-8:
        out[fg_mask] = 0.0
    else:
        out[fg_mask] = (fg_vals - mean) / std
    return out


def compute_brain_crop_bbox(
    volume: np.ndarray,
    margin: int = BRAIN_CROP_MARGIN,
) -> tuple[slice, slice, slice]:
    """Compute an image-derived bounding box around non-zero brain voxels with a margin.

    Never uses reference labels, making it safe for both training and inference.
    """
    if volume.ndim != 3:
        raise ValueError(f"Expected 3D volume for cropping, got shape {volume.shape}")
    if margin < 0:
        raise ValueError(f"margin must be >= 0, got {margin}")

    coords = np.argwhere(volume > 0)
    if coords.size == 0:
        return tuple(slice(0, dim) for dim in volume.shape)  # type: ignore[return-value]

    mins = np.maximum(0, coords.min(axis=0) - margin)
    maxs = np.minimum(np.array(volume.shape) - 1, coords.max(axis=0) + margin)
    return tuple(slice(int(lo), int(hi) + 1) for lo, hi in zip(mins, maxs, strict=True))  # type: ignore[return-value]


def crop_volume(volume: np.ndarray, bbox: tuple[slice, slice, slice]) -> np.ndarray:
    """Crop a 3D or 4D (C, D, H, W) array using a 3-axis bounding box."""
    if len(bbox) != 3:
        raise ValueError(f"Expected 3 spatial slices, got {len(bbox)}")
    if volume.ndim == 3:
        return volume[bbox]
    if volume.ndim == 4:
        return volume[(slice(None), *bbox)]
    raise ValueError(f"Expected 3D or 4D array for cropping, got shape {volume.shape}")


def uncrop_volume(
    cropped: np.ndarray,
    bbox: tuple[slice, slice, slice],
    full_shape: tuple[int, int, int],
    fill_value: float | int = 0.0,
    background_channel_one: bool = False,
) -> np.ndarray:
    """Restore a cropped 3D or 4D (C, D, H, W) array onto its full canonical spatial grid."""
    if len(bbox) != 3 or len(full_shape) != 3:
        raise ValueError(f"Expected 3D bbox/shape, got {bbox} and {full_shape}")

    if cropped.ndim == 3:
        full = np.full(full_shape, fill_value, dtype=cropped.dtype)
        full[bbox] = cropped
        return full

    if cropped.ndim == 4:
        num_channels = cropped.shape[0]
        full = np.full((num_channels, *full_shape), fill_value, dtype=cropped.dtype)
        if background_channel_one and num_channels >= 1:
            full[0, ...] = 1.0
        full[(slice(None), *bbox)] = cropped
        return full

    raise ValueError(f"Expected 3D or 4D array for uncropping, got shape {cropped.shape}")


def pad_to_divisible(
    volume: np.ndarray,
    divisor: int = PAD_DIVISOR,
) -> tuple[np.ndarray, tuple[tuple[int, int], ...]]:
    """Zero-pad a 3D volume so each spatial dimension is divisible by divisor."""
    if volume.ndim != 3:
        raise ValueError(f"Expected 3D volume, got shape {volume.shape}")
    if divisor < 1:
        raise ValueError(f"divisor must be >= 1, got {divisor}")

    pad_widths: list[tuple[int, int]] = []
    for size in volume.shape:
        rem = size % divisor
        total_pad = (divisor - rem) % divisor
        before = total_pad // 2
        after = total_pad - before
        pad_widths.append((before, after))

    pad_tuple = tuple(pad_widths)
    padded = np.pad(volume, pad_tuple, mode="constant", constant_values=0)
    return padded, pad_tuple


def unpad_volume(
    volume: np.ndarray,
    pad_widths: tuple[tuple[int, int], ...],
) -> np.ndarray:
    """Invert pad_to_divisible on a 3D (D, H, W) or 4D (C, D, H, W) array."""
    if len(pad_widths) != 3:
        raise ValueError(f"Expected 3 spatial pad pairs, got {len(pad_widths)}")

    spatial_slices: list[slice] = []
    spatial_shape = volume.shape[-3:]
    for dim_size, (before, after) in zip(spatial_shape, pad_widths, strict=True):
        stop = dim_size - after if after > 0 else dim_size
        if before < 0 or stop < before or stop > dim_size:
            raise ValueError(f"Invalid pad widths {pad_widths} for shape {volume.shape}")
        spatial_slices.append(slice(before, stop))

    if volume.ndim == 3:
        return volume[tuple(spatial_slices)]
    if volume.ndim == 4:
        return volume[(slice(None), *spatial_slices)]
    raise ValueError(f"Expected 3D or 4D array for unpadding, got shape {volume.shape}")


def compute_normalized_entropy(probs: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    """Compute voxel-wise predictive entropy normalized to [0, 1] by log(K).

    Args:
        probs: Class probability array with class dimension at axis 0, shape (K, ...).
        eps: Numerical lower bound before logarithm.
    """
    if probs.ndim < 2 or probs.shape[0] < 2:
        raise ValueError(f"Expected probs with K >= 2 at axis 0, got shape {probs.shape}")

    num_classes = probs.shape[0]
    probs_f64 = np.asarray(probs, dtype=np.float64)
    safe_probs = np.clip(probs_f64, eps, 1.0)
    entropy = -np.sum(probs_f64 * np.log(safe_probs), axis=0) / np.log(num_classes)
    return np.clip(entropy, 0.0, 1.0).astype(np.float32)


def compute_case_uncertainty(
    pred_mask: np.ndarray,
    entropy_map: np.ndarray,
    dilation_iterations: int = DEFAULT_DILATION_ITERATIONS,
) -> tuple[float, bool]:
    """Aggregate normalized entropy over dilated predicted foreground.

    Uses only model predictions (never reference masks). If predicted foreground
    is empty, returns (1.0, True) to trigger the empty-mask safeguard.
    """
    if pred_mask.shape != entropy_map.shape:
        raise ValueError(
            f"Shape mismatch: pred_mask {pred_mask.shape} vs entropy_map {entropy_map.shape}"
        )

    foreground = pred_mask > 0
    if not np.any(foreground):
        return 1.0, True

    if dilation_iterations > 0:
        region = binary_dilation(foreground, iterations=dilation_iterations)
    else:
        region = foreground

    score = float(np.mean(entropy_map[region]))
    return float(np.clip(score, 0.0, 1.0)), False


def select_default_slices(
    pred_mask: np.ndarray,
    image: np.ndarray | None = None,
) -> dict[str, int]:
    """Select default sagittal, coronal, and axial slice indices without reference labels."""
    if pred_mask.ndim != 3:
        raise ValueError(f"Expected 3D mask, got shape {pred_mask.shape}")

    fg = np.where(pred_mask > 0)
    if len(fg[0]) > 0:
        sx, sy, sz = (int(np.round(np.mean(axis))) for axis in fg)
    elif image is not None and np.any(image > 0):
        brain = np.where(image > 0)
        sx, sy, sz = (int(np.round(np.mean(axis))) for axis in brain)
    else:
        sx, sy, sz = (dim // 2 for dim in pred_mask.shape)

    return {
        "sagittal": int(np.clip(sx, 0, pred_mask.shape[0] - 1)),
        "coronal": int(np.clip(sy, 0, pred_mask.shape[1] - 1)),
        "axial": int(np.clip(sz, 0, pred_mask.shape[2] - 1)),
    }


def predict_volume(
    model: torch.nn.Module,
    image: np.ndarray,
    device: torch.device,
    divisor: int = PAD_DIVISOR,
    crop_margin: int = BRAIN_CROP_MARGIN,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """Run deterministic single-pass 3D inference and restore outputs to full canonical grid.

    Pipeline: image-derived non-zero brain crop -> nonzero z-score -> divisible pad ->
    forward pass + softmax -> unpad -> restore to original image shape.
    """
    full_shape = image.shape
    bbox = compute_brain_crop_bbox(image, margin=crop_margin)
    cropped = crop_volume(image, bbox)
    normed = normalize_volume(cropped, nonzero_only=True)
    padded, pad_widths = pad_to_divisible(normed, divisor=divisor)
    tensor = torch.from_numpy(padded[None, None, ...]).to(device=device, dtype=torch.float32)

    model.eval()
    start = time.perf_counter()
    with torch.no_grad():
        logits = model(tensor)
        probs_tensor = torch.softmax(logits, dim=1)
        if device.type == "mps":
            torch.mps.synchronize()
    latency_ms = (time.perf_counter() - start) * 1000.0

    probs_padded = probs_tensor.squeeze(0).detach().cpu().numpy()
    probs_crop = unpad_volume(probs_padded, pad_widths).astype(np.float32)
    probs = uncrop_volume(
        probs_crop,
        bbox,
        full_shape=full_shape,
        fill_value=0.0,
        background_channel_one=True,
    )
    pred_mask = np.argmax(probs, axis=0).astype(np.uint8)
    entropy_crop = compute_normalized_entropy(probs_crop)
    entropy_map = uncrop_volume(entropy_crop, bbox, full_shape=full_shape, fill_value=0.0)
    return pred_mask, entropy_map, probs, float(latency_ms)


def save_checkpoint(
    path: str | Path,
    model: torch.nn.Module,
    model_config: dict[str, Any],
    metadata: dict[str, Any] | None = None,
) -> None:
    """Save a minimal, self-contained model checkpoint."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
        "model_config": dict(model_config),
        "metadata": dict(metadata or {}),
    }
    torch.save(payload, path)


def load_checkpoint(
    path: str | Path,
    device: torch.device,
) -> tuple[torch.nn.Module, dict[str, Any]]:
    """Load a locally generated ScanMagnify checkpoint safely."""
    ckpt_path = Path(path)
    if not ckpt_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")

    payload = torch.load(ckpt_path, map_location=device, weights_only=True)
    if not isinstance(payload, dict) or "state_dict" not in payload:
        raise ValueError(f"Invalid checkpoint structure in {ckpt_path}")

    model_config = payload.get("model_config", DEFAULT_MODEL_CONFIG)
    model = build_unet(model_config).to(device)
    model.load_state_dict(payload["state_dict"])
    model.eval()
    return model, dict(payload.get("metadata", {}))
