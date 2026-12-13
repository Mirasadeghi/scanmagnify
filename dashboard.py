"""ScanMagnify - Medical Imaging Quality Intelligence interactive workstation."""

from __future__ import annotations

import io
import json
import os
from pathlib import Path
from typing import Any

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from matplotlib.colorbar import ColorbarBase
from matplotlib.colors import Normalize

from evaluate import (
    compute_review_capture_curve,
    compute_risk_coverage_curve,
    rank_cases_for_review,
    simulate_review_policy,
)

matplotlib.use("Agg")

# Magnify brand palette for application shell
BRAND_BURGUNDY = "#4F171A"
BRAND_DEEP_WINE = "#361213"
BRAND_WARM_IVORY = "#ECE8E7"
BRAND_SOFT_STONE = "#D5D2CF"
BRAND_WARM_TAUPE = "#A9A19C"
BRAND_DARK_ESPRESSO = "#1C0908"
BRAND_CANVAS = "#FAF9F7"

VIEWPORT_BG = "#16171A"
VIEWPORT_BORDER = "#2B2D33"

# Plotly chart colors
COLOR_PETROL_BLUE = "#376F85"
COLOR_MUTED_TEAL = "#318579"
COLOR_TERRACOTTA = "#BE624D"
COLOR_SAGE_GREEN = "#829B85"

# High-contrast medical visualization palette (binary Whole Tumour + error analysis)
COLOR_PRED_CYAN = "#00E5FF"
COLOR_GT_YELLOW = "#FFD600"
COLOR_TP_EMERALD = "#00E676"
COLOR_FP_BLUE = "#448AFF"
COLOR_FN_PINK = "#FF1744"

RGB_CYAN = (0.0, 229.0 / 255.0, 1.0)
RGB_EMERALD = (0.0, 230.0 / 255.0, 118.0 / 255.0)
RGB_BLUE = (68.0 / 255.0, 138.0 / 255.0, 1.0)
RGB_PINK = (1.0, 23.0 / 255.0, 68.0 / 255.0)

REQUIRED_ARTIFACT_FILES = (
    "evaluation_summary.json",
    "case_results.csv",
    "viewer_cases.npz",
)

REQUIRED_CASE_COLUMNS = {
    "case_id",
    "mean_dice",
    "segmentation_error",
    "uncertainty_score",
    "is_empty_prediction",
    "is_low_quality",
    "review_rank",
    "default_sagittal",
    "default_coronal",
    "default_axial",
}

PLANE_CONFIG: dict[str, dict[str, Any]] = {
    "Axial": {
        "axis": 2,
        "col_key": "default_axial",
        "labels": ("L", "R", "P", "A"),
    },
    "Coronal": {
        "axis": 1,
        "col_key": "default_coronal",
        "labels": ("L", "R", "I", "S"),
    },
    "Sagittal": {
        "axis": 0,
        "col_key": "default_sagittal",
        "labels": ("P", "A", "I", "S"),
    },
}

DEFAULT_ZOOM_PCT = 100
MIN_ZOOM_PCT = 50
MAX_ZOOM_PCT = 150
VIEWPORT_DPI = 144
WINDOW_PRESETS = ("Auto (1-99.5%)", "Soft (0.5-99.9%)", "High contrast (5-95%)", "Custom")
EVAL_VIEW_MODES = ("Ref contours", "Error map")
UNCERTAINTY_CMAPS = ("plasma", "inferno", "turbo")

CMAP_GRADIENTS = {
    "plasma": "linear-gradient(90deg,#0d0887,#7e03a8,#cc4778,#f89540,#f0f921)",
    "inferno": "linear-gradient(90deg,#000004,#57106e,#bb3754,#f98e09,#fcffa4)",
    "turbo": "linear-gradient(90deg,#30123b,#28bbec,#a2fc3c,#fb8022,#7a0403)",
}


def _has_required_files(directory: Path) -> bool:
    return all((directory / name).is_file() for name in REQUIRED_ARTIFACT_FILES)


def resolve_artifact_config(
    base_dir: Path | None = None,
    mode: str | None = None,
    data_dir_override: Path | None = None,
) -> dict[str, Any]:
    """Resolve execution mode ('research' or 'demo') and validate artifact directory."""
    root = base_dir if base_dir is not None else Path(__file__).resolve().parent
    selected_mode = (mode or os.getenv("SCANMAGNIFY_MODE", "auto")).strip().lower()
    env_dir = os.getenv("SCANMAGNIFY_DATA_DIR", "").strip()
    custom_dir = (
        data_dir_override if data_dir_override is not None else (Path(env_dir) if env_dir else None)
    )

    if selected_mode not in {"auto", "research", "demo"}:
        raise ValueError(
            f"Invalid SCANMAGNIFY_MODE '{selected_mode}'. Expected auto, research, or demo."
        )

    if custom_dir is not None:
        if not _has_required_files(custom_dir):
            raise FileNotFoundError(
                f"Configured artifact directory '{custom_dir}' is missing required files: "
                f"{', '.join(REQUIRED_ARTIFACT_FILES)}"
            )
        inferred_mode = (
            "demo" if (selected_mode == "demo" or custom_dir.name == "demo_data") else "research"
        )
        return {"mode": inferred_mode, "data_dir": custom_dir}

    artifacts_dir = root / "artifacts"
    demo_dir = root / "demo_data"

    if selected_mode == "research":
        if not _has_required_files(artifacts_dir):
            raise FileNotFoundError(
                "Research mode requested but artifacts/ is incomplete. "
                "Run train.py and evaluate.py first."
            )
        return {"mode": "research", "data_dir": artifacts_dir}

    if selected_mode == "demo":
        if not _has_required_files(demo_dir):
            raise FileNotFoundError("Demo mode requested but demo_data/ is missing required files.")
        return {"mode": "demo", "data_dir": demo_dir}

    if _has_required_files(artifacts_dir):
        return {"mode": "research", "data_dir": artifacts_dir}
    if _has_required_files(demo_dir):
        return {"mode": "demo", "data_dir": demo_dir}

    raise FileNotFoundError(
        "Neither complete artifacts/ nor demo_data/ was found. "
        "Run train.py and evaluate.py, or restore demo_data/."
    )


def load_dashboard_artifacts(
    data_dir: Path,
) -> tuple[dict[str, Any], pd.DataFrame, dict[str, np.ndarray], dict[str, Any] | None]:
    """Load and validate evaluation summary, case table, viewer arrays, and training log."""
    summary_path = data_dir / "evaluation_summary.json"
    cases_path = data_dir / "case_results.csv"
    viewer_path = data_dir / "viewer_cases.npz"
    history_path = data_dir / "training_history.json"

    for req_path in (summary_path, cases_path, viewer_path):
        if not req_path.is_file():
            raise FileNotFoundError(f"Required artifact not found: {req_path}")

    try:
        with summary_path.open("r", encoding="utf-8") as handle:
            summary = json.load(handle)
    except Exception as exc:
        raise ValueError(f"Corrupted evaluation_summary.json in {data_dir}: {exc}") from exc

    required_summary_keys = {
        "test_metrics",
        "failure_detection",
        "frozen_low_quality_dice_threshold",
    }
    missing_summary = required_summary_keys - set(summary.keys())
    if missing_summary:
        raise ValueError(f"evaluation_summary.json missing keys: {sorted(missing_summary)}")

    try:
        df = pd.read_csv(cases_path)
    except Exception as exc:
        raise ValueError(f"Corrupted case_results.csv in {data_dir}: {exc}") from exc

    missing_cols = REQUIRED_CASE_COLUMNS - set(df.columns)
    if missing_cols:
        raise ValueError(f"case_results.csv missing columns: {sorted(missing_cols)}")
    if df.empty:
        raise ValueError("case_results.csv contains zero rows")

    df = rank_cases_for_review(df)

    try:
        with np.load(viewer_path, allow_pickle=False) as archive:
            arrays = {key: archive[key] for key in archive.files}
    except Exception as exc:
        raise ValueError(f"Corrupted viewer_cases.npz in {data_dir}: {exc}") from exc

    if not arrays:
        raise ValueError("viewer_cases.npz contains no arrays")

    history: dict[str, Any] | None = None
    if history_path.is_file():
        try:
            with history_path.open("r", encoding="utf-8") as handle:
                history = json.load(handle)
        except Exception as exc:
            raise ValueError(f"Corrupted training_history.json in {data_dir}: {exc}") from exc

    return summary, df, arrays, history


@st.cache_data(show_spinner=False)
def get_cached_artifacts(
    data_dir_str: str,
) -> tuple[dict[str, Any], pd.DataFrame, dict[str, np.ndarray], dict[str, Any] | None]:
    """Cache artifact reads across interactive Streamlit reruns."""
    return load_dashboard_artifacts(Path(data_dir_str))


def compute_display_window(
    volume: np.ndarray,
    preset: str = "Auto (1-99.5%)",
    custom_level: float = 0.5,
    custom_width: float = 1.0,
) -> tuple[float, float]:
    """Compute display-only intensity window (vmin, vmax) without modifying source data."""
    if preset == "Custom":
        half_w = max(float(custom_width) / 2.0, 1e-3)
        return float(custom_level - half_w), float(custom_level + half_w)

    if preset == "Soft (0.5-99.9%)":
        p_low, p_high = 0.5, 99.9
    elif preset == "High contrast (5-95%)":
        p_low, p_high = 5.0, 95.0
    else:
        p_low, p_high = 1.0, 99.5

    arr = np.asarray(volume, dtype=np.float32)
    nz = arr[arr > 0.0]
    zero_frac = float(np.mean(arr == 0.0))
    # For skull-stripped MRI where exact-zero outer space dominates, window over brain tissue
    sample_vals = nz if (zero_frac >= 0.25 and float(arr.min()) >= 0.0 and nz.size > 32) else arr
    vmin = float(np.percentile(sample_vals, p_low))
    vmax = float(np.percentile(sample_vals, p_high))
    if vmax <= vmin:
        vmax = vmin + 1.0
    return vmin, vmax


def compute_display_frame_bounds(
    volume: np.ndarray,
    margin: int = 8,
) -> tuple[tuple[int, int], tuple[int, int], tuple[int, int]]:
    """Compute tight image-derived 3D display bounds around non-zero brain tissue."""
    if volume.ndim != 3:
        raise ValueError(f"Expected 3D volume, got shape {volume.shape}")
    coords = np.argwhere(volume > 0)
    if coords.size == 0:
        return tuple((0, int(d)) for d in volume.shape)  # type: ignore[return-value]
    lo = np.maximum(0, coords.min(axis=0) - margin)
    hi = np.minimum(np.array(volume.shape), coords.max(axis=0) + 1 + margin)
    return tuple((int(a), int(b)) for a, b in zip(lo, hi, strict=True))  # type: ignore[return-value]


def compute_error_overlay(
    sl_pred: np.ndarray,
    sl_gt: np.ndarray,
    opacity: float,
) -> np.ndarray:
    """Build high-contrast RGBA error overlay (TP Emerald, FP Blue, FN Hot Pink)."""
    if sl_pred.shape != sl_gt.shape:
        raise ValueError(f"Shape mismatch: pred {sl_pred.shape} vs gt {sl_gt.shape}")

    rgba = np.zeros((*sl_pred.shape, 4), dtype=np.float32)
    tp_alpha = float(np.clip(opacity * 0.85, 0.20, 0.85))
    err_alpha = float(np.clip(opacity + 0.30, 0.45, 0.95))

    pred_fg = sl_pred > 0
    gt_fg = sl_gt > 0
    rgba[pred_fg & gt_fg] = [*RGB_EMERALD, tp_alpha]
    rgba[pred_fg & (~gt_fg)] = [*RGB_BLUE, err_alpha]
    rgba[(~pred_fg) & gt_fg] = [*RGB_PINK, err_alpha]
    return rgba


def extract_slice_bundle(
    viewer_arrays: dict[str, np.ndarray],
    case_id: str,
    plane: str,
    slice_idx: int,
    tight_frame: bool = True,
    frame_margin: int = 8,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, float]:
    """Extract aligned 2D image, pred, gt, entropy slices and physical pixel aspect ratio."""
    image = viewer_arrays[f"{case_id}__image"].astype(np.float32)
    pred = viewer_arrays[f"{case_id}__pred"]
    gt = viewer_arrays[f"{case_id}__gt"]
    entropy = viewer_arrays[f"{case_id}__entropy"].astype(np.float32)
    spacing = viewer_arrays[f"{case_id}__spacing"].astype(np.float32)

    bx, by, bz = (
        compute_display_frame_bounds(image, margin=frame_margin)
        if tight_frame
        else tuple((0, int(d)) for d in image.shape)
    )

    if plane == "Axial":
        idx = int(np.clip(slice_idx, 0, image.shape[2] - 1))
        sl_img = image[bx[0] : bx[1], by[0] : by[1], idx].T
        sl_pred = pred[bx[0] : bx[1], by[0] : by[1], idx].T
        sl_gt = gt[bx[0] : bx[1], by[0] : by[1], idx].T
        sl_ent = entropy[bx[0] : bx[1], by[0] : by[1], idx].T
        aspect = float(spacing[1] / max(spacing[0], 1e-6))
    elif plane == "Coronal":
        idx = int(np.clip(slice_idx, 0, image.shape[1] - 1))
        sl_img = image[bx[0] : bx[1], idx, bz[0] : bz[1]].T
        sl_pred = pred[bx[0] : bx[1], idx, bz[0] : bz[1]].T
        sl_gt = gt[bx[0] : bx[1], idx, bz[0] : bz[1]].T
        sl_ent = entropy[bx[0] : bx[1], idx, bz[0] : bz[1]].T
        aspect = float(spacing[2] / max(spacing[0], 1e-6))
    else:
        idx = int(np.clip(slice_idx, 0, image.shape[0] - 1))
        sl_img = image[idx, by[0] : by[1], bz[0] : bz[1]].T
        sl_pred = pred[idx, by[0] : by[1], bz[0] : bz[1]].T
        sl_gt = gt[idx, by[0] : by[1], bz[0] : bz[1]].T
        sl_ent = entropy[idx, by[0] : by[1], bz[0] : bz[1]].T
        aspect = float(spacing[2] / max(spacing[1], 1e-6))

    return sl_img, sl_pred, sl_gt, sl_ent, aspect


def compute_viewport_dimensions(
    slice_shape: tuple[int, int],
    aspect: float,
    zoom_pct: int = DEFAULT_ZOOM_PCT,
    is_focused: bool = False,
) -> tuple[int, int, int, int]:
    """Compute identical viewport (vp_w, vp_h) and centered image (img_w, img_h) in CSS pixels."""
    rows, cols = slice_shape
    scale = float(np.clip(zoom_pct, MIN_ZOOM_PCT, MAX_ZOOM_PCT)) / 100.0
    base_w = 560 if is_focused else 390
    base_max_img_h = 460 if is_focused else 310

    max_img_w = max(140, int(round(base_w * scale)) - 18)
    max_img_h = max(120, int(round(base_max_img_h * scale)))

    phys_ratio = max((rows * aspect) / max(cols, 1), 0.1)
    img_w = max_img_w
    img_h = int(round(img_w * phys_ratio))
    if img_h > max_img_h:
        img_h = max_img_h
        img_w = max(80, int(round(img_h / phys_ratio)))

    min_vp_w = int(round((380 if is_focused else 305) * scale))
    vp_w = max(min_vp_w, img_w + 18)
    title_bar_px = 30
    bottom_pad_px = 8
    vp_h = img_h + title_bar_px + bottom_pad_px
    return vp_w, vp_h, img_w, img_h


def render_single_viewport(
    sl_img: np.ndarray,
    sl_pred: np.ndarray,
    sl_gt: np.ndarray,
    sl_ent: np.ndarray,
    aspect: float,
    plane: str,
    vmin: float,
    vmax: float,
    viewport_kind: str,
    title: str,
    overlay_opacity: float = 0.32,
    show_contours: bool = True,
    smooth_display: bool = True,
    eval_mode: str = "Ref contours",
    uncertainty_view: str = "Heatmap over MRI",
    uncertainty_cmap: str = "plasma",
    uncertainty_opacity: float = 0.80,
    viewport_px: tuple[int, int, int, int] | None = None,
) -> plt.Figure:
    """Render one synchronized full-brain workstation viewport on dark charcoal canvas."""
    if viewport_kind not in {"mri", "seg", "uncertainty", "eval"}:
        raise ValueError(f"Unknown viewport_kind: {viewport_kind}")

    xl, xr, yb, yt = PLANE_CONFIG[plane]["labels"]
    img_interp = "bilinear" if smooth_display else "nearest"

    if viewport_px is None:
        viewport_px = compute_viewport_dimensions(sl_img.shape, aspect)

    vp_w, vp_h, img_w, img_h = viewport_px
    fig_size = (vp_w / 72.0, vp_h / 72.0)
    fig = plt.figure(figsize=fig_size, facecolor=VIEWPORT_BG, dpi=VIEWPORT_DPI)
    ax_w = img_w / vp_w
    ax_h = img_h / vp_h
    ax_left = (1.0 - ax_w) / 2.0
    ax_bottom = 8.0 / vp_h
    ax = fig.add_axes([ax_left, ax_bottom, ax_w, ax_h])
    fig.text(
        0.5,
        1.0 - (15.0 / vp_h),
        title,
        ha="center",
        va="center",
        color=BRAND_WARM_IVORY,
        fontsize=10.5,
        fontweight="bold",
    )

    fig.patch.set_edgecolor(VIEWPORT_BORDER)
    fig.patch.set_linewidth(1.5)
    ax.set_facecolor("#000000")
    ax.set_anchor("C")

    if viewport_kind == "uncertainty" and uncertainty_view == "Entropy only":
        ax.imshow(
            sl_ent,
            cmap=uncertainty_cmap,
            origin="lower",
            aspect=aspect,
            vmin=0.0,
            vmax=1.0,
            interpolation="nearest",
        )
    else:
        ax.imshow(
            sl_img,
            cmap="gray",
            origin="lower",
            aspect=aspect,
            vmin=vmin,
            vmax=vmax,
            interpolation=img_interp,
        )

        if viewport_kind == "seg":
            pred_fg = sl_pred > 0
            seg_rgba = np.zeros((*sl_pred.shape, 4), dtype=np.float32)
            seg_rgba[pred_fg] = [*RGB_CYAN, overlay_opacity]
            ax.imshow(seg_rgba, origin="lower", aspect=aspect, interpolation="nearest")
            if show_contours and np.any(pred_fg):
                ax.contour(
                    pred_fg.astype(float),
                    levels=[0.5],
                    colors=[COLOR_PRED_CYAN],
                    linewidths=1.35,
                    origin="lower",
                )

        elif viewport_kind == "uncertainty":
            # Smoothly taper alpha on low-entropy parenchyma so FLAIR anatomy remains crisp.
            scaled_alpha = np.clip(sl_ent / 0.25, 0.15, 1.0) * float(uncertainty_opacity)
            alpha_map = np.where(sl_ent >= 0.05, scaled_alpha, 0.0).astype(np.float32)
            ax.imshow(
                sl_ent,
                cmap=uncertainty_cmap,
                origin="lower",
                aspect=aspect,
                vmin=0.0,
                vmax=1.0,
                alpha=alpha_map,
                interpolation="nearest",
            )

        elif viewport_kind == "eval":
            if eval_mode == "Ref contours":
                pred_fg = sl_pred > 0
                gt_fg = sl_gt > 0
                seg_rgba = np.zeros((*sl_pred.shape, 4), dtype=np.float32)
                seg_rgba[pred_fg] = [*RGB_CYAN, overlay_opacity * 0.85]
                ax.imshow(seg_rgba, origin="lower", aspect=aspect, interpolation="nearest")
                if np.any(gt_fg):
                    ax.contour(
                        gt_fg.astype(float),
                        levels=[0.5],
                        colors=[COLOR_GT_YELLOW],
                        linewidths=1.45,
                        origin="lower",
                    )
            else:
                err_rgba = compute_error_overlay(
                    sl_pred,
                    sl_gt,
                    opacity=overlay_opacity,
                )
                ax.imshow(err_rgba, origin="lower", aspect=aspect, interpolation="nearest")

    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_edgecolor(VIEWPORT_BORDER)

    orient_box = {"facecolor": "#0E0F12", "alpha": 0.86, "edgecolor": "none", "pad": 1.7}
    for pos, label, va, ha in (
        ((0.025, 0.5), xl, "center", "left"),
        ((0.975, 0.5), xr, "center", "right"),
        ((0.5, 0.03), yb, "bottom", "center"),
        ((0.5, 0.97), yt, "top", "center"),
    ):
        ax.text(
            pos[0],
            pos[1],
            label,
            transform=ax.transAxes,
            color=BRAND_WARM_IVORY,
            fontsize=8.8,
            fontweight="bold",
            va=va,
            ha=ha,
            bbox=orient_box,
        )

    return fig


def render_viewport_png(
    *,
    sl_img: np.ndarray,
    sl_pred: np.ndarray,
    sl_gt: np.ndarray,
    sl_ent: np.ndarray,
    aspect: float,
    plane: str,
    vmin: float,
    vmax: float,
    viewport_kind: str,
    title: str,
    viewport_px: tuple[int, int, int, int],
    overlay_opacity: float = 0.32,
    show_contours: bool = True,
    smooth_display: bool = True,
    eval_mode: str = "Ref contours",
    uncertainty_view: str = "Heatmap over MRI",
    uncertainty_cmap: str = "plasma",
    uncertainty_opacity: float = 0.80,
) -> bytes:
    """Render viewport to exact-pixel PNG bytes for crisp 2:1 Retina display."""
    fig = render_single_viewport(
        sl_img=sl_img,
        sl_pred=sl_pred,
        sl_gt=sl_gt,
        sl_ent=sl_ent,
        aspect=aspect,
        plane=plane,
        vmin=vmin,
        vmax=vmax,
        viewport_kind=viewport_kind,
        title=title,
        overlay_opacity=overlay_opacity,
        show_contours=show_contours,
        smooth_display=smooth_display,
        eval_mode=eval_mode,
        uncertainty_view=uncertainty_view,
        uncertainty_cmap=uncertainty_cmap,
        uncertainty_opacity=uncertainty_opacity,
        viewport_px=viewport_px,
    )
    buf = io.BytesIO()
    fig.savefig(
        buf, format="png", dpi=VIEWPORT_DPI, facecolor=VIEWPORT_BG, edgecolor=VIEWPORT_BORDER
    )
    plt.close(fig)
    return buf.getvalue()


def format_p_value(p_value: float | None) -> str:
    """Format correlation p-values cleanly without misleading rounded zero."""
    if p_value is None:
        return "Unavailable"
    val = float(p_value)
    if val < 0.001:
        return f"p < 0.001 ({val:.2e})"
    return f"p = {val:.4f}"


def render_entropy_colorbar_png(cmap_name: str = "plasma", width_px: int = 600) -> bytes:
    """Render a shared horizontal fixed 0.0-1.0 entropy colorbar matching dark viewports."""
    bar_w = max(320, int(width_px))
    bar_h = 52
    fig = plt.figure(figsize=(bar_w / 72.0, bar_h / 72.0), facecolor=VIEWPORT_BG, dpi=VIEWPORT_DPI)
    fig.patch.set_edgecolor(VIEWPORT_BORDER)
    fig.patch.set_linewidth(1.5)

    cax = fig.add_axes([0.06, 0.52, 0.88, 0.22])
    cb = ColorbarBase(
        cax,
        cmap=plt.get_cmap(cmap_name),
        norm=Normalize(vmin=0.0, vmax=1.0),
        orientation="horizontal",
    )
    cb.set_ticks([0.0, 0.25, 0.50, 0.75, 1.0])
    cb.set_ticklabels(["0.00", "0.25", "0.50", "0.75", "1.00"])
    cb.ax.tick_params(colors=BRAND_WARM_IVORY, labelsize=8.2, length=3, pad=2)
    cb.outline.set_edgecolor("#444750")
    fig.text(
        0.5,
        0.86,
        "Normalized predictive entropy (fixed scale: 0.00 to 1.00)",
        ha="center",
        va="center",
        color=BRAND_WARM_IVORY,
        fontsize=8.8,
        fontweight="bold",
    )

    buf = io.BytesIO()
    fig.savefig(
        buf, format="png", dpi=VIEWPORT_DPI, facecolor=VIEWPORT_BG, edgecolor=VIEWPORT_BORDER
    )
    plt.close(fig)
    return buf.getvalue()


def _render_swatch_legend(
    eval_mode: str,
    show_uncertainty: bool = True,
    uncertainty_cmap: str = "plasma",
) -> None:
    """Render a visual color-swatch legend matching the vivid medical palette."""
    items: list[tuple[str, str, str]] = [
        (COLOR_PRED_CYAN, "Whole Tumour (pred)", "solid"),
    ]
    if eval_mode == "Ref contours":
        items.append((COLOR_GT_YELLOW, "Ground truth contour (eval-only)", "outline"))
    else:
        items.extend(
            [
                (COLOR_TP_EMERALD, "True positive (eval-only)", "solid"),
                (COLOR_FP_BLUE, "False positive (eval-only)", "solid"),
                (COLOR_FN_PINK, "False negative (eval-only)", "solid"),
            ]
        )

    swatches_html = []
    for color, label, style_kind in items:
        if style_kind == "outline":
            box_css = (
                f"width:12px;height:12px;border:2px solid {color};"
                "background:#16171A;border-radius:2px;display:inline-block;"
            )
        else:
            box_css = (
                f"width:12px;height:12px;background:{color};"
                "border:1px solid rgba(28,9,8,0.28);border-radius:2px;display:inline-block;"
            )
        swatches_html.append(
            "<span style='display:inline-flex;align-items:center;gap:6px;margin-right:14px;"
            "margin-bottom:4px;'>"
            f"<span style='{box_css}'></span>"
            f"<span>{label}</span>"
            "</span>"
        )

    if show_uncertainty:
        grad = CMAP_GRADIENTS.get(uncertainty_cmap, CMAP_GRADIENTS["plasma"])
        grad_css = (
            f"width:48px;height:12px;border-radius:2px;display:inline-block;background:{grad};"
            "border:1px solid rgba(28,9,8,0.2);"
        )
        swatches_html.append(
            "<span style='display:inline-flex;align-items:center;gap:6px;margin-right:8px;"
            "margin-bottom:4px;'>"
            f"<span style='{grad_css}'></span>"
            "<span>Normalized entropy (fixed 0.0 to 1.0)</span>"
            "</span>"
        )

    st.html(
        "<div style='display:flex;flex-wrap:wrap;align-items:center;font-size:0.84rem;"
        f"color:{BRAND_DARK_ESPRESSO};background:{BRAND_WARM_IVORY};padding:0.45rem 0.75rem;"
        f"border:1px solid {BRAND_SOFT_STONE};border-radius:6px;margin-top:0.25rem;'>"
        + "".join(swatches_html)
        + "</div>"
    )


def _base_plotly_layout(
    title: str, x_title: str, y_title: str, height: int = 365
) -> dict[str, Any]:
    """Consistent light-surface scientific Plotly layout with high-contrast labels."""
    return {
        "title": {"text": title, "font": {"color": BRAND_DARK_ESPRESSO, "size": 15}},
        "xaxis": {
            "title": {"text": x_title, "font": {"color": BRAND_DARK_ESPRESSO, "size": 12}},
            "tickfont": {"color": BRAND_DARK_ESPRESSO, "size": 11},
            "gridcolor": BRAND_SOFT_STONE,
            "linecolor": BRAND_SOFT_STONE,
        },
        "yaxis": {
            "title": {"text": y_title, "font": {"color": BRAND_DARK_ESPRESSO, "size": 12}},
            "tickfont": {"color": BRAND_DARK_ESPRESSO, "size": 11},
            "gridcolor": BRAND_SOFT_STONE,
            "linecolor": BRAND_SOFT_STONE,
        },
        "paper_bgcolor": "#FFFFFF",
        "plot_bgcolor": "#FFFFFF",
        "font": {"color": BRAND_DARK_ESPRESSO},
        "legend": {
            "orientation": "h",
            "yanchor": "bottom",
            "y": 1.02,
            "xanchor": "left",
            "x": 0,
            "font": {"color": BRAND_DARK_ESPRESSO, "size": 11},
        },
        "margin": {"l": 56, "r": 18, "t": 78, "b": 48},
        "height": height,
    }


def build_capture_chart(
    curve_df: pd.DataFrame,
    selected_pct: float,
    selected_sim: dict[str, Any],
    show_oracle: bool,
) -> go.Figure:
    """Create low-quality case capture rate comparison chart."""
    fig = go.Figure()

    unc_pct = curve_df["uncertainty_capture_rate"].fillna(0.0) * 100.0
    rnd_pct = curve_df["random_capture_rate"].fillna(0.0) * 100.0

    fig.add_trace(
        go.Scatter(
            x=curve_df["review_capacity_pct"],
            y=unc_pct,
            mode="lines+markers",
            name="Uncertainty ranking",
            line={"color": COLOR_PETROL_BLUE, "width": 2.6},
            marker={"size": 4},
            hovertemplate=(
                "Budget: %{x:.1f}%<br>Captured: %{y:.1f}%<extra>Uncertainty ranking</extra>"
            ),
        )
    )
    fig.add_trace(
        go.Scatter(
            x=curve_df["review_capacity_pct"],
            y=rnd_pct,
            mode="lines",
            name="Random review (expected)",
            line={"color": BRAND_WARM_TAUPE, "width": 2.0, "dash": "dash"},
            hovertemplate=(
                "Budget: %{x:.1f}%<br>Expected captured: %{y:.1f}%<extra>Random baseline</extra>"
            ),
        )
    )

    if show_oracle:
        ora_pct = curve_df["oracle_capture_rate"].fillna(0.0) * 100.0
        fig.add_trace(
            go.Scatter(
                x=curve_df["review_capacity_pct"],
                y=ora_pct,
                mode="lines",
                name="Oracle upper bound (eval-only)",
                line={"color": COLOR_SAGE_GREEN, "width": 2.0, "dash": "dot"},
                hovertemplate=(
                    "Budget: %{x:.1f}%<br>Oracle: %{y:.1f}%<extra>Oracle (eval-only)</extra>"
                ),
            )
        )

    fig.add_vline(
        x=selected_pct,
        line_width=1.5,
        line_dash="dot",
        line_color=BRAND_BURGUNDY,
    )

    if selected_sim["capture_rate"] is not None:
        sel_y = selected_sim["capture_rate"] * 100.0
        fig.add_trace(
            go.Scatter(
                x=[selected_pct],
                y=[sel_y],
                mode="markers+text",
                name="Selected budget",
                marker={"color": BRAND_BURGUNDY, "size": 9},
                text=[f"{sel_y:.0f}% at {selected_pct:.0f}%"],
                textposition="top left",
                showlegend=False,
            )
        )

    layout = _base_plotly_layout(
        "Low-quality case capture by review budget",
        "Review capacity (% of cases flagged)",
        "Low-quality cases captured (%)",
        height=365,
    )
    layout["xaxis"]["range"] = [0, 100]
    layout["yaxis"]["range"] = [0, 106]
    fig.update_layout(**layout)
    return fig


def build_risk_coverage_chart(
    rc_df: pd.DataFrame,
    selected_sim: dict[str, Any],
    show_oracle: bool,
) -> go.Figure:
    """Create risk-coverage chart (unreviewed fraction vs mean segmentation error)."""
    valid_rc = rc_df[rc_df["n_unreviewed"] > 0].copy()
    fig = go.Figure()

    fig.add_trace(
        go.Scatter(
            x=valid_rc["coverage_pct"],
            y=valid_rc["uncertainty_risk"],
            mode="lines+markers",
            name="Uncertainty ranking",
            line={"color": COLOR_TERRACOTTA, "width": 2.6},
            marker={"size": 4},
            hovertemplate=(
                "Unreviewed coverage: %{x:.1f}%<br>"
                "Mean error: %{y:.4f}<extra>Uncertainty ranking</extra>"
            ),
        )
    )
    fig.add_trace(
        go.Scatter(
            x=valid_rc["coverage_pct"],
            y=valid_rc["random_risk"],
            mode="lines",
            name="Random review (expected)",
            line={"color": BRAND_WARM_TAUPE, "width": 2.0, "dash": "dash"},
            hovertemplate=(
                "Unreviewed coverage: %{x:.1f}%<br>"
                "Mean error: %{y:.4f}<extra>Random baseline</extra>"
            ),
        )
    )

    if show_oracle:
        fig.add_trace(
            go.Scatter(
                x=valid_rc["coverage_pct"],
                y=valid_rc["oracle_risk"],
                mode="lines",
                name="Oracle upper bound (eval-only)",
                line={"color": COLOR_SAGE_GREEN, "width": 2.0, "dash": "dot"},
                hovertemplate=(
                    "Unreviewed coverage: %{x:.1f}%<br>"
                    "Mean error: %{y:.4f}<extra>Oracle (eval-only)</extra>"
                ),
            )
        )

    if selected_sim["n_unreviewed"] > 0 and selected_sim["mean_unreviewed_error"] is not None:
        cov_pct = (selected_sim["n_unreviewed"] / selected_sim["n_total"]) * 100.0
        fig.add_trace(
            go.Scatter(
                x=[cov_pct],
                y=[selected_sim["mean_unreviewed_error"]],
                mode="markers",
                marker={"color": BRAND_BURGUNDY, "size": 9},
                name="Selected coverage",
                showlegend=False,
            )
        )

    layout = _base_plotly_layout(
        "Risk-coverage curve (unreviewed error)",
        "Coverage (% of cases left unreviewed)",
        "Mean error (1 - Whole Tumour Dice) in unreviewed cases",
        height=365,
    )
    layout["xaxis"]["range"] = [0, 102]
    layout["yaxis"]["rangemode"] = "tozero"
    fig.update_layout(**layout)
    return fig


def build_uncertainty_scatter_chart(df: pd.DataFrame, dice_cutoff: float) -> go.Figure:
    """Plot case-level predictive uncertainty vs observed segmentation error."""
    error_cutoff = 1.0 - dice_cutoff
    fig = go.Figure()

    for flag, name, color in (
        (False, "Above cutoff", COLOR_PETROL_BLUE),
        (True, "Experimental low-quality", COLOR_TERRACOTTA),
    ):
        sub = df[df["is_low_quality"] == flag]
        if sub.empty:
            continue
        fig.add_trace(
            go.Scatter(
                x=sub["uncertainty_score"],
                y=sub["segmentation_error"],
                mode="markers",
                name=name,
                marker={"color": color, "size": 9, "opacity": 0.88},
                text=sub["case_id"],
                customdata=np.stack(
                    [sub["mean_dice"], sub["review_rank"]],
                    axis=-1,
                ),
                hovertemplate=(
                    "<b>%{text}</b> (Rank #%{customdata[1]})<br>"
                    "Uncertainty: %{x:.4f}<br>"
                    "Error (1 - Dice): %{y:.4f}<br>"
                    "Whole Tumour Dice: %{customdata[0]:.4f}<extra></extra>"
                ),
            )
        )

    fig.add_hline(
        y=error_cutoff,
        line_dash="dash",
        line_color=BRAND_BURGUNDY,
        annotation_text=f"Validation Q1 error cutoff ({error_cutoff:.3f})",
        annotation_position="top left",
    )

    layout = _base_plotly_layout(
        "Case uncertainty vs observed error (eval-only)",
        "Case predictive uncertainty (dilated FG entropy)",
        "Segmentation error (1 - Whole Tumour Dice)",
        height=360,
    )
    layout["yaxis"]["rangemode"] = "tozero"
    fig.update_layout(**layout)
    return fig


def build_dice_distribution_chart(df: pd.DataFrame, dice_cutoff: float) -> go.Figure:
    """Plot histogram of frozen test Whole Tumour Dice with cutoff marker."""
    fig = go.Figure()
    fig.add_trace(
        go.Histogram(
            x=df["mean_dice"],
            nbinsx=14,
            marker_color=COLOR_MUTED_TEAL,
            marker_line_color="#FFFFFF",
            marker_line_width=1,
            name="Test cases",
        )
    )
    fig.add_vline(
        x=dice_cutoff,
        line_dash="dash",
        line_color=COLOR_TERRACOTTA,
        annotation_text=f"Val Q1 cutoff ({dice_cutoff:.3f})",
        annotation_position="top left",
    )
    layout = _base_plotly_layout(
        "Frozen test Whole Tumour Dice distribution",
        "Whole Tumour Dice",
        "Case count",
        height=360,
    )
    fig.update_layout(**layout)
    return fig


def build_training_history_chart(history: dict[str, Any]) -> go.Figure:
    """Plot training/validation loss and validation Whole Tumour Dice across epochs."""
    ep_df = pd.DataFrame(history.get("epochs", []))
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=ep_df["epoch"],
            y=ep_df["val_mean_dice"],
            mode="lines+markers",
            name="Validation Whole Tumour Dice",
            line={"color": COLOR_MUTED_TEAL, "width": 2.4},
        )
    )
    fig.add_trace(
        go.Scatter(
            x=ep_df["epoch"],
            y=ep_df["train_loss"],
            mode="lines",
            name="Training DiceCE loss",
            line={"color": COLOR_PETROL_BLUE, "width": 1.8, "dash": "dot"},
        )
    )
    fig.add_trace(
        go.Scatter(
            x=ep_df["epoch"],
            y=ep_df["val_loss"],
            mode="lines",
            name="Validation DiceCE loss",
            line={"color": COLOR_TERRACOTTA, "width": 1.8, "dash": "dash"},
        )
    )
    layout = _base_plotly_layout(
        "Training and validation progression",
        "Epoch",
        "Metric / loss value",
        height=340,
    )
    layout["yaxis"]["rangemode"] = "tozero"
    layout["margin"]["t"] = 96
    fig.update_layout(**layout)
    return fig


def _render_header(
    mode_cfg: dict[str, Any],
    viewer_count: int,
    total_cases: int,
) -> None:
    """Render compact Burgundy product header and concise disclosure strip."""
    box_style = (
        f"background:{BRAND_BURGUNDY}; color:{BRAND_CANVAS}; "
        "padding:0.95rem 1.3rem; border-radius:6px; margin-bottom:0.55rem;"
    )
    title_style = "font-size:1.42rem; font-weight:700; letter-spacing:-0.01em; line-height:1.2;"
    sub_style = f"font-size:0.93rem; font-weight:500; color:{BRAND_WARM_IVORY}; margin-top:0.12rem;"
    desc_style = f"font-size:0.84rem; color:{BRAND_WARM_IVORY}; opacity:0.92; margin-top:0.25rem;"
    st.html(
        f"""
        <div style="{box_style}">
            <div style="{title_style}">ScanMagnify</div>
            <div style="{sub_style}">Medical imaging quality intelligence</div>
            <div style="{desc_style}">
                Explore 3D full-brain FLAIR MRI tumour segmentation, predictive uncertainty, and
                research quality review priorities.
            </div>
        </div>
        """
    )

    if mode_cfg["mode"] == "demo":
        mode_text = (
            f"Public demonstration using precomputed research examples ({viewer_count} viewable "
            f"full-brain FLAIR MRI volumes from {total_cases} frozen test cases; "
            "no live model inference)."
        )
    else:
        mode_text = (
            f"Research benchmark - frozen internal evaluation ({total_cases} full-brain "
            "FLAIR MRI volumes)."
        )

    st.caption(
        "**Research prototype. Not for diagnosis or clinical decision-making.** "
        f"| Mode: {mode_text}"
    )


def _sync_slice_default(case_df: pd.DataFrame, case_id: str, plane: str) -> None:
    """Update slice index to prediction-derived centroid when case or plane changes."""
    row = case_df.loc[case_df["case_id"] == case_id].iloc[0]
    col_key = PLANE_CONFIG[plane]["col_key"]
    st.session_state["viewer_slice_slider"] = int(row[col_key])


def _jump_to_case(case_id: str) -> None:
    """Callback to switch active viewer case and reset slice to its predicted centroid."""
    st.session_state["viewer_case_id"] = case_id
    st.session_state["_viewer_ctx"] = None


def _reset_zoom() -> None:
    """Reset synchronized workstation display magnification to default 100%."""
    st.session_state["viewer_zoom_pct"] = DEFAULT_ZOOM_PCT


def main() -> None:
    st.set_page_config(
        page_title="ScanMagnify - Medical Imaging Quality Intelligence",
        page_icon=":material/radiology:",
        layout="wide",
    )

    try:
        mode_cfg = resolve_artifact_config()
        summary, df, viewer_arrays, history = get_cached_artifacts(str(mode_cfg["data_dir"]))
    except Exception as exc:
        st.error(f"Unable to load ScanMagnify artifacts: {exc}")
        st.stop()

    viewer_df = df[df["in_viewer"]].copy() if "in_viewer" in df.columns else df.copy()
    viewer_ids = viewer_df["case_id"].tolist()

    _render_header(mode_cfg, viewer_count=len(viewer_ids), total_cases=len(df))

    test_metrics = summary["test_metrics"]
    fd_metrics = summary["failure_detection"]
    split_counts = summary.get("split_counts", {})
    dice_cutoff = float(summary["frozen_low_quality_dice_threshold"])

    if "review_capacity_pct" not in st.session_state:
        st.session_state["review_capacity_pct"] = 20
    if "viewer_zoom_pct" not in st.session_state:
        st.session_state["viewer_zoom_pct"] = DEFAULT_ZOOM_PCT

    sim_active = simulate_review_policy(df, float(st.session_state["review_capacity_pct"]))
    sim_20 = simulate_review_policy(df, review_capacity_pct=20.0)

    # ------------------------------------------------------------------
    # Section 1 - Quality overview & core scientific insight
    # ------------------------------------------------------------------
    st.subheader("Quality overview")
    cap_rate_pct = (
        (sim_active["capture_rate"] * 100.0) if sim_active["capture_rate"] is not None else 0.0
    )
    cap_val = (
        f"{sim_active['low_quality_captured']} / "
        f"{sim_active['low_quality_total']} ({cap_rate_pct:.0f}%)"
    )
    with st.grid(4, min_column_width=190):
        st.metric(
            "Evaluated MRI cases",
            f"{test_metrics['n_cases']}",
            border=True,
            height="stretch",
            help="Frozen internal test subset from MSD Task01 BrainTumour (FLAIR only).",
        )
        st.metric(
            "Mean Whole Tumour Dice",
            f"{test_metrics['mean_foreground_dice']:.3f}",
            border=True,
            height="stretch",
            help=(
                "Mean binary Whole Tumour Dice "
                "(union of edema, non-enhancing, and enhancing tumour)."
            ),
        )
        st.metric(
            "Low-quality cases",
            f"{fd_metrics['low_quality_count']} / {test_metrics['n_cases']}",
            border=True,
            height="stretch",
            help=(
                f"Experimental low-quality cases below frozen validation Q1 Dice cutoff "
                f"({dice_cutoff:.3f}). Research benchmark only."
            ),
        )
        st.metric(
            f"Captured at {st.session_state['review_capacity_pct']}% review",
            cap_val,
            border=True,
            height="stretch",
            help=(
                "Low-quality cases captured at the requested capacity "
                f"(actual integer workload: {sim_active['n_reviewed']} of "
                f"{sim_active['n_total']} volumes, {sim_active['review_workload_pct']:.1f}%)."
            ),
        )

    hd95_str = (
        f"{test_metrics['hd95_mean_valid_mm']:.3f} mm"
        if test_metrics.get("hd95_mean_valid_mm") is not None
        else "Unavailable"
    )
    rho_str = (
        f"{fd_metrics['spearman_rho']:.4f}"
        if fd_metrics.get("spearman_rho") is not None
        else "Unavailable"
    )
    p_formatted = format_p_value(fd_metrics.get("spearman_p_value"))
    auroc_kf = (
        f"{fd_metrics['auroc']:.3f}" if fd_metrics.get("auroc") is not None else "Unavailable"
    )
    st.markdown(
        f"**Key finding (exploratory internal benchmark):** On the {test_metrics['n_cases']} "
        f"frozen Task01 full-brain FLAIR test volumes, mean Whole Tumour Dice is "
        f"**{test_metrics['mean_foreground_dice']:.4f}** (mean valid HD95 **{hd95_str}**). "
        "Single-pass predictive entropy shows Spearman error correlation "
        f"**rho = {rho_str}** ({p_formatted}, failure-detection AUROC **{auroc_kf}**); at a "
        f"requested 20% review budget (actual integer workload: **{sim_20['n_reviewed']} of "
        f"{sim_20['n_total']}** volumes, {sim_20['review_workload_pct']:.1f}%), uncertainty "
        f"ranking flags **{sim_20['low_quality_captured']} of {sim_20['low_quality_total']}** "
        f"low-quality cases vs **{sim_20['expected_random_captured']:.2f}** expected randomly."
    )

    # ------------------------------------------------------------------
    # Section 2 - 2x2 Full-Brain Medical Imaging Workstation
    # ------------------------------------------------------------------
    st.subheader("Medical imaging workstation")

    case_labels = {
        row["case_id"]: (
            f"Rank #{int(row['review_rank']):02d} | {row['case_id']} | "
            f"Unc {row['uncertainty_score']:.3f} | Dice {row['mean_dice']:.3f}"
        )
        for _, row in viewer_df.iterrows()
    }

    with st.container(border=True):
        tb_row1 = st.columns([2.35, 1.2, 0.75], vertical_alignment="bottom")
        with tb_row1[0]:
            selected_case = st.selectbox(
                "Benchmark case (ordered by review rank)",
                options=viewer_ids,
                format_func=lambda cid: case_labels[cid],
                key="viewer_case_id",
            )
        with tb_row1[1]:
            plane = st.segmented_control(
                "Plane",
                options=["Axial", "Coronal", "Sagittal"],
                default="Axial",
                selection_mode="single",
                key="viewer_plane",
            )
            if plane is None:
                plane = "Axial"
        with tb_row1[2]:
            with st.popover("Display", icon=":material/tune:", width="stretch"):
                window_preset = st.selectbox(
                    "MRI intensity window (display only)",
                    options=WINDOW_PRESETS,
                    index=0,
                    key="viewer_window_preset",
                )
                custom_level = 0.5
                custom_width = 1.0
                if window_preset == "Custom":
                    w_cols = st.columns(2)
                    custom_level = w_cols[0].slider(
                        "Level (scaled FLAIR)", 0.0, 2.0, 0.5, 0.05, key="viewer_wl_level"
                    )
                    custom_width = w_cols[1].slider(
                        "Width (scaled FLAIR)", 0.2, 3.0, 1.0, 0.1, key="viewer_wl_width"
                    )
                frame_mode = st.segmented_control(
                    "Brain framing (display only)",
                    options=["Tight brain frame", "Full 240x240x155"],
                    default="Tight brain frame",
                    selection_mode="single",
                    key="viewer_frame_mode",
                )
                if frame_mode is None:
                    frame_mode = "Tight brain frame"
                tight_frame = frame_mode == "Tight brain frame"
                mri_render_mode = st.segmented_control(
                    "MRI rendering (display only)",
                    options=["Bilinear (display)", "Native pixels"],
                    default="Bilinear (display)",
                    selection_mode="single",
                    key="viewer_mri_render_mode",
                )
                if mri_render_mode is None:
                    mri_render_mode = "Bilinear (display)"
                smooth_display = mri_render_mode == "Bilinear (display)"
                show_contours = st.toggle(
                    "Vivid Whole Tumour contour",
                    value=True,
                    key="viewer_show_contours",
                )
                uncertainty_view = st.segmented_control(
                    "Uncertainty view",
                    options=["Heatmap over MRI", "Entropy only"],
                    default="Heatmap over MRI",
                    selection_mode="single",
                    key="viewer_unc_view",
                )
                if uncertainty_view is None:
                    uncertainty_view = "Heatmap over MRI"
                uncertainty_cmap = st.segmented_control(
                    "Uncertainty colormap",
                    options=list(UNCERTAINTY_CMAPS),
                    default="plasma",
                    selection_mode="single",
                    key="viewer_unc_cmap",
                )
                if uncertainty_cmap is None:
                    uncertainty_cmap = "plasma"
                uncertainty_opacity = st.slider(
                    "Uncertainty overlay opacity",
                    min_value=0.25,
                    max_value=1.0,
                    value=0.80,
                    step=0.05,
                    key="viewer_unc_opacity",
                )

        vol_img = viewer_arrays[f"{selected_case}__image"].astype(np.float32)
        axis_idx = PLANE_CONFIG[plane]["axis"]
        max_slice = int(vol_img.shape[axis_idx] - 1)

        prev_ctx = st.session_state.get("_viewer_ctx")
        cur_ctx = (selected_case, plane)
        if prev_ctx != cur_ctx or "viewer_slice_slider" not in st.session_state:
            _sync_slice_default(viewer_df, selected_case, plane)
            st.session_state["_viewer_ctx"] = cur_ctx
        st.session_state["viewer_slice_slider"] = int(
            np.clip(st.session_state["viewer_slice_slider"], 0, max_slice)
        )

        tb_row2 = st.columns([1.3, 1.15, 0.7, 1.05], vertical_alignment="bottom")
        with tb_row2[0]:
            slice_idx = st.slider(
                f"Synchronized {plane.lower()} slice",
                min_value=0,
                max_value=max_slice,
                key="viewer_slice_slider",
            )
        with tb_row2[1]:
            zoom_pct = st.slider(
                "Zoom (%)",
                min_value=MIN_ZOOM_PCT,
                max_value=MAX_ZOOM_PCT,
                step=5,
                key="viewer_zoom_pct",
                help="Synchronized display magnification across all viewports (50% to 150%).",
            )
        with tb_row2[2]:
            st.button(
                "Reset zoom",
                icon=":material/zoom_out_map:",
                on_click=_reset_zoom,
                width="stretch",
                help="Reset display magnification to 100%.",
            )
        with tb_row2[3]:
            overlay_opacity = st.slider(
                "Mask opacity",
                min_value=0.0,
                max_value=1.0,
                value=0.32,
                step=0.05,
                key="viewer_opacity",
            )

        illustrative_items = [
            item
            for item in summary.get("illustrative_cases", [])
            if item.get("case_id") in viewer_ids
        ]
        tb_row3 = st.columns([1.85, 1.55], vertical_alignment="bottom")
        with tb_row3[0]:
            layout_mode = st.segmented_control(
                "Viewport layout",
                options=["2x2 Grid", "Focus: Seg", "Focus: Unc", "Focus: Eval"],
                default="2x2 Grid",
                selection_mode="single",
                key="viewer_layout_mode",
            )
            if layout_mode is None:
                layout_mode = "2x2 Grid"
        with tb_row3[1]:
            eval_mode = st.segmented_control(
                "4th viewport (eval-only)",
                options=list(EVAL_VIEW_MODES),
                default="Ref contours",
                selection_mode="single",
                key="viewer_eval_mode",
            )
            if eval_mode is None:
                eval_mode = "Ref contours"

        if illustrative_items:
            st.caption("Illustrative examples (deliberately selected, not random):")
            with st.container(horizontal=True, vertical_alignment="center"):
                for item in illustrative_items:
                    cid = str(item["case_id"])
                    st.button(
                        str(item["button_label"]),
                        key=f"jump_{item['role']}_{cid}",
                        on_click=_jump_to_case,
                        args=(cid,),
                    )

    case_row = viewer_df.loc[viewer_df["case_id"] == selected_case].iloc[0]
    safeguard_text = "Triggered" if bool(case_row["is_empty_prediction"]) else "Not triggered"
    spacing_arr = viewer_arrays[f"{selected_case}__spacing"]
    vol_dims = " x ".join(str(d) for d in vol_img.shape)
    case_hd = case_row.get("hd95_mm")
    hd_case_str = (
        "Undefined" if (case_hd is None or pd.isna(case_hd)) else f"{float(case_hd):.2f} mm"
    )
    st.markdown(
        f"**Case:** `{selected_case}` (FLAIR) | **Rank:** #{int(case_row['review_rank'])} of "
        f"{len(df)} | **Uncertainty:** {case_row['uncertainty_score']:.4f} | "
        f"**Safeguard:** {safeguard_text} | "
        f"**Eval-only WT Dice:** {case_row['mean_dice']:.4f} (HD95 {hd_case_str}) | "
        f"**Volume:** {vol_dims} ({float(spacing_arr[0]):.1f} mm iso) | "
        f"**Display:** {plane} #{slice_idx}, Zoom {zoom_pct}%"
    )

    sl_img, sl_pred, sl_gt, sl_ent, aspect = extract_slice_bundle(
        viewer_arrays,
        selected_case,
        plane,
        slice_idx,
        tight_frame=tight_frame,
    )
    vmin, vmax = compute_display_window(
        vol_img,
        preset=window_preset,
        custom_level=custom_level,
        custom_width=custom_width,
    )

    eval_titles = {
        "Ref contours": "Eval-only: reference contour",
        "Error map": "Eval-only: TP / FP / FN error",
    }
    viewport_specs = {
        "mri": ("mri", "Original FLAIR MRI"),
        "seg": ("seg", "Predicted Whole Tumour"),
        "uncertainty": ("uncertainty", "Predictive entropy"),
        "eval": ("eval", eval_titles[eval_mode]),
    }

    if layout_mode == "2x2 Grid":
        vp_dims = compute_viewport_dimensions(
            sl_img.shape,
            aspect,
            zoom_pct=int(zoom_pct),
            is_focused=False,
        )
        vp_w = vp_dims[0]
        grid_w = min(1280, (2 * vp_w) + 16)
        order = ("mri", "seg", "uncertainty", "eval")
        with st.container(horizontal_alignment="center"):
            with st.container(width=grid_w):
                with st.grid(2, min_column_width=min(vp_w, 300), gap="small"):
                    for key in order:
                        v_kind, v_title = viewport_specs[key]
                        png_bytes = render_viewport_png(
                            sl_img=sl_img,
                            sl_pred=sl_pred,
                            sl_gt=sl_gt,
                            sl_ent=sl_ent,
                            aspect=aspect,
                            plane=plane,
                            vmin=vmin,
                            vmax=vmax,
                            viewport_kind=v_kind,
                            title=v_title,
                            viewport_px=vp_dims,
                            overlay_opacity=overlay_opacity,
                            show_contours=show_contours,
                            smooth_display=smooth_display,
                            eval_mode=eval_mode,
                            uncertainty_view=uncertainty_view,
                            uncertainty_cmap=uncertainty_cmap,
                            uncertainty_opacity=uncertainty_opacity,
                        )
                        st.image(
                            png_bytes,
                            width=vp_w,
                            alt=f"{v_title} ({plane} #{slice_idx}) for {selected_case}.",
                        )
                cbar_w = min(grid_w, 640)
                cbar_png = render_entropy_colorbar_png(cmap_name=uncertainty_cmap, width_px=cbar_w)
                with st.container(horizontal_alignment="center"):
                    st.image(
                        cbar_png,
                        width=cbar_w,
                        alt="Normalized predictive entropy colorbar fixed from 0.00 to 1.00.",
                    )
            with st.container(width=min(1000, max(grid_w, 880))):
                _render_swatch_legend(
                    eval_mode=eval_mode,
                    show_uncertainty=True,
                    uncertainty_cmap=uncertainty_cmap,
                )
    else:
        focus_map = {
            "Focus: Seg": "seg",
            "Focus: Unc": "uncertainty",
            "Focus: Eval": "eval",
        }
        focus_key = focus_map[layout_mode]
        v_kind, v_title = viewport_specs[focus_key]
        vp_dims = compute_viewport_dimensions(
            sl_img.shape,
            aspect,
            zoom_pct=int(zoom_pct),
            is_focused=True,
        )
        vp_w = vp_dims[0]
        png_bytes = render_viewport_png(
            sl_img=sl_img,
            sl_pred=sl_pred,
            sl_gt=sl_gt,
            sl_ent=sl_ent,
            aspect=aspect,
            plane=plane,
            vmin=vmin,
            vmax=vmax,
            viewport_kind=v_kind,
            title=v_title,
            viewport_px=vp_dims,
            overlay_opacity=overlay_opacity,
            show_contours=show_contours,
            smooth_display=smooth_display,
            eval_mode=eval_mode,
            uncertainty_view=uncertainty_view,
            uncertainty_cmap=uncertainty_cmap,
            uncertainty_opacity=uncertainty_opacity,
        )
        with st.container(horizontal_alignment="center"):
            st.image(
                png_bytes,
                width=vp_w,
                alt=f"Focused {v_title} ({plane} #{slice_idx}) for {selected_case}.",
            )
            if focus_key == "uncertainty":
                cbar_w = min(vp_w, 560)
                cbar_png = render_entropy_colorbar_png(cmap_name=uncertainty_cmap, width_px=cbar_w)
                st.image(
                    cbar_png,
                    width=cbar_w,
                    alt="Normalized predictive entropy colorbar fixed from 0.00 to 1.00.",
                )
            with st.container(width=max(vp_w, 560)):
                _render_swatch_legend(
                    eval_mode=eval_mode,
                    show_uncertainty=(focus_key == "uncertainty"),
                    uncertainty_cmap=uncertainty_cmap,
                )

    with st.expander("Viewer notes and anatomical conventions", icon=":material/menu_book:"):
        st.markdown(
            "- **Full-brain FLAIR MRI (binary Whole Tumour):** Displays canonical RAS+ FLAIR "
            "volumes (`240 x 240 x 155`, `1.0 mm` isotropic in MSD Task01). Model outputs predict "
            "binary Whole Tumour only (union of edema, non-enhancing, and enhancing labels).\n"
            "- **Through-plane slice clarity:** Axial slices reflect primary in-plane anatomy; "
            "coronal and sagittal views may appear vertically softer when source clinical BraTS "
            "FLAIR acquisitions had thicker axial slice spacing resampled to `1.0 mm` isotropic.\n"
            "- **Display-only framing and zoom:** Tight brain framing trims unused black outer "
            "padding identically across all four viewports while keeping the full brain visible. "
            "`Zoom (%)` scales display presentation only without altering source MRI data.\n"
            "- **Nearest-neighbor overlays:** Categorical masks, contours, error maps, and "
            "predictive entropy arrays always use nearest-neighbor rendering on top of the "
            "selected grayscale MRI display mode.\n"
            "- **RAS+ orientation markers:** `L`/`R` (Left/Right), `P`/`A` (Posterior/Anterior), "
            "`I`/`S` (Inferior/Superior) verified from canonical NIfTI affines.\n"
            "- **Evaluation-only 4th viewport:** Reference tumour masks (yellow contour) and "
            "TP/FP/FN error maps are evaluation-only benchmark data and are never used for review "
            "prioritization."
        )

    # ------------------------------------------------------------------
    # Section 3 - Review capacity simulator
    # ------------------------------------------------------------------
    st.subheader("Human review capacity simulator")
    sim_ctrl = st.columns([2.4, 1.2, 1.2], vertical_alignment="bottom")
    with sim_ctrl[0]:
        capacity_pct = st.slider(
            "Review capacity (% of cases flagged by uncertainty ranking)",
            min_value=0,
            max_value=100,
            step=5,
            key="review_capacity_pct",
            help="20% is the predefined illustrative review budget; uses floor rounding.",
        )
    with sim_ctrl[1]:
        minutes_per_case = st.number_input(
            "Hypothetical review min/case",
            min_value=0.0,
            max_value=60.0,
            value=3.0,
            step=0.5,
            help=(
                "Optional hypothetical workload illustration only; not a measured clinical timing."
            ),
        )
    with sim_ctrl[2]:
        show_oracle = st.toggle(
            "Show eval-only oracle",
            value=False,
            help="Evaluation-only upper bound sorted by actual reference error (not deployable).",
        )

    sim_result = simulate_review_policy(
        df,
        review_capacity_pct=float(capacity_pct),
        minutes_per_case=float(minutes_per_case),
    )

    flagged_str = f"{sim_result['n_reviewed']} / {sim_result['n_total']}"
    with st.grid(4, min_column_width=190):
        st.metric(
            f"Cases flagged ({sim_result['review_workload_pct']:.1f}%)",
            flagged_str,
            border=True,
            height="stretch",
        )
        st.metric(
            "Low-quality captured",
            f"{sim_result['low_quality_captured']} / {sim_result['low_quality_total']}",
            border=True,
            height="stretch",
        )
        st.metric(
            "Low-quality left unreviewed",
            f"{sim_result['low_quality_unreviewed']}",
            border=True,
            height="stretch",
        )
        st.metric(
            "Random review expectation",
            f"{sim_result['expected_random_captured']:.2f} cases",
            border=True,
            height="stretch",
        )

    est_flag_min = sim_result["hypothetical_flagged_minutes"]
    est_all_min = sim_result["hypothetical_all_cases_minutes"]
    cap20_pct = (sim_20["capture_rate"] or 0.0) * 100.0
    rnd20_pct = (sim_20["expected_random_capture_rate"] or 0.0) * 100.0
    st.caption(
        f"Requested 20% review budget (actual integer workload: {sim_20['n_reviewed']} of "
        f"{sim_20['n_total']} volumes, {sim_20['review_workload_pct']:.1f}%): uncertainty ranking "
        f"captures {sim_20['low_quality_captured']} of {sim_20['low_quality_total']} "
        f"low-quality outputs ({cap20_pct:.1f}%) vs {sim_20['expected_random_captured']:.2f} "
        f"({rnd20_pct:.1f}%) expected under random selection, leaving "
        f"{sim_20['low_quality_unreviewed']} low-quality cases unreviewed. Hypothetical workload "
        f"estimate at {minutes_per_case:.1f} min/case: {est_flag_min:.1f} min flagged vs "
        f"{est_all_min:.1f} min for full manual review."
    )

    cap_curve = compute_review_capture_curve(df)
    rc_curve = compute_risk_coverage_curve(df)

    with st.grid(2, min_column_width=400):
        fig_cap = build_capture_chart(cap_curve, float(capacity_pct), sim_result, show_oracle)
        st.plotly_chart(
            fig_cap,
            width="stretch",
            alt=(
                "Line chart comparing low-quality case capture rate for uncertainty ranking "
                "versus random selection across review budgets."
            ),
        )
        fig_rc = build_risk_coverage_chart(rc_curve, sim_result, show_oracle)
        st.plotly_chart(
            fig_rc,
            width="stretch",
            alt=(
                "Risk-coverage chart showing mean segmentation error among unreviewed cases "
                "across coverage fractions."
            ),
        )

    st.caption(
        "Note: Flagging a case for review does not prove a human reviewer would correct the error, "
        "and reducing review volume is not clinically validated as safe."
    )

    # ------------------------------------------------------------------
    # Section 4 - Model performance and reliability
    # ------------------------------------------------------------------
    st.subheader("Model performance and reliability")
    with st.grid(2, min_column_width=400):
        fig_scatter = build_uncertainty_scatter_chart(df, dice_cutoff)
        st.plotly_chart(
            fig_scatter,
            width="stretch",
            alt=(
                "Scatter plot of case-level predictive uncertainty versus observed segmentation "
                "error across frozen test cases."
            ),
        )
        fig_dist = build_dice_distribution_chart(df, dice_cutoff)
        st.plotly_chart(
            fig_dist,
            width="stretch",
            alt=("Histogram of frozen test Whole Tumour Dice scores with validation Q1 cutoff."),
        )

    def _fmt_opt(val: float | None, fmt: str = ".3f", suffix: str = "") -> str:
        return "Unavailable" if val is None else f"{val:{fmt}}{suffix}"

    mean_dice_val = test_metrics["mean_foreground_dice"]
    med_dice_val = test_metrics["median_foreground_dice"]
    sd_dice_val = test_metrics["std_foreground_dice"]
    iqr_dice_val = test_metrics["iqr_foreground_dice"]
    auroc_str = _fmt_opt(fd_metrics["auroc"], ".3f")
    ap_str = _fmt_opt(fd_metrics["average_precision"], ".3f")
    mean_lat = test_metrics["mean_latency_ms"]
    med_lat = test_metrics["median_latency_ms"]
    eval_dev = str(summary.get("evaluation_device", "mps")).upper()

    summary_rows = {
        "Mean / median Whole Tumour Dice": (
            f"{mean_dice_val:.5f} / {med_dice_val:.5f} "
            f"(SD {sd_dice_val:.4f}, IQR {iqr_dice_val:.4f})"
        ),
        "Valid HD95 (Whole Tumour)": (
            f"{_fmt_opt(test_metrics.get('hd95_mean_valid_mm'), '.4f', ' mm')} "
            f"(median {_fmt_opt(test_metrics.get('hd95_median_valid_mm'), '.4f', ' mm')}, "
            f"undef: {test_metrics.get('hd95_undefined_count', 0)})"
        ),
        "Uncertainty-error Spearman correlation": (
            f"rho = {_fmt_opt(fd_metrics['spearman_rho'], '.4f')} "
            f"({format_p_value(fd_metrics.get('spearman_p_value'))})"
        ),
        "Failure detection AUROC / Average Precision": f"{auroc_str} / {ap_str}",
        "Empty-mask safeguard triggered": f"{test_metrics['empty_prediction_count']} cases",
        f"Inference latency ({eval_dev} per volume)": (
            f"Mean {mean_lat:.2f} ms (median {med_lat:.2f} ms)"
        ),
    }
    st.table(
        summary_rows,
        border="horizontal",
        alt=(
            "Summary of frozen test segmentation accuracy, failure detection, "
            "and inference latency metrics."
        ),
    )

    if history is not None and history.get("epochs"):
        with st.expander(
            "Training history (validation-selected checkpoint)", icon=":material/show_chart:"
        ):
            st.caption(
                f"Trained on {history.get('device', 'unknown')} for "
                f"{len(history['epochs'])} epochs "
                f"in {history.get('total_duration_sec', 0.0):.1f}s | "
                f"Best epoch: {history.get('best_epoch')} | "
                f"Best validation Dice: {history.get('best_val_mean_dice', 0.0):.4f} | "
                f"Parameters: {history.get('n_params', 0):,}"
            )
            st.plotly_chart(
                build_training_history_chart(history),
                width="stretch",
                alt=(
                    "Training and validation loss and validation Whole Tumour Dice progression "
                    "over training epochs."
                ),
            )

    ds_license = summary.get("dataset_license", "CC-BY-SA 4.0")
    ds_release = summary.get("dataset_release", "2.0 04/05/2018")
    with st.expander(
        "Dataset, methodology, and responsible AI limitations", icon=":material/info:"
    ):
        st.markdown(
            "- **Educational research prototype:** Not a medical device, not cleared by "
            "regulatory authorities (FDA/CE), and not intended for diagnosis, triage, "
            "or clinical decision-making.\n"
            "- **Dataset & split:** Deterministic `200`-case subset of MSD Task01 BrainTumour "
            f"(`release {ds_release}`, {ds_license}; BraTS 2016/2017 glioma MRI benchmark) "
            f"split `{split_counts.get('train', 120)}` train / `{split_counts.get('val', 40)}` "
            f"val / `{split_counts.get('test', 40)}` test (`seed=42`, with any inspected "
            "feasibility volumes held out of test). Filenames (`BRATS_XXX`) are anonymized "
            "subject-level volumes without institutional patient IDs.\n"
            "- **Single-modality & binary target scope:** Uses FLAIR channel `0` only and "
            "predicts binary Whole Tumour (union of edema, non-enhancing, and enhancing tumour). "
            "Does not subtype tumours, detect metastases, or quantify enhancing margins.\n"
            "- **Experimental low-quality criterion:** Defined on validation data "
            f"(lower quartile Q1 Dice = {dice_cutoff:.5f}) prior to test evaluation, "
            "not as a clinical acceptance threshold.\n"
            "- **Uncalibrated uncertainty:** Single-pass normalized predictive entropy captures "
            "softmax probability ambiguity only; it is not a calibrated probability of clinical "
            "error, and low-uncertainty predictions can still fail."
        )


if __name__ == "__main__":
    main()
