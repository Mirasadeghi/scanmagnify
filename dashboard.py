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

# Magnify brand and scientific visualization palette
BRAND_BURGUNDY = "#4F171A"
BRAND_DEEP_WINE = "#361213"
BRAND_WARM_IVORY = "#ECE8E7"
BRAND_SOFT_STONE = "#D5D2CF"
BRAND_WARM_TAUPE = "#A9A19C"
BRAND_DARK_ESPRESSO = "#1C0908"
BRAND_CANVAS = "#FAF9F7"

VIEWPORT_BG = "#16171A"
VIEWPORT_BORDER = "#2B2D33"

COLOR_PETROL_BLUE = "#376F85"
COLOR_MUTED_TEAL = "#318579"
COLOR_TERRACOTTA = "#BE624D"
COLOR_OCHRE = "#C49A45"
COLOR_POSTERIOR_AMBER = "#E6B450"
COLOR_SLATE_BLUE = "#687B9E"
COLOR_SAGE_GREEN = "#829B85"

RGB_TEAL = (0.192, 0.522, 0.475)
RGB_AMBER = (0.902, 0.706, 0.314)
RGB_SAGE = (0.510, 0.608, 0.522)
RGB_SLATE = (0.408, 0.482, 0.620)
RGB_TERRACOTTA = (0.745, 0.384, 0.302)

REQUIRED_ARTIFACT_FILES = (
    "evaluation_summary.json",
    "case_results.csv",
    "viewer_cases.npz",
)

REQUIRED_CASE_COLUMNS = {
    "case_id",
    "mean_dice",
    "anterior_dice",
    "posterior_dice",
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

DEFAULT_ZOOM_PCT = 70
MIN_ZOOM_PCT = 40
MAX_ZOOM_PCT = 150
VIEWPORT_DPI = 144
WINDOW_PRESETS = ("Auto (1-99.5%)", "Soft (0.5-99.9%)", "High contrast (5-95%)", "Custom")
EVAL_VIEW_MODES = ("Ref contours", "FG error", "Class error")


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
            f"Invalid SCANMAGNIFY_MODE '{selected_mode}'. Expected 'auto', 'research', or 'demo'."
        )

    if custom_dir is not None:
        resolved_mode = "demo" if selected_mode == "demo" else "research"
        if not _has_required_files(custom_dir):
            missing = [f for f in REQUIRED_ARTIFACT_FILES if not (custom_dir / f).is_file()]
            raise FileNotFoundError(
                f"Missing required artifact files in {custom_dir}: {', '.join(missing)}"
            )
        return {
            "mode": resolved_mode,
            "data_dir": custom_dir,
            "label": (
                "Public demo - precomputed research examples"
                if resolved_mode == "demo"
                else "Research benchmark - local frozen test artifacts"
            ),
        }

    artifacts_dir = root / "artifacts"
    demo_dir = root / "demo_data"

    if selected_mode == "research":
        if not _has_required_files(artifacts_dir):
            missing = [f for f in REQUIRED_ARTIFACT_FILES if not (artifacts_dir / f).is_file()]
            missing_str = ", ".join(missing)
            raise FileNotFoundError(
                f"Research mode artifacts incomplete in {artifacts_dir}: missing {missing_str}"
            )
        return {
            "mode": "research",
            "data_dir": artifacts_dir,
            "label": "Research benchmark - local frozen test artifacts",
        }

    if selected_mode == "demo":
        if not _has_required_files(demo_dir):
            missing = [f for f in REQUIRED_ARTIFACT_FILES if not (demo_dir / f).is_file()]
            raise FileNotFoundError(
                f"Public demo artifacts incomplete in {demo_dir}: missing {', '.join(missing)}"
            )
        return {
            "mode": "demo",
            "data_dir": demo_dir,
            "label": "Public demo - precomputed research examples",
        }

    if _has_required_files(artifacts_dir):
        return {
            "mode": "research",
            "data_dir": artifacts_dir,
            "label": "Research benchmark - local frozen test artifacts",
        }
    if _has_required_files(demo_dir):
        return {
            "mode": "demo",
            "data_dir": demo_dir,
            "label": "Public demo - precomputed research examples",
        }

    raise FileNotFoundError(
        "Neither complete research artifacts (artifacts/) nor public demo data (demo_data/) "
        "were found. Run evaluate.py or verify demo_data/."
    )


def load_dashboard_artifacts(
    data_dir: Path,
) -> tuple[dict[str, Any], pd.DataFrame, dict[str, np.ndarray], dict[str, Any] | None]:
    """Load and validate evaluation summary, ranked case table, viewer arrays, and history."""
    for filename in REQUIRED_ARTIFACT_FILES:
        file_path = data_dir / filename
        if not file_path.is_file():
            raise FileNotFoundError(f"Required artifact missing: {file_path}")

    try:
        with (data_dir / "evaluation_summary.json").open("r", encoding="utf-8") as handle:
            summary = json.load(handle)
    except json.JSONDecodeError as exc:
        raise ValueError(f"Corrupted evaluation_summary.json in {data_dir}: {exc}") from exc

    if not isinstance(summary, dict) or "test_metrics" not in summary:
        raise ValueError(f"Invalid schema in {data_dir / 'evaluation_summary.json'}")

    try:
        df = pd.read_csv(data_dir / "case_results.csv")
    except Exception as exc:
        raise ValueError(f"Corrupted case_results.csv in {data_dir}: {exc}") from exc

    missing_cols = REQUIRED_CASE_COLUMNS - set(df.columns)
    if missing_cols or df.empty:
        raise ValueError(
            f"Invalid case_results.csv in {data_dir}; missing columns: {sorted(missing_cols)}"
        )

    df = rank_cases_for_review(df)
    if "in_viewer" not in df.columns:
        df["in_viewer"] = True

    try:
        with np.load(data_dir / "viewer_cases.npz", allow_pickle=False) as npz:
            viewer_arrays = {key: npz[key] for key in npz.files}
    except Exception as exc:
        raise ValueError(f"Corrupted viewer_cases.npz in {data_dir}: {exc}") from exc

    if not viewer_arrays:
        raise ValueError(f"viewer_cases.npz in {data_dir} contains no arrays")

    history: dict[str, Any] | None = None
    history_path = data_dir / "training_history.json"
    if history_path.is_file():
        try:
            with history_path.open("r", encoding="utf-8") as handle:
                history = json.load(handle)
        except json.JSONDecodeError as exc:
            raise ValueError(f"Corrupted training_history.json in {data_dir}: {exc}") from exc

    return summary, df, viewer_arrays, history


@st.cache_data(show_spinner=False)
def get_cached_artifacts(
    data_dir_str: str,
) -> tuple[dict[str, Any], pd.DataFrame, dict[str, np.ndarray], dict[str, Any] | None]:
    """Cached loader for Streamlit dashboard reruns."""
    return load_dashboard_artifacts(Path(data_dir_str))


def compute_display_window(
    volume: np.ndarray,
    preset: str = "Auto (1-99.5%)",
    custom_level: float = 0.0,
    custom_width: float = 4.0,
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

    vmin = float(np.percentile(volume, p_low))
    vmax = float(np.percentile(volume, p_high))
    if vmax <= vmin:
        vmax = vmin + 1.0
    return vmin, vmax


def compute_error_overlay(
    sl_pred: np.ndarray,
    sl_gt: np.ndarray,
    mode: str,
    opacity: float,
) -> np.ndarray:
    """Build RGBA error overlay for evaluation-only comparison.

    Modes:
    - 'FG error': aggregates foreground classes (pred > 0 vs gt > 0).
    - 'Class error': evaluates exact class match and distinguishes Anterior/Posterior swaps.
    """
    if sl_pred.shape != sl_gt.shape:
        raise ValueError(f"Shape mismatch: pred {sl_pred.shape} vs gt {sl_gt.shape}")

    rgba = np.zeros((*sl_pred.shape, 4), dtype=np.float32)
    tp_alpha = float(np.clip(opacity * 0.65, 0.15, 0.85))
    err_alpha = float(np.clip(opacity + 0.25, 0.35, 0.95))

    if mode == "FG error":
        pred_fg = sl_pred > 0
        gt_fg = sl_gt > 0
        rgba[pred_fg & gt_fg] = [*RGB_SAGE, tp_alpha]
        rgba[pred_fg & (~gt_fg)] = [*RGB_SLATE, err_alpha]
        rgba[(~pred_fg) & gt_fg] = [*RGB_TERRACOTTA, err_alpha]
        return rgba

    if mode == "Class error":
        fg_both = (sl_pred > 0) & (sl_gt > 0)
        exact_match = fg_both & (sl_pred == sl_gt)
        class_swap = fg_both & (sl_pred != sl_gt)
        fp_bg = (sl_pred > 0) & (sl_gt == 0)
        fn_bg = (sl_pred == 0) & (sl_gt > 0)

        rgba[exact_match] = [*RGB_SAGE, tp_alpha]
        rgba[class_swap] = [*RGB_AMBER, err_alpha]
        rgba[fp_bg] = [*RGB_SLATE, err_alpha]
        rgba[fn_bg] = [*RGB_TERRACOTTA, err_alpha]
        return rgba

    raise ValueError(f"Unsupported error overlay mode: {mode}")


def extract_slice_bundle(
    viewer_arrays: dict[str, np.ndarray],
    case_id: str,
    plane: str,
    slice_idx: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, float]:
    """Extract aligned 2D image, pred, gt, entropy slices and physical pixel aspect ratio."""
    image = viewer_arrays[f"{case_id}__image"].astype(np.float32)
    pred = viewer_arrays[f"{case_id}__pred"]
    gt = viewer_arrays[f"{case_id}__gt"]
    entropy = viewer_arrays[f"{case_id}__entropy"].astype(np.float32)
    spacing = viewer_arrays[f"{case_id}__spacing"].astype(np.float32)

    if plane == "Axial":
        idx = int(np.clip(slice_idx, 0, image.shape[2] - 1))
        sl_img = image[:, :, idx].T
        sl_pred = pred[:, :, idx].T
        sl_gt = gt[:, :, idx].T
        sl_ent = entropy[:, :, idx].T
        aspect = float(spacing[1] / max(spacing[0], 1e-6))
    elif plane == "Coronal":
        idx = int(np.clip(slice_idx, 0, image.shape[1] - 1))
        sl_img = image[:, idx, :].T
        sl_pred = pred[:, idx, :].T
        sl_gt = gt[:, idx, :].T
        sl_ent = entropy[:, idx, :].T
        aspect = float(spacing[2] / max(spacing[0], 1e-6))
    else:
        idx = int(np.clip(slice_idx, 0, image.shape[0] - 1))
        sl_img = image[idx, :, :].T
        sl_pred = pred[idx, :, :].T
        sl_gt = gt[idx, :, :].T
        sl_ent = entropy[idx, :, :].T
        aspect = float(spacing[2] / max(spacing[1], 1e-6))

    return sl_img, sl_pred, sl_gt, sl_ent, aspect


def compute_viewport_dimensions(
    slice_shape: tuple[int, int],
    aspect: float,
    zoom_pct: int = DEFAULT_ZOOM_PCT,
    is_focused: bool = False,
) -> tuple[int, int, int, int]:
    """Compute identical viewport (vp_w, vp_h) and centered image (img_w, img_h) in CSS pixels.

    Scales display magnification uniformly across all four viewports without altering native data.
    """
    rows, cols = slice_shape
    scale = float(np.clip(zoom_pct, MIN_ZOOM_PCT, MAX_ZOOM_PCT)) / 100.0
    base_w = 560 if is_focused else 420
    base_max_img_h = 400 if is_focused else 300

    vp_w = max(160, int(round(base_w * scale)))
    max_img_w = max(120, vp_w - 14)
    max_img_h = max(100, int(round(base_max_img_h * scale)))

    phys_ratio = max((rows * aspect) / max(cols, 1), 0.1)
    img_w = max_img_w
    img_h = int(round(img_w * phys_ratio))
    if img_h > max_img_h:
        img_h = max_img_h
        img_w = max(80, int(round(img_h / phys_ratio)))

    title_bar_px = 28
    bottom_pad_px = 8
    vp_h = img_h + title_bar_px + bottom_pad_px
    return vp_w, vp_h, img_w, img_h


def compute_viewport_figsize(
    slice_shape: tuple[int, int],
    aspect: float,
    fig_width_in: float = 5.4,
) -> tuple[float, float]:
    """Return proportional figure size in inches for standalone calls."""
    rows, cols = slice_shape
    phys_ratio = (rows * aspect) / max(cols, 1)
    fig_height = float(np.clip(fig_width_in * 0.88 * phys_ratio + 0.45, 2.5, 4.4))
    return fig_width_in, fig_height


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
    overlay_opacity: float = 0.45,
    show_contours: bool = True,
    smooth_display: bool = True,
    eval_mode: str = "Ref contours",
    uncertainty_view: str = "Heatmap over MRI",
    uncertainty_cmap: str = "inferno",
    uncertainty_opacity: float = 0.78,
    figsize: tuple[float, float] | None = None,
    viewport_px: tuple[int, int, int, int] | None = None,
) -> plt.Figure:
    """Render one synchronized workstation viewport on a dark charcoal canvas."""
    if viewport_kind not in {"mri", "seg", "uncertainty", "eval"}:
        raise ValueError(f"Unknown viewport_kind: {viewport_kind}")

    xl, xr, yb, yt = PLANE_CONFIG[plane]["labels"]
    img_interp = "bilinear" if smooth_display else "nearest"

    if viewport_px is not None:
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
            1.0 - (14.0 / vp_h),
            title,
            ha="center",
            va="center",
            color=BRAND_WARM_IVORY,
            fontsize=9.5,
            fontweight="bold",
        )
    else:
        fig_size = (
            figsize if figsize is not None else compute_viewport_figsize(sl_img.shape, aspect)
        )
        fig, ax = plt.subplots(figsize=fig_size, facecolor=VIEWPORT_BG, dpi=VIEWPORT_DPI)
        ax.set_title(title, color=BRAND_WARM_IVORY, fontsize=10.0, fontweight="bold", pad=6)

    fig.patch.set_edgecolor(VIEWPORT_BORDER)
    fig.patch.set_linewidth(1.5)
    ax.set_facecolor(VIEWPORT_BG)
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
            seg_rgba = np.zeros((*sl_pred.shape, 4), dtype=np.float32)
            seg_rgba[sl_pred == 1] = [*RGB_TEAL, overlay_opacity]
            seg_rgba[sl_pred == 2] = [*RGB_AMBER, overlay_opacity]
            ax.imshow(seg_rgba, origin="lower", aspect=aspect, interpolation="nearest")
            if show_contours:
                if np.any(sl_pred == 1):
                    ax.contour(
                        (sl_pred == 1).astype(float),
                        levels=[0.5],
                        colors=["#6FE3D2"],
                        linewidths=1.0,
                        origin="lower",
                    )
                if np.any(sl_pred == 2):
                    ax.contour(
                        (sl_pred == 2).astype(float),
                        levels=[0.5],
                        colors=["#FFE08C"],
                        linewidths=1.0,
                        origin="lower",
                    )

        elif viewport_kind == "uncertainty":
            # Keep near-zero background entropy transparent so grayscale MRI stays legible.
            alpha_map = np.where(sl_ent >= 0.02, float(uncertainty_opacity), 0.0).astype(np.float32)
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
                seg_rgba = np.zeros((*sl_pred.shape, 4), dtype=np.float32)
                seg_rgba[sl_pred == 1] = [*RGB_TEAL, overlay_opacity * 0.85]
                seg_rgba[sl_pred == 2] = [*RGB_AMBER, overlay_opacity * 0.85]
                ax.imshow(seg_rgba, origin="lower", aspect=aspect, interpolation="nearest")
                if np.any(sl_gt == 1):
                    ax.contour(
                        (sl_gt == 1).astype(float),
                        levels=[0.5],
                        colors=["#9CF7EA"],
                        linewidths=1.35,
                        origin="lower",
                    )
                if np.any(sl_gt == 2):
                    ax.contour(
                        (sl_gt == 2).astype(float),
                        levels=[0.5],
                        colors=["#FFE8A3"],
                        linewidths=1.35,
                        origin="lower",
                    )
            else:
                err_rgba = compute_error_overlay(
                    sl_pred,
                    sl_gt,
                    mode=eval_mode,
                    opacity=overlay_opacity,
                )
                ax.imshow(err_rgba, origin="lower", aspect=aspect, interpolation="nearest")

    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_edgecolor(VIEWPORT_BORDER)

    orient_box = {"facecolor": "#111215", "alpha": 0.78, "edgecolor": "none", "pad": 1.4}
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
            fontsize=8.0,
            fontweight="bold",
            va=va,
            ha=ha,
            bbox=orient_box,
        )

    if viewport_px is None:
        fig.subplots_adjust(left=0.02, right=0.98, top=0.88, bottom=0.03)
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
    overlay_opacity: float = 0.45,
    show_contours: bool = True,
    smooth_display: bool = True,
    eval_mode: str = "Ref contours",
    uncertainty_view: str = "Heatmap over MRI",
    uncertainty_cmap: str = "inferno",
    uncertainty_opacity: float = 0.78,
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


def render_entropy_colorbar_png(cmap_name: str = "inferno", width_px: int = 600) -> bytes:
    """Render a shared horizontal fixed 0.0-1.0 entropy colorbar matching dark viewports."""
    bar_w = max(320, int(width_px))
    bar_h = 46
    fig = plt.figure(figsize=(bar_w / 72.0, bar_h / 72.0), facecolor=VIEWPORT_BG, dpi=VIEWPORT_DPI)
    fig.patch.set_edgecolor(VIEWPORT_BORDER)
    fig.patch.set_linewidth(1.5)

    cax = fig.add_axes([0.06, 0.54, 0.88, 0.22])
    cb = ColorbarBase(
        cax,
        cmap=plt.get_cmap(cmap_name),
        norm=Normalize(vmin=0.0, vmax=1.0),
        orientation="horizontal",
    )
    cb.set_ticks([0.0, 0.25, 0.50, 0.75, 1.0])
    cb.set_ticklabels(["0.00", "0.25", "0.50", "0.75", "1.00"])
    cb.ax.tick_params(colors=BRAND_WARM_IVORY, labelsize=7.5, length=3, pad=2)
    cb.outline.set_edgecolor("#444750")
    fig.text(
        0.5,
        0.87,
        "Normalized predictive entropy (fixed scale: 0.00 to 1.00)",
        ha="center",
        va="center",
        color=BRAND_WARM_IVORY,
        fontsize=8.0,
        fontweight="bold",
    )

    buf = io.BytesIO()
    fig.savefig(
        buf, format="png", dpi=VIEWPORT_DPI, facecolor=VIEWPORT_BG, edgecolor=VIEWPORT_BORDER
    )
    plt.close(fig)
    return buf.getvalue()


def _render_swatch_legend(eval_mode: str, show_uncertainty: bool = True) -> None:
    """Render a visual color-swatch legend without printing raw HEX codes."""
    items: list[tuple[str, str, str]] = [
        (COLOR_MUTED_TEAL, "Anterior hippocampus (pred)", "solid"),
        (COLOR_POSTERIOR_AMBER, "Posterior hippocampus (pred)", "solid"),
    ]
    if eval_mode == "Ref contours":
        items.append(("#9CF7EA", "Reference contour (eval-only)", "outline"))
    elif eval_mode == "FG error":
        items.extend(
            [
                (COLOR_SAGE_GREEN, "Foreground TP (eval-only)", "solid"),
                (COLOR_SLATE_BLUE, "Foreground FP (eval-only)", "solid"),
                (COLOR_TERRACOTTA, "Foreground FN (eval-only)", "solid"),
            ]
        )
    else:
        items.extend(
            [
                (COLOR_SAGE_GREEN, "Exact class match (eval-only)", "solid"),
                (COLOR_POSTERIOR_AMBER, "Anterior/Posterior swap (eval-only)", "solid"),
                (COLOR_SLATE_BLUE, "False positive bg->fg (eval-only)", "solid"),
                (COLOR_TERRACOTTA, "False negative fg->bg (eval-only)", "solid"),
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
                "border:1px solid rgba(28,9,8,0.25);border-radius:2px;display:inline-block;"
            )
        swatches_html.append(
            "<span style='display:inline-flex;align-items:center;gap:6px;margin-right:14px;"
            "margin-bottom:4px;'>"
            f"<span style='{box_css}'></span>"
            f"<span>{label}</span>"
            "</span>"
        )

    if show_uncertainty:
        grad_css = (
            "width:48px;height:12px;border-radius:2px;display:inline-block;"
            "background:linear-gradient(90deg,#000004,#57106e,#bb3754,#f98e09,#fcffa4);"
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
        "Mean error (1 - Dice) in unreviewed cases",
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
                    "Mean Dice: %{customdata[0]:.4f}<extra></extra>"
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
        "Segmentation error (1 - mean foreground Dice)",
        height=360,
    )
    layout["yaxis"]["rangemode"] = "tozero"
    fig.update_layout(**layout)
    return fig


def build_dice_distribution_chart(df: pd.DataFrame, dice_cutoff: float) -> go.Figure:
    """Plot histogram of frozen test mean foreground Dice with cutoff marker."""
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
        "Frozen test mean foreground Dice distribution",
        "Mean foreground Dice",
        "Case count",
        height=360,
    )
    fig.update_layout(**layout)
    return fig


def build_training_history_chart(history: dict[str, Any]) -> go.Figure:
    """Plot training/validation loss and validation Dice across epochs."""
    ep_df = pd.DataFrame(history.get("epochs", []))
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=ep_df["epoch"],
            y=ep_df["val_mean_dice"],
            mode="lines+markers",
            name="Validation mean Dice",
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
                Explore 3D MRI hippocampus segmentation, predictive uncertainty, and
                research quality review priorities.
            </div>
        </div>
        """
    )

    if mode_cfg["mode"] == "demo":
        mode_text = (
            f"Public demo - precomputed research examples ({viewer_count} viewable cropped "
            f"hippocampus ROIs from {total_cases} group-aware benchmark volumes; "
            "no live GPU inference)."
        )
    else:
        mode_text = (
            f"Research benchmark - group-aware internal evaluation ({total_cases} cropped "
            "hippocampus ROIs)."
        )

    st.caption(
        "**Research prototype. Not for diagnosis or clinical decision-making.** "
        f"| Mode: {mode_text}"
    )


def _sync_slice_default(case_df: pd.DataFrame, case_id: str, plane: str) -> None:
    """Update slice index to prediction-derived centroid when case or plane changes."""
    row = case_df.loc[case_df["case_id"] == case_id].iloc[0]
    col_key = PLANE_CONFIG[plane]["col_key"]
    st.session_state["viewer_slice"] = int(row[col_key])


def _jump_to_case(case_id: str) -> None:
    """Callback to switch active viewer case and reset slice to its predicted centroid."""
    st.session_state["viewer_case_id"] = case_id
    st.session_state["_viewer_ctx"] = None


def _reset_zoom() -> None:
    """Reset synchronized workstation display magnification to default 70%."""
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
            help="Frozen internal test split from MSD Task04 Hippocampus.",
        )
        st.metric(
            "Mean foreground Dice",
            f"{test_metrics['mean_foreground_dice']:.3f}",
            border=True,
            height="stretch",
            help="Macro-average of Anterior and Posterior hippocampus Dice (background excluded).",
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
                "Low-quality cases captured by uncertainty ranking at the selected review capacity."
            ),
        )

    group_counts = summary.get("group_counts", {})
    group_stats = summary.get("group_statistics", {})
    n_test_groups = group_counts.get("test")
    group_suffix = f" ({n_test_groups} inferred groups)" if n_test_groups else ""
    st.markdown(
        "**Key finding:** Good average segmentation performance does not guarantee reliable "
        f"failure detection. On the {test_metrics['n_cases']} frozen grouped test volumes"
        f"{group_suffix}, mean Dice is **{test_metrics['mean_foreground_dice']:.5f}** "
        f"(mean HD95 **{test_metrics['hd95_mean_valid_mm']:.4f} mm**), "
        "yet single-pass predictive entropy shows weak, non-significant error correlation "
        f"(Spearman **rho = {fd_metrics['spearman_rho']:.4f}**, "
        f"p = {fd_metrics['spearman_p_value']:.4f}, AUROC **{fd_metrics['auroc']:.3f}**) "
        f"and at a 20% budget ({sim_20['n_reviewed']} flagged) captures "
        f"**{sim_20['low_quality_captured']} of {sim_20['low_quality_total']}** "
        f"low-quality cases vs **{sim_20['expected_random_captured']:.2f}** expected randomly."
    )

    # ------------------------------------------------------------------
    # Section 2 - 2x2 Medical Imaging Workstation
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
                default="Sagittal",
                selection_mode="single",
                key="viewer_plane",
            )
            if plane is None:
                plane = "Sagittal"
        with tb_row1[2]:
            with st.popover("Display", icon=":material/tune:", width="stretch"):
                window_preset = st.selectbox(
                    "MRI intensity window (display only)",
                    options=WINDOW_PRESETS,
                    index=0,
                    key="viewer_window_preset",
                )
                custom_level = 0.0
                custom_width = 4.0
                if window_preset == "Custom":
                    w_cols = st.columns(2)
                    custom_level = w_cols[0].slider(
                        "Level (z-score)", -2.0, 4.0, 0.5, 0.1, key="viewer_wl_level"
                    )
                    custom_width = w_cols[1].slider(
                        "Width (z-score)", 0.5, 10.0, 4.0, 0.25, key="viewer_wl_width"
                    )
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
                    "Thin segmentation contours",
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
                    options=["inferno", "magma"],
                    default="inferno",
                    selection_mode="single",
                    key="viewer_unc_cmap",
                )
                if uncertainty_cmap is None:
                    uncertainty_cmap = "inferno"
                uncertainty_opacity = st.slider(
                    "Uncertainty overlay opacity",
                    min_value=0.25,
                    max_value=1.0,
                    value=0.78,
                    step=0.05,
                    key="viewer_unc_opacity",
                )

        vol_img = viewer_arrays[f"{selected_case}__image"].astype(np.float32)
        axis_idx = PLANE_CONFIG[plane]["axis"]
        max_slice = int(vol_img.shape[axis_idx] - 1)

        prev_ctx = st.session_state.get("_viewer_ctx")
        cur_ctx = (selected_case, plane)
        if prev_ctx != cur_ctx or "viewer_slice" not in st.session_state:
            _sync_slice_default(viewer_df, selected_case, plane)
            st.session_state["_viewer_ctx"] = cur_ctx

        tb_row2 = st.columns([1.3, 1.15, 0.7, 1.05], vertical_alignment="bottom")
        with tb_row2[0]:
            slice_idx = st.slider(
                f"Synchronized {plane.lower()} slice",
                min_value=0,
                max_value=max_slice,
                value=int(np.clip(st.session_state["viewer_slice"], 0, max_slice)),
                key="viewer_slice_slider",
            )
            st.session_state["viewer_slice"] = slice_idx
        with tb_row2[1]:
            zoom_pct = st.slider(
                "Zoom (%)",
                min_value=MIN_ZOOM_PCT,
                max_value=MAX_ZOOM_PCT,
                step=5,
                key="viewer_zoom_pct",
                help="Synchronized display magnification across all viewports (40% to 150%).",
            )
        with tb_row2[2]:
            st.button(
                "Reset zoom",
                icon=":material/zoom_out_map:",
                on_click=_reset_zoom,
                width="stretch",
                help="Reset display magnification to 70%.",
            )
        with tb_row2[3]:
            overlay_opacity = st.slider(
                "Mask opacity",
                min_value=0.0,
                max_value=1.0,
                value=0.45,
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
    roi_dims = " x ".join(str(d) for d in vol_img.shape)
    st.markdown(
        f"**Case:** `{selected_case}` | **Rank:** #{int(case_row['review_rank'])} of {len(df)} | "
        f"**Uncertainty:** {case_row['uncertainty_score']:.4f} | "
        f"**Safeguard:** {safeguard_text} | "
        f"**Eval-only Dice:** {case_row['mean_dice']:.4f} "
        f"(Ant {case_row['anterior_dice']:.3f}, Post {case_row['posterior_dice']:.3f}) | "
        f"**ROI:** {roi_dims} ({float(spacing_arr[0]):.1f} mm iso) | "
        f"**Display:** {plane} #{slice_idx}, Zoom {zoom_pct}%"
    )

    sl_img, sl_pred, sl_gt, sl_ent, aspect = extract_slice_bundle(
        viewer_arrays,
        selected_case,
        plane,
        slice_idx,
    )
    vmin, vmax = compute_display_window(
        vol_img,
        preset=window_preset,
        custom_level=custom_level,
        custom_width=custom_width,
    )

    eval_titles = {
        "Ref contours": "Eval-only: ref contours",
        "FG error": "Eval-only: FG error",
        "Class error": "Eval-only: class error",
    }
    viewport_specs = {
        "mri": ("mri", "Original MRI"),
        "seg": ("seg", "Predicted segmentation"),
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
        grid_w = min(1280, (2 * vp_w) + 20)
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
                cbar_w = min(grid_w, 600)
                cbar_png = render_entropy_colorbar_png(cmap_name=uncertainty_cmap, width_px=cbar_w)
                with st.container(horizontal_alignment="center"):
                    st.image(
                        cbar_png,
                        width=cbar_w,
                        alt="Normalized predictive entropy colorbar fixed from 0.00 to 1.00.",
                    )
                _render_swatch_legend(eval_mode=eval_mode, show_uncertainty=True)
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
                    eval_mode=eval_mode, show_uncertainty=(focus_key == "uncertainty")
                )

    with st.expander("Viewer notes and anatomical conventions", icon=":material/menu_book:"):
        st.markdown(
            "- **Cropped hippocampus ROI:** MSD Task04 volumes are tight bounding-box crops "
            "around left or right hippocampus (`1.0 mm` isotropic), not whole-brain MRI scans.\n"
            "- **Display magnification vs spatial resolution:** The synchronized `Zoom (%)` "
            "control scales display size (`40%` to `150%`, default `70%`) for readability only; "
            "it does not increase or alter actual MRI voxel resolution (`1.0 mm` isotropic).\n"
            "- **Display-only MRI rendering:** Bilinear display smoothing affects only the "
            "grayscale MRI visualization; `Native pixels` renders unsmoothed voxels, and all "
            "categorical segmentation and error masks always use nearest-neighbor rendering.\n"
            "- **RAS+ orientation markers:** `L`/`R` (Left/Right), `P`/`A` (Posterior/Anterior), "
            "`I`/`S` (Inferior/Superior) verified from NIfTI affines.\n"
            "- **Predictive entropy:** Fixed `0.00` to `1.00` scale across all cases; measures "
            "softmax class distribution ambiguity, not calibrated clinical failure probability.\n"
            "- **Evaluation-only 4th viewport:** Reference masks are available only in this "
            "offline research benchmark and are never used to compute operational review rankings."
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
        f"Predefined 20% review budget: uncertainty ranking flags {sim_20['n_reviewed']} of "
        f"{sim_20['n_total']} cases and captures {sim_20['low_quality_captured']} of "
        f"{sim_20['low_quality_total']} low-quality outputs ({cap20_pct:.1f}%) vs "
        f"{sim_20['expected_random_captured']:.2f} ({rnd20_pct:.1f}%) expected under random "
        f"selection. Hypothetical workload estimate at {minutes_per_case:.1f} min/case: "
        f"{est_flag_min:.1f} min flagged vs {est_all_min:.1f} min for full manual review."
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
            alt=(
                "Histogram of frozen test mean foreground Dice scores with validation "
                "Q1 cutoff marked."
            ),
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

    summary_rows = {
        "Mean / median foreground Dice": (
            f"{mean_dice_val:.5f} / {med_dice_val:.5f} "
            f"(SD {sd_dice_val:.4f}, IQR {iqr_dice_val:.4f})"
        ),
        "Per-class Dice (Anterior / Posterior)": (
            f"{test_metrics['mean_anterior_dice']:.4f} / {test_metrics['mean_posterior_dice']:.4f}"
        ),
        "Valid HD95 (Anterior / Posterior / Mean)": (
            f"{_fmt_opt(test_metrics['hd95_anterior_valid_mean_mm'], '.4f', ' mm')} "
            f"(undef: {test_metrics['hd95_anterior_undefined_count']}) | "
            f"{_fmt_opt(test_metrics['hd95_posterior_valid_mean_mm'], '.4f', ' mm')} "
            f"(undef: {test_metrics['hd95_posterior_undefined_count']}) | "
            f"{_fmt_opt(test_metrics['hd95_mean_valid_mm'], '.4f', ' mm')}"
        ),
        "Uncertainty-error Spearman correlation": (
            f"rho = {_fmt_opt(fd_metrics['spearman_rho'], '.4f')} "
            f"(p = {_fmt_opt(fd_metrics['spearman_p_value'], '.4f')})"
        ),
        "Failure detection AUROC / Average Precision": f"{auroc_str} / {ap_str}",
        "Empty-mask safeguard triggered": f"{test_metrics['empty_prediction_count']} cases",
        "Inference latency (CPU per volume)": (f"Mean {mean_lat:.2f} ms (median {med_lat:.2f} ms)"),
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
                    "Training and validation loss and validation Dice progression "
                    "over training epochs."
                ),
            )

    ds_license = summary.get("dataset_license", "CC-BY-SA 4.0")
    n_groups = group_stats.get("total_inferred_groups", 170)
    n_size2 = group_stats.get("groups_with_two_volumes", 90)
    n_size1 = group_stats.get("groups_with_one_volume", 80)
    cross_overlaps = group_stats.get("cross_split_group_overlaps", 0)
    with st.expander(
        "Dataset, split integrity audit, and responsible AI limitations", icon=":material/info:"
    ):
        st.markdown(
            "- **Educational research prototype:** Not a medical device, not cleared by "
            "regulatory authorities (FDA/CE), and not intended for diagnosis, triage, "
            "or clinical decision-making.\n"
            "- **Group-aware internal evaluation using inferred bilateral hippocampus pairings:** "
            f"MSD Task04 Hippocampus (`release 1.0 04/05/2018`, {ds_license}) provides `260` "
            "labeled cropped T1-weighted ROIs (`390` total including unlabeled `imagesTs`). "
            "Filenames and NIfTI headers contain no confirmed participant IDs; conservative "
            f"proxy grouping (`group_id = (numeric_id + 1) // 2`) yields `{n_groups}` inferred "
            f"groups (`{n_size2}` size-2 pairs, `{n_size1}` size-1 singletons). "
            f"Splits: {split_counts.get('train', 182)} train ({group_counts.get('train', 118)} "
            f"groups) / {split_counts.get('val', 41)} val ({group_counts.get('val', 25)} groups) "
            f"/ {split_counts.get('test', 37)} test ({group_counts.get('test', 27)} groups), "
            f"with `{cross_overlaps}` cross-split proxy group overlaps.\n"
            "- **Follow-up internal benchmark caveat:** This is a follow-up group-aware "
            "internal evaluation on an already examined dataset rather than an external clinical "
            "validation, and true patient-level independence cannot be guaranteed without "
            "confirmed participant IDs.\n"
            "- **Experimental low-quality criterion:** Defined on validation data "
            f"(lower quartile Q1 Dice = {dice_cutoff:.5f}) prior to test evaluation, "
            "not as a clinical acceptance threshold.\n"
            "- **Uncalibrated uncertainty:** Single-pass normalized predictive entropy captures "
            "softmax class distribution ambiguity only; it is not calibrated probability of error "
            "and models can produce confident segmentation failures."
        )


if __name__ == "__main__":
    main()
