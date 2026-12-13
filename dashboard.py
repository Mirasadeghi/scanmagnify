"""ScanMagnify - Medical Imaging Quality Intelligence interactive dashboard."""

from __future__ import annotations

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

COLOR_PETROL_BLUE = "#376F85"
COLOR_MUTED_TEAL = "#318579"
COLOR_TERRACOTTA = "#BE624D"
COLOR_OCHRE = "#C49A45"
COLOR_SLATE_BLUE = "#687B9E"
COLOR_SAGE_GREEN = "#829B85"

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
        "subtitle": "L-R, P-A",
    },
    "Coronal": {
        "axis": 1,
        "col_key": "default_coronal",
        "labels": ("L", "R", "I", "S"),
        "subtitle": "L-R, I-S",
    },
    "Sagittal": {
        "axis": 0,
        "col_key": "default_sagittal",
        "labels": ("P", "A", "I", "S"),
        "subtitle": "P-A, I-S",
    },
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

    # Auto mode: prefer complete local research artifacts, otherwise clean public demo bundle.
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


def render_mri_triptych(
    sl_img: np.ndarray,
    sl_pred: np.ndarray,
    sl_gt: np.ndarray,
    sl_ent: np.ndarray,
    aspect: float,
    plane: str,
    slice_idx: int,
    overlay_opacity: float,
    eval_overlay: str,
    full_image_for_window: np.ndarray,
) -> plt.Figure:
    """Render synchronized 3-panel medical image viewer on a dark canvas."""
    cfg = PLANE_CONFIG[plane]
    xl, xr, yb, yt = cfg["labels"]

    vmin = float(np.percentile(full_image_for_window, 1.0))
    vmax = float(np.percentile(full_image_for_window, 99.5))
    if vmax <= vmin:
        vmax = vmin + 1.0

    fig, axes = plt.subplots(
        1,
        3,
        figsize=(12.2, 4.1),
        facecolor="#111111",
        gridspec_kw={"width_ratios": [1.0, 1.0, 1.12], "wspace": 0.08},
    )

    # Panel 1: Pure grayscale MRI (never tinted Burgundy)
    ax0 = axes[0]
    ax0.set_facecolor("#111111")
    ax0.imshow(sl_img, cmap="gray", origin="lower", aspect=aspect, vmin=vmin, vmax=vmax)
    ax0.set_title(f"Original MRI ({plane} #{slice_idx})", color="#ECE8E7", fontsize=10.5, pad=8)

    # Panel 2: Predicted segmentation overlay (+ optional evaluation-only layer)
    ax1 = axes[1]
    ax1.set_facecolor("#111111")
    ax1.imshow(sl_img, cmap="gray", origin="lower", aspect=aspect, vmin=vmin, vmax=vmax)

    if eval_overlay == "Error FP/FN (eval)":
        pred_fg = sl_pred > 0
        gt_fg = sl_gt > 0
        err_rgba = np.zeros((*sl_pred.shape, 4), dtype=np.float32)
        err_rgba[pred_fg & gt_fg] = [0.51, 0.61, 0.52, overlay_opacity * 0.7]  # TP: Sage
        err_rgba[pred_fg & (~gt_fg)] = [0.41, 0.48, 0.62, min(0.95, overlay_opacity + 0.2)]  # FP
        err_rgba[(~pred_fg) & gt_fg] = [0.75, 0.38, 0.30, min(0.95, overlay_opacity + 0.2)]  # FN
        ax1.imshow(err_rgba, origin="lower", aspect=aspect)
        ax1.set_title("Error map vs reference (eval-only)", color="#ECE8E7", fontsize=10.5, pad=8)
    else:
        seg_rgba = np.zeros((*sl_pred.shape, 4), dtype=np.float32)
        seg_rgba[sl_pred == 1] = [0.192, 0.522, 0.475, overlay_opacity]  # Anterior #318579
        seg_rgba[sl_pred == 2] = [0.769, 0.604, 0.271, overlay_opacity]  # Posterior #C49A45
        ax1.imshow(seg_rgba, origin="lower", aspect=aspect)
        if eval_overlay == "Ref contour (eval)":
            ax1.contour(
                (sl_gt == 1).astype(float),
                levels=[0.5],
                colors=["#7CE0D3"],
                linewidths=1.2,
                origin="lower",
            )
            ax1.contour(
                (sl_gt == 2).astype(float),
                levels=[0.5],
                colors=["#FFE09B"],
                linewidths=1.2,
                origin="lower",
            )
            ax1.set_title(
                "Prediction + reference contour (eval-only)",
                color="#ECE8E7",
                fontsize=10.5,
                pad=8,
            )
        else:
            ax1.set_title("Predicted segmentation", color="#ECE8E7", fontsize=10.5, pad=8)

    # Panel 3: Predictive uncertainty map with FIXED [0.0, 1.0] inferno scale
    ax2 = axes[2]
    ax2.set_facecolor("#111111")
    ent_im = ax2.imshow(
        sl_ent,
        cmap="inferno",
        origin="lower",
        aspect=aspect,
        vmin=0.0,
        vmax=1.0,
    )
    ax2.set_title("Normalized entropy (0 to 1)", color="#ECE8E7", fontsize=10.5, pad=8)
    cbar = fig.colorbar(ent_im, ax=ax2, fraction=0.046, pad=0.03)
    cbar.set_ticks([0.0, 0.25, 0.5, 0.75, 1.0])
    cbar.ax.tick_params(colors="#ECE8E7", labelsize=8)
    cbar.outline.set_edgecolor("#555555")

    orient_box = {"facecolor": "#111111", "alpha": 0.72, "edgecolor": "none", "pad": 1.6}
    for ax in axes:
        ax.set_xticks([])
        ax.set_yticks([])
        for spine in ax.spines.values():
            spine.set_edgecolor("#2A2A2A")
        ax.text(
            0.03,
            0.5,
            xl,
            transform=ax.transAxes,
            color="#ECE8E7",
            fontsize=8.5,
            fontweight="bold",
            va="center",
            ha="left",
            bbox=orient_box,
        )
        ax.text(
            0.97,
            0.5,
            xr,
            transform=ax.transAxes,
            color="#ECE8E7",
            fontsize=8.5,
            fontweight="bold",
            va="center",
            ha="right",
            bbox=orient_box,
        )
        ax.text(
            0.5,
            0.03,
            yb,
            transform=ax.transAxes,
            color="#ECE8E7",
            fontsize=8.5,
            fontweight="bold",
            va="bottom",
            ha="center",
            bbox=orient_box,
        )
        ax.text(
            0.5,
            0.97,
            yt,
            transform=ax.transAxes,
            color="#ECE8E7",
            fontsize=8.5,
            fontweight="bold",
            va="top",
            ha="center",
            bbox=orient_box,
        )

    fig.subplots_adjust(left=0.02, right=0.95, top=0.89, bottom=0.04)
    return fig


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


def _render_header(mode_cfg: dict[str, Any]) -> None:
    """Render compact Burgundy product header and concise disclosure strip."""
    box_style = (
        f"background:{BRAND_BURGUNDY}; color:{BRAND_CANVAS}; "
        "padding:1.05rem 1.35rem; border-radius:6px; margin-bottom:0.65rem;"
    )
    title_style = "font-size:1.45rem; font-weight:700; letter-spacing:-0.01em; line-height:1.2;"
    sub_style = f"font-size:0.95rem; font-weight:500; color:{BRAND_WARM_IVORY}; margin-top:0.15rem;"
    desc_style = f"font-size:0.85rem; color:{BRAND_WARM_IVORY}; opacity:0.92; margin-top:0.3rem;"
    st.html(
        f"""
        <div style="{box_style}">
            <div style="{title_style}">ScanMagnify</div>
            <div style="{sub_style}">Medical imaging quality intelligence</div>
            <div style="{desc_style}">
                Explore MRI segmentation, predictive uncertainty, and research
                quality review priorities.
            </div>
        </div>
        """
    )

    if mode_cfg["mode"] == "demo":
        mode_text = (
            "Public demo - precomputed research examples. "
            "Full model evaluation and reproducibility instructions are available on GitHub."
        )
    else:
        mode_text = "Research benchmark - local frozen test artifacts."

    st.caption(
        "**Research prototype. Not for diagnosis or clinical decision-making.** "
        f"| Mode: {mode_text}"
    )


def _sync_slice_default(case_df: pd.DataFrame, case_id: str, plane: str) -> None:
    """Update slice index to prediction-derived centroid when case or plane changes."""
    row = case_df.loc[case_df["case_id"] == case_id].iloc[0]
    col_key = PLANE_CONFIG[plane]["col_key"]
    st.session_state["viewer_slice"] = int(row[col_key])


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

    _render_header(mode_cfg)

    test_metrics = summary["test_metrics"]
    fd_metrics = summary["failure_detection"]
    split_counts = summary.get("split_counts", {})
    dice_cutoff = float(summary["frozen_low_quality_dice_threshold"])

    # Default simulator capacity is 20% illustrative budget (preserved across reruns)
    if "review_capacity_pct" not in st.session_state:
        st.session_state["review_capacity_pct"] = 20

    sim_active = simulate_review_policy(df, float(st.session_state["review_capacity_pct"]))

    # ------------------------------------------------------------------
    # Section 1 - Quality overview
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

    st.caption(
        f"Dataset: Task04 Hippocampus ({summary.get('dataset_license', 'CC-BY-SA 4.0')}) | "
        f"Splits (volume-level): {split_counts.get('train', '-')} train / "
        f"{split_counts.get('val', '-')} val / {split_counts.get('test', '-')} test | "
        f"Frozen validation Q1 Dice cutoff: {dice_cutoff:.3f} | "
        f"Policy: {summary.get('uncertainty_policy', 'Uncertainty ranking')}"
    )

    # ------------------------------------------------------------------
    # Section 2 - MRI segmentation viewer
    # ------------------------------------------------------------------
    st.subheader("MRI segmentation viewer")
    viewer_df = df[df["in_viewer"]].copy() if "in_viewer" in df.columns else df.copy()
    viewer_ids = viewer_df["case_id"].tolist()

    if mode_cfg["mode"] == "demo" and len(viewer_ids) < len(df):
        st.caption(
            f"Showing {len(viewer_ids)} representative precomputed test cases across the priority "
            f"spectrum; aggregate metrics and simulator cover all {len(df)} frozen test cases. "
            "Cropped 3D hippocampus ROI (T1-weighted MRI), not a whole-brain volume."
        )
    else:
        st.caption("Cropped 3D hippocampus ROI (T1-weighted MRI), not a whole-brain volume.")

    case_labels = {
        row["case_id"]: (
            f"Rank #{int(row['review_rank']):02d} | {row['case_id']} | "
            f"Uncertainty {row['uncertainty_score']:.3f} | "
            f"Dice {row['mean_dice']:.3f}"
        )
        for _, row in viewer_df.iterrows()
    }

    with st.container(horizontal=True, vertical_alignment="bottom"):
        selected_case = st.selectbox(
            "Benchmark case (ordered by review priority)",
            options=viewer_ids,
            format_func=lambda cid: case_labels[cid],
            key="viewer_case_id",
        )
        plane = st.segmented_control(
            "Viewing plane",
            options=["Axial", "Coronal", "Sagittal"],
            default="Sagittal",
            selection_mode="single",
            key="viewer_plane",
        )
        if plane is None:
            plane = "Sagittal"
        eval_overlay = st.segmented_control(
            "Evaluation-only overlay",
            options=[
                "Prediction",
                "Ref contour (eval)",
                "Error FP/FN (eval)",
            ],
            default="Prediction",
            selection_mode="single",
            key="viewer_eval_overlay",
        )
        if eval_overlay is None:
            eval_overlay = "Prediction"

    vol_img = viewer_arrays[f"{selected_case}__image"].astype(np.float32)
    axis_idx = PLANE_CONFIG[plane]["axis"]
    max_slice = int(vol_img.shape[axis_idx] - 1)

    prev_ctx = st.session_state.get("_viewer_ctx")
    cur_ctx = (selected_case, plane)
    if prev_ctx != cur_ctx or "viewer_slice" not in st.session_state:
        _sync_slice_default(viewer_df, selected_case, plane)
        st.session_state["_viewer_ctx"] = cur_ctx

    ctrl_bot = st.columns([2.0, 1.2])
    with ctrl_bot[0]:
        slice_label = (
            f"Synchronized {plane.lower()} slice index (default from predicted foreground centroid)"
        )
        slice_idx = st.slider(
            slice_label,
            min_value=0,
            max_value=max_slice,
            value=int(np.clip(st.session_state["viewer_slice"], 0, max_slice)),
            key="viewer_slice_slider",
        )
        st.session_state["viewer_slice"] = slice_idx
    with ctrl_bot[1]:
        overlay_opacity = st.slider(
            "Mask overlay opacity",
            min_value=0.0,
            max_value=1.0,
            value=0.55,
            step=0.05,
            key="viewer_opacity",
        )

    case_row = viewer_df.loc[viewer_df["case_id"] == selected_case].iloc[0]
    safeguard_text = "Triggered" if bool(case_row["is_empty_prediction"]) else "Not triggered"
    st.markdown(
        f"**Case:** `{selected_case}` | "
        f"**Review rank:** #{int(case_row['review_rank'])} of {len(df)} | "
        f"**Case uncertainty:** {case_row['uncertainty_score']:.4f} | "
        f"**Empty-mask safeguard:** {safeguard_text} | "
        f"**Experimental Dice (eval-only):** {case_row['mean_dice']:.4f} "
        f"(Ant {case_row['anterior_dice']:.3f}, Post {case_row['posterior_dice']:.3f})"
    )

    sl_img, sl_pred, sl_gt, sl_ent, aspect = extract_slice_bundle(
        viewer_arrays,
        selected_case,
        plane,
        slice_idx,
    )
    fig_mri = render_mri_triptych(
        sl_img=sl_img,
        sl_pred=sl_pred,
        sl_gt=sl_gt,
        sl_ent=sl_ent,
        aspect=aspect,
        plane=plane,
        slice_idx=slice_idx,
        overlay_opacity=overlay_opacity,
        eval_overlay=eval_overlay,
        full_image_for_window=vol_img,
    )
    st.pyplot(
        fig_mri,
        width="stretch",
        alt=(
            f"Synchronized {plane.lower()} slice {slice_idx} for {selected_case} showing "
            "grayscale MRI, predicted anterior and posterior hippocampus masks, "
            "and fixed-scale normalized entropy."
        ),
    )
    plt.close(fig_mri)

    st.caption(
        "Legend: Anterior hippocampus `#318579` (teal) | Posterior hippocampus `#C49A45` (amber) | "
        "Uncertainty `inferno` fixed 0.0 to 1.0 | "
        "Error overlay (eval-only): True Positive sage, False Positive slate blue, "
        "False Negative terracotta. Predictive entropy measures predicted class distribution "
        "uncertainty, not calibrated clinical failure probability."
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
    sim_20 = simulate_review_policy(df, review_capacity_pct=20.0)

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
        f"Predefined 20% review budget: uncertainty ranking flags {sim_20['n_reviewed']} cases "
        f"and captures {sim_20['low_quality_captured']} of {sim_20['low_quality_total']} "
        f"low-quality outputs ({cap20_pct:.1f}%) vs {sim_20['expected_random_captured']:.2f} "
        f"({rnd20_pct:.1f}%) expected under random selection. "
        f"Hypothetical workload estimate at {minutes_per_case:.1f} min/case: "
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
            f"{mean_dice_val:.4f} / {med_dice_val:.4f} "
            f"(SD {sd_dice_val:.4f}, IQR {iqr_dice_val:.4f})"
        ),
        "Per-class Dice (Anterior / Posterior)": (
            f"{test_metrics['mean_anterior_dice']:.4f} / {test_metrics['mean_posterior_dice']:.4f}"
        ),
        "Valid HD95 (Anterior / Posterior / Mean)": (
            f"{_fmt_opt(test_metrics['hd95_anterior_valid_mean_mm'], '.2f', ' mm')} "
            f"(undef: {test_metrics['hd95_anterior_undefined_count']}) | "
            f"{_fmt_opt(test_metrics['hd95_posterior_valid_mean_mm'], '.2f', ' mm')} "
            f"(undef: {test_metrics['hd95_posterior_undefined_count']}) | "
            f"{_fmt_opt(test_metrics['hd95_mean_valid_mm'], '.2f', ' mm')}"
        ),
        "Uncertainty-error Spearman correlation": (
            f"rho = {_fmt_opt(fd_metrics['spearman_rho'], '.3f')} "
            f"(p = {_fmt_opt(fd_metrics['spearman_p_value'], '.4f')})"
        ),
        "Failure detection AUROC / Average Precision": f"{auroc_str} / {ap_str}",
        "Empty-mask safeguard triggered": f"{test_metrics['empty_prediction_count']} cases",
        "Inference latency (CPU per volume)": (f"Mean {mean_lat:.1f} ms (median {med_lat:.1f} ms)"),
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
    grp_note = summary.get("grouping_note", "")
    with st.expander(
        "Dataset, methodology, and responsible AI limitations", icon=":material/info:"
    ):
        st.markdown(
            "- **Educational research prototype:** Not a medical device, not cleared by "
            "regulatory authorities (FDA/CE), and not intended for diagnosis, triage, "
            "or clinical decision-making.\n"
            f"- **Public dataset and grouping:** MSD Task04 Hippocampus ({ds_license}), "
            f"260 labeled cropped T1-weighted ROI volumes. {grp_note}\n"
            "- **Small test set and generalization:** Internal frozen test split has "
            f"{test_metrics['n_cases']} volumes from a single public benchmark; no external "
            "hospital or prospective clinical validation was performed.\n"
            "- **Experimental low-quality criterion:** Defined on validation data "
            f"(lower quartile Q1 Dice = {dice_cutoff:.4f}) prior to test evaluation, "
            "not as a clinical acceptance threshold.\n"
            "- **Uncalibrated uncertainty:** Normalized predictive entropy captures softmax "
            "class distribution ambiguity only; it is not calibrated probability of error and "
            "models can produce confident segmentation failures. Case-level aggregation uses "
            "dilated predicted foreground only."
        )


if __name__ == "__main__":
    main()
