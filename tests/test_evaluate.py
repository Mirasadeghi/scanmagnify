"""Unit tests for segmentation metrics, uncertainty ranking, and review simulation."""

from __future__ import annotations

import json
import math
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest

from dashboard import (
    RGB_AMBER,
    RGB_SAGE,
    RGB_SLATE,
    RGB_TERRACOTTA,
    compute_display_window,
    compute_error_overlay,
    compute_viewport_dimensions,
    load_dashboard_artifacts,
    render_entropy_colorbar_png,
    render_single_viewport,
    render_viewport_png,
    resolve_artifact_config,
)
from evaluate import (
    compute_dice_per_class,
    compute_failure_detection_metrics,
    compute_hd95_mm,
    compute_mean_foreground_dice,
    compute_review_capture_curve,
    compute_risk_coverage_curve,
    rank_cases_for_review,
    simulate_review_policy,
)
from train import create_or_load_splits, infer_proxy_group_id


def test_dice_perfect_disjoint_and_empty_mask_cases() -> None:
    gt = np.zeros((8, 8, 8), dtype=np.uint8)
    gt[2:5, 2:5, 2:5] = 1
    gt[5:7, 2:5, 2:5] = 2

    perfect = compute_dice_per_class(gt, gt)
    assert perfect[1] == pytest.approx(1.0)
    assert perfect[2] == pytest.approx(1.0)
    assert compute_mean_foreground_dice(perfect) == pytest.approx(1.0)

    disjoint = np.zeros_like(gt)
    disjoint[0:2, 0:2, 0:2] = 1
    disjoint[6:8, 6:8, 6:8] = 2
    disjoint_scores = compute_dice_per_class(disjoint, gt)
    assert disjoint_scores[1] == pytest.approx(0.0)
    assert disjoint_scores[2] == pytest.approx(0.0)

    # Empty pred with non-empty gt -> 0.0 (never excluded)
    empty = np.zeros_like(gt)
    empty_pred_scores = compute_dice_per_class(empty, gt)
    assert empty_pred_scores[1] == pytest.approx(0.0)
    assert empty_pred_scores[2] == pytest.approx(0.0)
    assert compute_mean_foreground_dice(empty_pred_scores) == pytest.approx(0.0)

    # Both empty -> 1.0
    both_empty = compute_dice_per_class(empty, empty)
    assert both_empty[1] == pytest.approx(1.0)
    assert both_empty[2] == pytest.approx(1.0)


def test_hd95_physical_spacing_and_undefined_empty_masks() -> None:
    gt = np.zeros((10, 10, 10), dtype=np.uint8)
    gt[2:5, 2:5, 2:5] = 1

    # Shift prediction by 1 voxel along z axis only
    pred = np.zeros_like(gt)
    pred[2:5, 2:5, 3:6] = 1

    hd_iso = compute_hd95_mm(pred, gt, spacing=(1.0, 1.0, 1.0), class_id=1)
    hd_aniso = compute_hd95_mm(pred, gt, spacing=(1.0, 1.0, 3.0), class_id=1)
    assert hd_iso == pytest.approx(1.0)
    assert hd_aniso == pytest.approx(3.0)

    # Missing prediction or reference class returns None (undefined)
    empty = np.zeros_like(gt)
    assert compute_hd95_mm(empty, gt, spacing=(1.0, 1.0, 1.0), class_id=1) is None
    assert compute_hd95_mm(pred, empty, spacing=(1.0, 1.0, 1.0), class_id=1) is None


def _sample_benchmark_df() -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "case_id": "case_b",
                "uncertainty_score": 0.40,
                "is_empty_prediction": False,
                "segmentation_error": 0.30,
                "is_low_quality": True,
            },
            {
                "case_id": "case_a",
                "uncertainty_score": 0.40,
                "is_empty_prediction": False,
                "segmentation_error": 0.10,
                "is_low_quality": False,
            },
            {
                "case_id": "case_c",
                "uncertainty_score": 0.10,
                "is_empty_prediction": True,
                "segmentation_error": 1.00,
                "is_low_quality": True,
            },
            {
                "case_id": "case_d",
                "uncertainty_score": 0.20,
                "is_empty_prediction": False,
                "segmentation_error": 0.05,
                "is_low_quality": False,
            },
            {
                "case_id": "case_e",
                "uncertainty_score": 0.15,
                "is_empty_prediction": False,
                "segmentation_error": 0.08,
                "is_low_quality": False,
            },
        ]
    )


def test_deterministic_ranking_and_empty_safeguard() -> None:
    df = _sample_benchmark_df()
    ranked = rank_cases_for_review(df)
    # Empty prediction ranks #1; tie at 0.40 breaks alphabetically (case_a before case_b)
    assert ranked["case_id"].tolist() == ["case_c", "case_a", "case_b", "case_d", "case_e"]
    assert ranked["review_rank"].tolist() == [1, 2, 3, 4, 5]


def test_review_simulator_rounding_random_and_workload() -> None:
    df = _sample_benchmark_df()
    # 20% of 5 cases -> floor(1.0) = 1 case flagged (case_c, which is low quality)
    sim20 = simulate_review_policy(df, review_capacity_pct=20.0, minutes_per_case=4.0)
    assert sim20["n_reviewed"] == 1
    assert sim20["n_unreviewed"] == 4
    assert sim20["low_quality_captured"] == 1
    assert sim20["low_quality_unreviewed"] == 1
    assert sim20["capture_rate"] == pytest.approx(0.5)
    assert sim20["expected_random_captured"] == pytest.approx(2 * 1 / 5)
    assert sim20["expected_random_capture_rate"] == pytest.approx(0.2)
    assert sim20["hypothetical_flagged_minutes"] == pytest.approx(4.0)
    assert sim20["hypothetical_all_cases_minutes"] == pytest.approx(20.0)

    # 39% of 5 = 1.95 -> floor rounding = 1 case
    sim39 = simulate_review_policy(df, review_capacity_pct=39.0)
    assert sim39["n_reviewed"] == 1


def test_risk_coverage_and_capture_boundaries() -> None:
    df = _sample_benchmark_df()
    rc = compute_risk_coverage_curve(df)
    assert len(rc) == len(df) + 1
    # Full review (100% reviewed -> 0% coverage) has None risk without ZeroDivisionError
    zero_cov = rc.loc[rc["n_unreviewed"] == 0].iloc[0]
    assert zero_cov["coverage"] == pytest.approx(0.0)
    assert zero_cov["uncertainty_risk"] is None or math.isnan(zero_cov["uncertainty_risk"])

    cap = compute_review_capture_curve(df)
    assert len(cap) == len(df) + 1
    assert cap.iloc[0]["uncertainty_capture_rate"] == pytest.approx(0.0)
    assert cap.iloc[-1]["uncertainty_capture_rate"] == pytest.approx(1.0)


def test_failure_detection_metrics_single_class_safe() -> None:
    df = _sample_benchmark_df()
    metrics = compute_failure_detection_metrics(df)
    assert metrics["auroc"] is not None
    assert metrics["average_precision"] is not None
    assert metrics["spearman_rho"] is not None

    single_class = df.copy()
    single_class["is_low_quality"] = False
    single_metrics = compute_failure_detection_metrics(single_class)
    assert single_metrics["auroc"] is None
    assert single_metrics["average_precision"] is None


def _write_minimal_bundle(bundle_dir: Path) -> None:
    bundle_dir.mkdir(parents=True, exist_ok=True)
    summary = {
        "dataset": "Hippocampus",
        "dataset_license": "CC-BY-SA 4.0",
        "split_counts": {"total_labeled": 10, "train": 6, "val": 2, "test": 2},
        "uncertainty_policy": "Uncertainty ranking with empty-mask safeguard",
        "frozen_low_quality_dice_threshold": 0.80,
        "test_metrics": {
            "n_cases": 2,
            "mean_foreground_dice": 0.82,
            "median_foreground_dice": 0.82,
            "std_foreground_dice": 0.05,
            "iqr_foreground_dice": 0.05,
            "mean_anterior_dice": 0.83,
            "mean_posterior_dice": 0.81,
            "hd95_anterior_valid_mean_mm": 1.5,
            "hd95_anterior_undefined_count": 0,
            "hd95_posterior_valid_mean_mm": 1.8,
            "hd95_posterior_undefined_count": 0,
            "hd95_mean_valid_mm": 1.65,
            "hd95_mean_undefined_count": 0,
            "mean_uncertainty_score": 0.25,
            "empty_prediction_count": 0,
            "mean_latency_ms": 12.0,
            "median_latency_ms": 12.0,
        },
        "failure_detection": {
            "spearman_rho": 0.5,
            "spearman_p_value": 0.5,
            "auroc": 1.0,
            "average_precision": 1.0,
            "low_quality_count": 1,
            "total_cases": 2,
        },
    }
    (bundle_dir / "evaluation_summary.json").write_text(json.dumps(summary), encoding="utf-8")

    df = pd.DataFrame(
        [
            {
                "case_id": "hippocampus_001",
                "mean_dice": 0.75,
                "anterior_dice": 0.76,
                "posterior_dice": 0.74,
                "segmentation_error": 0.25,
                "uncertainty_score": 0.35,
                "is_empty_prediction": False,
                "is_low_quality": True,
                "review_rank": 1,
                "default_sagittal": 4,
                "default_coronal": 4,
                "default_axial": 4,
                "in_viewer": True,
            },
            {
                "case_id": "hippocampus_002",
                "mean_dice": 0.89,
                "anterior_dice": 0.90,
                "posterior_dice": 0.88,
                "segmentation_error": 0.11,
                "uncertainty_score": 0.15,
                "is_empty_prediction": False,
                "is_low_quality": False,
                "review_rank": 2,
                "default_sagittal": 4,
                "default_coronal": 4,
                "default_axial": 4,
                "in_viewer": True,
            },
        ]
    )
    df.to_csv(bundle_dir / "case_results.csv", index=False)

    np.savez_compressed(
        bundle_dir / "viewer_cases.npz",
        hippocampus_001__image=np.zeros((8, 8, 8), dtype=np.float16),
        hippocampus_001__pred=np.zeros((8, 8, 8), dtype=np.uint8),
        hippocampus_001__gt=np.zeros((8, 8, 8), dtype=np.uint8),
        hippocampus_001__entropy=np.zeros((8, 8, 8), dtype=np.float16),
        hippocampus_001__spacing=np.ones(3, dtype=np.float32),
    )


def test_dashboard_missing_and_corrupted_artifacts(tmp_path: Path) -> None:
    # Missing both artifacts/ and demo_data/ raises explicit FileNotFoundError
    with pytest.raises(FileNotFoundError):
        resolve_artifact_config(base_dir=tmp_path, mode="auto")

    # Corrupted JSON raises explicit ValueError
    demo_dir = tmp_path / "demo_data"
    _write_minimal_bundle(demo_dir)
    (demo_dir / "evaluation_summary.json").write_text("{broken json", encoding="utf-8")
    with pytest.raises(ValueError, match="Corrupted"):
        load_dashboard_artifacts(demo_dir)


def test_standalone_public_demo_startup_without_artifacts_or_data(tmp_path: Path) -> None:
    # Simulate clean deployment with ONLY demo_data/ (no artifacts/, no data/, no torch)
    demo_dir = tmp_path / "demo_data"
    _write_minimal_bundle(demo_dir)

    cfg = resolve_artifact_config(base_dir=tmp_path, mode="auto")
    assert cfg["mode"] == "demo"
    assert cfg["data_dir"] == demo_dir

    summary, df, arrays, history = load_dashboard_artifacts(cfg["data_dir"])
    assert summary["test_metrics"]["n_cases"] == 2
    assert len(df) == 2
    assert "hippocampus_001__image" in arrays
    assert history is None


def test_display_window_and_error_overlay_class_swaps() -> None:
    vol = np.linspace(-2.0, 6.0, 64, dtype=np.float32).reshape(4, 4, 4)
    vmin_auto, vmax_auto = compute_display_window(vol, preset="Auto (1-99.5%)")
    vmin_high, vmax_high = compute_display_window(vol, preset="High contrast (5-95%)")
    assert vmax_auto > vmin_auto
    assert (vmax_high - vmin_high) < (vmax_auto - vmin_auto)

    vmin_c, vmax_c = compute_display_window(
        vol, preset="Custom", custom_level=1.0, custom_width=4.0
    )
    assert (vmin_c, vmax_c) == pytest.approx((-1.0, 3.0))

    # Build 2x2 slice covering exact match, Anterior/Posterior swap, FP, and FN
    pred = np.array([[1, 2], [1, 0]], dtype=np.uint8)
    gt = np.array([[1, 1], [0, 2]], dtype=np.uint8)

    fg_rgba = compute_error_overlay(pred, gt, mode="FG error", opacity=0.5)
    # In FG error, pred=2 vs gt=1 is still foreground TP (Sage)
    assert np.allclose(fg_rgba[0, 1, :3], RGB_SAGE)
    assert np.allclose(fg_rgba[1, 0, :3], RGB_SLATE)
    assert np.allclose(fg_rgba[1, 1, :3], RGB_TERRACOTTA)

    cls_rgba = compute_error_overlay(pred, gt, mode="Class error", opacity=0.5)
    # In Class error, pred=2 vs gt=1 is flagged as Anterior/Posterior swap (Amber)
    assert np.allclose(cls_rgba[0, 0, :3], RGB_SAGE)
    assert np.allclose(cls_rgba[0, 1, :3], RGB_AMBER)
    assert np.allclose(cls_rgba[1, 0, :3], RGB_SLATE)
    assert np.allclose(cls_rgba[1, 1, :3], RGB_TERRACOTTA)


def test_render_single_viewport_all_modes_preserves_inputs() -> None:
    sl_img = np.linspace(-1.0, 2.0, 24, dtype=np.float32).reshape(6, 4)
    sl_pred = np.zeros((6, 4), dtype=np.uint8)
    sl_pred[2:4, 1:3] = 1
    sl_gt = sl_pred.copy()
    sl_ent = np.full((6, 4), 0.25, dtype=np.float32)

    img_before = sl_img.copy()
    ent_before = sl_ent.copy()

    for kind in ("mri", "seg", "uncertainty", "eval"):
        fig = render_single_viewport(
            sl_img=sl_img,
            sl_pred=sl_pred,
            sl_gt=sl_gt,
            sl_ent=sl_ent,
            aspect=1.0,
            plane="Sagittal",
            vmin=-1.0,
            vmax=2.0,
            viewport_kind=kind,
            title=f"Test {kind}",
            smooth_display=(kind == "mri"),
            eval_mode="Class error",
            uncertainty_view="Heatmap over MRI",
        )
        assert fig is not None
        plt.close(fig)

    fig_ent_only = render_single_viewport(
        sl_img=sl_img,
        sl_pred=sl_pred,
        sl_gt=sl_gt,
        sl_ent=sl_ent,
        aspect=1.0,
        plane="Axial",
        vmin=-1.0,
        vmax=2.0,
        viewport_kind="uncertainty",
        title="Entropy only",
        uncertainty_view="Entropy only",
        uncertainty_cmap="magma",
    )
    assert fig_ent_only is not None
    plt.close(fig_ent_only)

    assert np.array_equal(sl_img, img_before)
    assert np.array_equal(sl_ent, ent_before)


def test_zoom_geometry_and_identical_viewport_png_dimensions() -> None:
    dims_70 = compute_viewport_dimensions((34, 52), aspect=1.0, zoom_pct=70)
    dims_100 = compute_viewport_dimensions((34, 52), aspect=1.0, zoom_pct=100)
    assert dims_70[0] < dims_100[0]
    assert dims_70[1] < dims_100[1]
    assert dims_70[0] == pytest.approx(round(dims_100[0] * 0.70), abs=2)

    sl_img = np.linspace(-1.0, 2.0, 34 * 52, dtype=np.float32).reshape(34, 52)
    sl_pred = np.zeros((34, 52), dtype=np.uint8)
    sl_pred[10:20, 15:30] = 1
    sl_gt = sl_pred.copy()
    sl_ent = np.full((34, 52), 0.15, dtype=np.float32)

    sizes = []
    for kind in ("mri", "seg", "uncertainty", "eval"):
        png = render_viewport_png(
            sl_img=sl_img,
            sl_pred=sl_pred,
            sl_gt=sl_gt,
            sl_ent=sl_ent,
            aspect=1.0,
            plane="Sagittal",
            vmin=-1.0,
            vmax=2.0,
            viewport_kind=kind,
            title=f"Viewport {kind}",
            viewport_px=dims_70,
        )
        assert png[:8] == b"\x89PNG\r\n\x1a\n"
        # PNG IHDR stores width & height as big-endian uint32 at bytes 16..24
        w = int.from_bytes(png[16:20], "big")
        h = int.from_bytes(png[20:24], "big")
        sizes.append((w, h))

    # All 4 viewports (including entropy) must have identical pixel dimensions
    assert len(set(sizes)) == 1

    cbar_png = render_entropy_colorbar_png(cmap_name="inferno", width_px=580)
    assert cbar_png[:8] == b"\x89PNG\r\n\x1a\n"


def test_proxy_group_isolation_and_split_completeness(tmp_path: Path) -> None:
    assert infer_proxy_group_id("hippocampus_001") == 1
    assert infer_proxy_group_id("hippocampus_002") == 1
    assert infer_proxy_group_id("hippocampus_003") == 2
    assert infer_proxy_group_id("hippocampus_004") == 2
    assert infer_proxy_group_id("hippocampus_359") == 180
    assert infer_proxy_group_id("hippocampus_360") == 180

    data_dir = tmp_path / "Task04"
    (data_dir / "imagesTr").mkdir(parents=True)
    (data_dir / "labelsTr").mkdir(parents=True)

    # 15 paired groups (IDs 1..30) + 4 singleton groups (IDs 31, 33, 35, 37)
    num_ids = list(range(1, 31)) + [31, 33, 35, 37]
    training_entries = []
    for nid in num_ids:
        cid = f"hippocampus_{nid:03d}"
        img_rel = f"imagesTr/{cid}.nii.gz"
        lbl_rel = f"labelsTr/{cid}.nii.gz"
        (data_dir / img_rel).write_bytes(b"")
        (data_dir / lbl_rel).write_bytes(b"")
        training_entries.append({"image": f"./{img_rel}", "label": f"./{lbl_rel}"})

    (data_dir / "dataset.json").write_text(
        json.dumps(
            {"name": "Hippocampus", "licence": "CC-BY-SA 4.0", "training": training_entries}
        ),
        encoding="utf-8",
    )

    splits_path = tmp_path / "splits.json"
    payload = create_or_load_splits(data_dir=data_dir, splits_path=splits_path, seed=42)

    tr = payload["splits"]["train"]
    va = payload["splits"]["val"]
    te = payload["splits"]["test"]
    all_assigned = tr + va + te
    assert len(all_assigned) == len(num_ids)
    assert len(set(all_assigned)) == len(num_ids)

    tr_g = {infer_proxy_group_id(c) for c in tr}
    va_g = {infer_proxy_group_id(c) for c in va}
    te_g = {infer_proxy_group_id(c) for c in te}
    assert not (tr_g & va_g)
    assert not (tr_g & te_g)
    assert not (va_g & te_g)
    assert payload["group_statistics"]["cross_split_group_overlaps"] == 0


def test_real_demo_bundle_benchmark_integrity() -> None:
    repo_root = Path(__file__).resolve().parent.parent
    cfg = resolve_artifact_config(base_dir=repo_root, mode="demo")
    summary, df, arrays, _ = load_dashboard_artifacts(cfg["data_dir"])

    assert summary["grouping"] == "proxy_bilateral_pairs"
    assert summary["test_metrics"]["n_cases"] == len(df)
    assert len(df) == summary["split_counts"]["test"]

    in_viewer_ids = df.loc[df["in_viewer"], "case_id"].tolist()
    assert len(in_viewer_ids) == summary["demo_viewer_case_count"]
    for cid in in_viewer_ids:
        assert f"{cid}__image" in arrays
        assert f"{cid}__pred" in arrays
        assert f"{cid}__gt" in arrays
        assert f"{cid}__entropy" in arrays

    for item in summary.get("illustrative_cases", []):
        assert item["case_id"] in in_viewer_ids
        row = df.loc[df["case_id"] == item["case_id"]].iloc[0]
        assert float(row["mean_dice"]) == pytest.approx(item["mean_dice"], abs=1e-4)
        assert float(row["uncertainty_score"]) == pytest.approx(item["uncertainty_score"], abs=1e-4)
        assert int(row["review_rank"]) == int(item["review_rank"])

    splits_file = repo_root / "artifacts" / "splits.json"
    if splits_file.is_file():
        splits = json.loads(splits_file.read_text(encoding="utf-8"))
        tr_g = {infer_proxy_group_id(c) for c in splits["splits"]["train"]}
        va_g = {infer_proxy_group_id(c) for c in splits["splits"]["val"]}
        te_g = {infer_proxy_group_id(c) for c in splits["splits"]["test"]}
        assert not (tr_g & va_g)
        assert not (tr_g & te_g)
        assert not (va_g & te_g)
