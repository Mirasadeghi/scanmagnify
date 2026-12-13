"""Unit tests for binary Whole Tumour metrics, ranking, simulator, and workstation."""

from __future__ import annotations

import json
import math
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest

from dashboard import (
    RGB_BLUE,
    RGB_EMERALD,
    RGB_PINK,
    compute_display_frame_bounds,
    compute_display_window,
    compute_error_overlay,
    compute_viewport_dimensions,
    extract_slice_bundle,
    format_p_value,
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
from train import FEASIBILITY_DEV_IDS, create_or_load_splits, select_deterministic_subset


def test_dice_perfect_disjoint_and_empty_mask_cases() -> None:
    gt = np.zeros((8, 8, 8), dtype=np.uint8)
    gt[2:6, 2:5, 2:5] = 1

    perfect = compute_dice_per_class(gt, gt, class_ids=(1,))
    assert perfect[1] == pytest.approx(1.0)
    assert compute_mean_foreground_dice(perfect) == pytest.approx(1.0)

    disjoint = np.zeros_like(gt)
    disjoint[0:2, 0:2, 0:2] = 1
    disjoint_scores = compute_dice_per_class(disjoint, gt, class_ids=(1,))
    assert disjoint_scores[1] == pytest.approx(0.0)

    empty = np.zeros_like(gt)
    empty_pred_scores = compute_dice_per_class(empty, gt, class_ids=(1,))
    assert empty_pred_scores[1] == pytest.approx(0.0)
    assert compute_mean_foreground_dice(empty_pred_scores) == pytest.approx(0.0)

    both_empty = compute_dice_per_class(empty, empty, class_ids=(1,))
    assert both_empty[1] == pytest.approx(1.0)


def test_hd95_physical_spacing_and_undefined_empty_masks() -> None:
    gt = np.zeros((10, 10, 10), dtype=np.uint8)
    gt[2:5, 2:5, 2:5] = 1

    pred = np.zeros_like(gt)
    pred[2:5, 2:5, 3:6] = 1

    hd_iso = compute_hd95_mm(pred, gt, spacing=(1.0, 1.0, 1.0), class_id=1)
    hd_aniso = compute_hd95_mm(pred, gt, spacing=(1.0, 1.0, 3.0), class_id=1)
    assert hd_iso == pytest.approx(1.0)
    assert hd_aniso == pytest.approx(3.0)

    empty = np.zeros_like(gt)
    assert compute_hd95_mm(empty, gt, spacing=(1.0, 1.0, 1.0), class_id=1) is None
    assert compute_hd95_mm(pred, empty, spacing=(1.0, 1.0, 1.0), class_id=1) is None


def _sample_benchmark_df() -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "case_id": "BRATS_002",
                "uncertainty_score": 0.40,
                "is_empty_prediction": False,
                "segmentation_error": 0.30,
                "is_low_quality": True,
            },
            {
                "case_id": "BRATS_001",
                "uncertainty_score": 0.40,
                "is_empty_prediction": False,
                "segmentation_error": 0.10,
                "is_low_quality": False,
            },
            {
                "case_id": "BRATS_003",
                "uncertainty_score": 0.10,
                "is_empty_prediction": True,
                "segmentation_error": 1.00,
                "is_low_quality": True,
            },
            {
                "case_id": "BRATS_004",
                "uncertainty_score": 0.20,
                "is_empty_prediction": False,
                "segmentation_error": 0.05,
                "is_low_quality": False,
            },
            {
                "case_id": "BRATS_005",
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
    assert ranked["case_id"].tolist() == [
        "BRATS_003",
        "BRATS_001",
        "BRATS_002",
        "BRATS_004",
        "BRATS_005",
    ]
    assert ranked["review_rank"].tolist() == [1, 2, 3, 4, 5]


def test_review_simulator_rounding_random_and_workload() -> None:
    df = _sample_benchmark_df()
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

    sim39 = simulate_review_policy(df, review_capacity_pct=39.0)
    assert sim39["n_reviewed"] == 1


def test_risk_coverage_and_capture_boundaries() -> None:
    df = _sample_benchmark_df()
    rc = compute_risk_coverage_curve(df)
    assert len(rc) == len(df) + 1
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

    assert format_p_value(4.663e-10) == "p < 0.001 (4.66e-10)"
    assert format_p_value(0.0421) == "p = 0.0421"
    assert format_p_value(None) == "Unavailable"


def _write_minimal_bundle(bundle_dir: Path) -> None:
    bundle_dir.mkdir(parents=True, exist_ok=True)
    summary = {
        "dataset": "Task01_BrainTumour",
        "dataset_license": "CC-BY-SA 4.0",
        "dataset_release": "2.0 04/05/2018",
        "split_counts": {"selected_total": 10, "train": 6, "val": 2, "test": 2},
        "uncertainty_policy": "Uncertainty ranking with empty-mask safeguard",
        "frozen_low_quality_dice_threshold": 0.80,
        "test_metrics": {
            "n_cases": 2,
            "mean_foreground_dice": 0.82,
            "median_foreground_dice": 0.82,
            "std_foreground_dice": 0.05,
            "iqr_foreground_dice": 0.05,
            "hd95_mean_valid_mm": 2.4,
            "hd95_median_valid_mm": 2.4,
            "hd95_undefined_count": 0,
            "mean_uncertainty_score": 0.25,
            "empty_prediction_count": 0,
            "mean_latency_ms": 120.0,
            "median_latency_ms": 120.0,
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
                "case_id": "BRATS_001",
                "mean_dice": 0.75,
                "whole_tumour_dice": 0.75,
                "segmentation_error": 0.25,
                "hd95_mm": 3.1,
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
                "case_id": "BRATS_002",
                "mean_dice": 0.89,
                "whole_tumour_dice": 0.89,
                "segmentation_error": 0.11,
                "hd95_mm": 1.7,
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
        BRATS_001__image=np.zeros((16, 16, 16), dtype=np.float16),
        BRATS_001__pred=np.zeros((16, 16, 16), dtype=np.uint8),
        BRATS_001__gt=np.zeros((16, 16, 16), dtype=np.uint8),
        BRATS_001__entropy=np.zeros((16, 16, 16), dtype=np.float16),
        BRATS_001__spacing=np.ones(3, dtype=np.float32),
    )


def test_dashboard_missing_and_corrupted_artifacts(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        resolve_artifact_config(base_dir=tmp_path, mode="auto")

    demo_dir = tmp_path / "demo_data"
    _write_minimal_bundle(demo_dir)
    (demo_dir / "evaluation_summary.json").write_text("{broken json", encoding="utf-8")
    with pytest.raises(ValueError, match="Corrupted"):
        load_dashboard_artifacts(demo_dir)


def test_standalone_public_demo_startup_without_artifacts_or_data(tmp_path: Path) -> None:
    demo_dir = tmp_path / "demo_data"
    _write_minimal_bundle(demo_dir)

    cfg = resolve_artifact_config(base_dir=tmp_path, mode="auto")
    assert cfg["mode"] == "demo"
    assert cfg["data_dir"] == demo_dir

    summary, df, arrays, history = load_dashboard_artifacts(cfg["data_dir"])
    assert summary["test_metrics"]["n_cases"] == 2
    assert len(df) == 2
    assert "BRATS_001__image" in arrays
    assert history is None


def test_display_window_tight_framing_and_error_overlay() -> None:
    vol = np.linspace(-2.0, 6.0, 64, dtype=np.float32).reshape(4, 4, 4)
    vmin_auto, vmax_auto = compute_display_window(vol, preset="Auto (1-99.5%)")
    vmin_high, vmax_high = compute_display_window(vol, preset="High contrast (5-95%)")
    assert vmax_auto > vmin_auto
    assert (vmax_high - vmin_high) < (vmax_auto - vmin_auto)

    # Skull-stripped MRI with 80% zeros should window over non-zero brain intensities
    skull = np.zeros((20, 20, 20), dtype=np.float32)
    skull[6:14, 6:14, 6:14] = np.linspace(0.2, 1.4, 512, dtype=np.float32).reshape(8, 8, 8)
    svmin, svmax = compute_display_window(skull, preset="Auto (1-99.5%)")
    assert svmin > 0.15
    assert svmax > svmin

    bounds = compute_display_frame_bounds(skull, margin=2)
    assert bounds == ((4, 16), (4, 16), (4, 16))

    arrays = {
        "C1__image": skull.astype(np.float16),
        "C1__pred": np.zeros((20, 20, 20), dtype=np.uint8),
        "C1__gt": np.zeros((20, 20, 20), dtype=np.uint8),
        "C1__entropy": np.zeros((20, 20, 20), dtype=np.float16),
        "C1__spacing": np.ones(3, dtype=np.float32),
    }
    sl_img, sl_pred, sl_gt, sl_ent, aspect = extract_slice_bundle(
        arrays, "C1", "Axial", 10, tight_frame=True, frame_margin=2
    )
    assert sl_img.shape == sl_pred.shape == sl_gt.shape == sl_ent.shape == (12, 12)
    assert aspect == pytest.approx(1.0)

    # High-contrast binary Whole Tumour error overlay (TP Emerald, FP Blue, FN Pink)
    pred = np.array([[1, 1], [0, 0]], dtype=np.uint8)
    gt = np.array([[1, 0], [1, 0]], dtype=np.uint8)
    err_rgba = compute_error_overlay(pred, gt, opacity=0.35)
    assert np.allclose(err_rgba[0, 0, :3], RGB_EMERALD)
    assert np.allclose(err_rgba[0, 1, :3], RGB_BLUE)
    assert np.allclose(err_rgba[1, 0, :3], RGB_PINK)
    assert err_rgba[1, 1, 3] == pytest.approx(0.0)


def test_render_single_viewport_all_modes_preserves_inputs() -> None:
    sl_img = np.linspace(0.0, 1.5, 48, dtype=np.float32).reshape(8, 6)
    sl_pred = np.zeros((8, 6), dtype=np.uint8)
    sl_pred[2:6, 1:4] = 1
    sl_gt = np.zeros((8, 6), dtype=np.uint8)
    sl_gt[3:7, 2:5] = 1
    sl_ent = np.full((8, 6), 0.30, dtype=np.float32)

    img_before = sl_img.copy()
    ent_before = sl_ent.copy()

    for kind in ("mri", "seg", "uncertainty", "eval"):
        fig = render_single_viewport(
            sl_img=sl_img,
            sl_pred=sl_pred,
            sl_gt=sl_gt,
            sl_ent=sl_ent,
            aspect=1.0,
            plane="Axial",
            vmin=0.0,
            vmax=1.5,
            viewport_kind=kind,
            title=f"Test {kind}",
            smooth_display=(kind == "mri"),
            eval_mode="Error map" if kind == "eval" else "Ref contours",
            uncertainty_cmap="plasma",
        )
        assert fig is not None
        plt.close(fig)

    for cmap in ("plasma", "inferno", "turbo"):
        fig_ent = render_single_viewport(
            sl_img=sl_img,
            sl_pred=sl_pred,
            sl_gt=sl_gt,
            sl_ent=sl_ent,
            aspect=1.0,
            plane="Axial",
            vmin=0.0,
            vmax=1.5,
            viewport_kind="uncertainty",
            title=f"Entropy {cmap}",
            uncertainty_view="Entropy only",
            uncertainty_cmap=cmap,
        )
        assert fig_ent is not None
        plt.close(fig_ent)

    assert np.array_equal(sl_img, img_before)
    assert np.array_equal(sl_ent, ent_before)


def test_zoom_geometry_and_identical_viewport_png_dimensions() -> None:
    dims_70 = compute_viewport_dimensions((180, 160), aspect=1.0, zoom_pct=70)
    dims_100 = compute_viewport_dimensions((180, 160), aspect=1.0, zoom_pct=100)
    assert dims_70[0] < dims_100[0]
    assert dims_70[1] < dims_100[1]

    sl_img = np.linspace(0.0, 1.5, 48 * 44, dtype=np.float32).reshape(48, 44)
    sl_pred = np.zeros((48, 44), dtype=np.uint8)
    sl_pred[15:30, 12:28] = 1
    sl_gt = sl_pred.copy()
    sl_ent = np.full((48, 44), 0.20, dtype=np.float32)

    sizes = []
    for kind in ("mri", "seg", "uncertainty", "eval"):
        png = render_viewport_png(
            sl_img=sl_img,
            sl_pred=sl_pred,
            sl_gt=sl_gt,
            sl_ent=sl_ent,
            aspect=1.0,
            plane="Axial",
            vmin=0.0,
            vmax=1.5,
            viewport_kind=kind,
            title=f"Viewport {kind}",
            viewport_px=dims_100,
        )
        assert png[:8] == b"\x89PNG\r\n\x1a\n"
        w = int.from_bytes(png[16:20], "big")
        h = int.from_bytes(png[20:24], "big")
        sizes.append((w, h))

    assert len(set(sizes)) == 1
    for cmap in ("plasma", "inferno", "turbo"):
        cbar_png = render_entropy_colorbar_png(cmap_name=cmap, width_px=580)
        assert cbar_png[:8] == b"\x89PNG\r\n\x1a\n"


def test_deterministic_subset_split_and_feasibility_exclusion(tmp_path: Path) -> None:
    all_ids = [f"BRATS_{i:03d}" for i in range(1, 485)]
    splits_a = select_deterministic_subset(
        all_ids, sample_count=200, train_count=120, val_count=40, test_count=40, seed=42
    )
    splits_b = select_deterministic_subset(
        all_ids, sample_count=200, train_count=120, val_count=40, test_count=40, seed=42
    )
    assert splits_a == splits_b
    assert len(splits_a["train"]) == 120
    assert len(splits_a["val"]) == 40
    assert len(splits_a["test"]) == 40
    assert not (set(splits_a["train"]) & set(splits_a["val"]))
    assert not (set(splits_a["train"]) & set(splits_a["test"]))
    assert not (set(splits_a["val"]) & set(splits_a["test"]))
    assert not (set(splits_a["test"]) & set(FEASIBILITY_DEV_IDS))

    data_dir = tmp_path / "Task01"
    data_dir.mkdir(parents=True)
    entries = [
        {"image": f"./imagesTr/{c}.nii.gz", "label": f"./labelsTr/{c}.nii.gz"} for c in all_ids[:20]
    ]
    (data_dir / "dataset.json").write_text(
        json.dumps({"name": "BRATS", "licence": "CC-BY-SA 4.0", "training": entries}),
        encoding="utf-8",
    )
    splits_meta = create_or_load_splits(data_dir=data_dir, splits_path=tmp_path / "splits.json")
    assert splits_meta["counts"]["selected_total"] == 20
    assert not splits_meta["feasibility_ids_in_test"]


def test_real_demo_bundle_benchmark_integrity() -> None:
    repo_root = Path(__file__).resolve().parent.parent
    cfg = resolve_artifact_config(base_dir=repo_root, mode="demo")
    summary, df, arrays, _ = load_dashboard_artifacts(cfg["data_dir"])

    assert summary["dataset"] == "Task01_BrainTumour"
    assert summary["test_metrics"]["n_cases"] == len(df)
    assert len(df) == summary["split_counts"]["test"]

    in_viewer_ids = df.loc[df["in_viewer"], "case_id"].tolist()
    assert 6 <= len(in_viewer_ids) <= 10
    assert len(in_viewer_ids) == summary["demo_viewer_case_count"]
    for cid in in_viewer_ids:
        assert f"{cid}__image" in arrays
        assert f"{cid}__pred" in arrays
        assert f"{cid}__gt" in arrays
        assert f"{cid}__entropy" in arrays
        assert set(np.unique(arrays[f"{cid}__pred"]).tolist()).issubset({0, 1})
        assert set(np.unique(arrays[f"{cid}__gt"]).tolist()).issubset({0, 1})

    for item in summary.get("illustrative_cases", []):
        assert item["case_id"] in in_viewer_ids
        row = df.loc[df["case_id"] == item["case_id"]].iloc[0]
        assert float(row["mean_dice"]) == pytest.approx(item["mean_dice"], abs=1e-4)
        assert float(row["uncertainty_score"]) == pytest.approx(item["uncertainty_score"], abs=1e-4)
        assert int(row["review_rank"]) == int(item["review_rank"])

    splits_file = repo_root / "artifacts" / "splits.json"
    if splits_file.is_file():
        splits = json.loads(splits_file.read_text(encoding="utf-8"))
        tr = set(splits["splits"]["train"])
        va = set(splits["splits"]["val"])
        te = set(splits["splits"]["test"])
        assert not (tr & va)
        assert not (tr & te)
        assert not (va & te)
        assert not (te & set(FEASIBILITY_DEV_IDS))
