"""Reusable segmentation metrics, uncertainty ranking, and review policy evaluation."""

from __future__ import annotations

import argparse
import json
import math
import shutil
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.ndimage import binary_erosion, distance_transform_edt, generate_binary_structure
from scipy.stats import spearmanr
from sklearn.metrics import average_precision_score, roc_auc_score

FOREGROUND_CLASSES = (1,)
CLASS_NAMES = {1: "whole_tumour"}
POLICY_NAME = "Uncertainty ranking with empty-mask safeguard"


def compute_dice_per_class(
    pred_mask: np.ndarray,
    gt_mask: np.ndarray,
    class_ids: tuple[int, ...] = FOREGROUND_CLASSES,
) -> dict[int, float]:
    """Compute per-class Dice with explicit empty-mask handling.

    - Both empty: 1.0
    - Exactly one empty: 0.0 (failed segmentation is never silently excluded)
    """
    if pred_mask.shape != gt_mask.shape:
        raise ValueError(f"Shape mismatch: pred {pred_mask.shape} vs gt {gt_mask.shape}")

    scores: dict[int, float] = {}
    for cid in class_ids:
        pred_c = pred_mask == cid
        gt_c = gt_mask == cid
        pred_sum = int(np.sum(pred_c))
        gt_sum = int(np.sum(gt_c))
        if pred_sum == 0 and gt_sum == 0:
            scores[cid] = 1.0
        elif pred_sum == 0 or gt_sum == 0:
            scores[cid] = 0.0
        else:
            intersection = int(np.sum(pred_c & gt_c))
            scores[cid] = float((2.0 * intersection) / (pred_sum + gt_sum))
    return scores


def compute_mean_foreground_dice(per_class_dice: dict[int, float]) -> float:
    """Compute macro-average foreground Dice across classes."""
    if not per_class_dice:
        raise ValueError("per_class_dice must not be empty")
    return float(np.mean(list(per_class_dice.values())))


def compute_hd95_mm(
    pred_mask: np.ndarray,
    gt_mask: np.ndarray,
    spacing: tuple[float, float, float],
    class_id: int = 1,
) -> float | None:
    """Compute symmetric 95th percentile Hausdorff distance in millimeters.

    Returns None when either prediction or reference mask for class_id is empty.
    """
    if pred_mask.shape != gt_mask.shape:
        raise ValueError(f"Shape mismatch: pred {pred_mask.shape} vs gt {gt_mask.shape}")

    pred_c = pred_mask == class_id
    gt_c = gt_mask == class_id
    if not np.any(pred_c) or not np.any(gt_c):
        return None

    struct = generate_binary_structure(3, 1)
    pred_surface = pred_c ^ binary_erosion(pred_c, structure=struct, border_value=0)
    gt_surface = gt_c ^ binary_erosion(gt_c, structure=struct, border_value=0)

    if not np.any(pred_surface):
        pred_surface = pred_c
    if not np.any(gt_surface):
        gt_surface = gt_c

    dt_to_gt = distance_transform_edt(~gt_surface, sampling=spacing)
    dt_to_pred = distance_transform_edt(~pred_surface, sampling=spacing)

    d_pred_to_gt = dt_to_gt[pred_surface]
    d_gt_to_pred = dt_to_pred[gt_surface]
    all_distances = np.concatenate([d_pred_to_gt, d_gt_to_pred])
    return float(np.percentile(all_distances, 95))


def rank_cases_for_review(df: pd.DataFrame) -> pd.DataFrame:
    """Sort cases deterministically by empty-mask safeguard, uncertainty score, and case_id."""
    required = {"case_id", "uncertainty_score", "is_empty_prediction"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Missing required columns for ranking: {sorted(missing)}")

    ranked = df.copy()
    ranked["is_empty_prediction"] = ranked["is_empty_prediction"].astype(bool)
    ranked["uncertainty_score"] = ranked["uncertainty_score"].astype(float)
    ranked["case_id"] = ranked["case_id"].astype(str)
    ranked = ranked.sort_values(
        by=["is_empty_prediction", "uncertainty_score", "case_id"],
        ascending=[False, False, True],
        kind="mergesort",
    ).reset_index(drop=True)
    ranked["review_rank"] = np.arange(1, len(ranked) + 1, dtype=int)
    return ranked


def compute_failure_detection_metrics(df: pd.DataFrame) -> dict[str, float | int | None]:
    """Evaluate correlation and failure-detection discrimination against reference error."""
    if df.empty:
        raise ValueError("Cannot compute failure detection metrics on empty DataFrame")

    ranked = rank_cases_for_review(df)
    priority_scores = np.where(
        ranked["is_empty_prediction"].to_numpy(),
        2.0,
        ranked["uncertainty_score"].to_numpy(dtype=float),
    )
    errors = ranked["segmentation_error"].to_numpy(dtype=float)
    low_q = ranked["is_low_quality"].to_numpy(dtype=int)

    if np.unique(ranked["uncertainty_score"]).size > 1 and np.unique(errors).size > 1:
        rho_raw, p_raw = spearmanr(ranked["uncertainty_score"].to_numpy(dtype=float), errors)
        spearman_rho = None if np.isnan(rho_raw) else float(rho_raw)
        spearman_p = None if np.isnan(p_raw) else float(p_raw)
    else:
        spearman_rho = None
        spearman_p = None

    if np.unique(priority_scores).size > 1 and np.unique(errors).size > 1:
        rho_p, p_p = spearmanr(priority_scores, errors)
        policy_spearman_rho = None if np.isnan(rho_p) else float(rho_p)
        policy_spearman_p = None if np.isnan(p_p) else float(p_p)
    else:
        policy_spearman_rho = None
        policy_spearman_p = None

    if np.unique(low_q).size == 2:
        auroc = float(roc_auc_score(low_q, priority_scores))
        avg_precision = float(average_precision_score(low_q, priority_scores))
    else:
        auroc = None
        avg_precision = None

    return {
        "spearman_rho": spearman_rho,
        "spearman_p_value": spearman_p,
        "policy_spearman_rho": policy_spearman_rho,
        "policy_spearman_p_value": policy_spearman_p,
        "auroc": auroc,
        "average_precision": avg_precision,
        "low_quality_count": int(np.sum(low_q)),
        "total_cases": int(len(ranked)),
    }


def simulate_review_policy(
    df: pd.DataFrame,
    review_capacity_pct: float,
    minutes_per_case: float | None = None,
) -> dict[str, Any]:
    """Evaluate uncertainty-ranked review vs analytical random baseline at a given budget."""
    if not 0.0 <= review_capacity_pct <= 100.0:
        raise ValueError(f"review_capacity_pct must be in [0, 100], got {review_capacity_pct}")
    if df.empty:
        raise ValueError("Cannot simulate review policy on empty DataFrame")

    ranked = rank_cases_for_review(df)
    n_total = len(ranked)
    n_reviewed = int(math.floor(n_total * (review_capacity_pct / 100.0)))
    n_reviewed = max(0, min(n_total, n_reviewed))
    n_unreviewed = n_total - n_reviewed

    low_q_flags = ranked["is_low_quality"].to_numpy(dtype=bool)
    errors = ranked["segmentation_error"].to_numpy(dtype=float)
    low_quality_total = int(np.sum(low_q_flags))

    reviewed_slice = low_q_flags[:n_reviewed]
    unreviewed_errors = errors[n_reviewed:]

    low_quality_captured = int(np.sum(reviewed_slice))
    low_quality_unreviewed = low_quality_total - low_quality_captured
    capture_rate = (low_quality_captured / low_quality_total) if low_quality_total > 0 else None

    expected_random_captured = (low_quality_total * n_reviewed / n_total) if n_total > 0 else 0.0
    expected_random_capture_rate = (n_reviewed / n_total) if low_quality_total > 0 else None

    oracle_df = ranked.sort_values(by="segmentation_error", ascending=False, kind="mergesort")
    oracle_captured = int(np.sum(oracle_df["is_low_quality"].to_numpy(dtype=bool)[:n_reviewed]))
    oracle_capture_rate = (oracle_captured / low_quality_total) if low_quality_total > 0 else None
    oracle_unreviewed_errors = oracle_df["segmentation_error"].to_numpy(dtype=float)[n_reviewed:]

    mean_unreviewed_error = float(np.mean(unreviewed_errors)) if n_unreviewed > 0 else None
    random_mean_unreviewed_error = float(np.mean(errors)) if n_unreviewed > 0 else None
    oracle_mean_unreviewed_error = (
        float(np.mean(oracle_unreviewed_errors)) if n_unreviewed > 0 else None
    )

    workload_pct = (n_reviewed / n_total) * 100.0 if n_total > 0 else 0.0
    result: dict[str, Any] = {
        "review_capacity_pct": float(review_capacity_pct),
        "n_total": n_total,
        "n_reviewed": n_reviewed,
        "n_unreviewed": n_unreviewed,
        "low_quality_total": low_quality_total,
        "low_quality_captured": low_quality_captured,
        "low_quality_unreviewed": low_quality_unreviewed,
        "capture_rate": capture_rate,
        "expected_random_captured": float(expected_random_captured),
        "expected_random_capture_rate": expected_random_capture_rate,
        "oracle_captured": oracle_captured,
        "oracle_capture_rate": oracle_capture_rate,
        "mean_unreviewed_error": mean_unreviewed_error,
        "random_mean_unreviewed_error": random_mean_unreviewed_error,
        "oracle_mean_unreviewed_error": oracle_mean_unreviewed_error,
        "review_workload_pct": float(workload_pct),
        "flagged_case_ids": ranked["case_id"].iloc[:n_reviewed].tolist(),
    }

    if minutes_per_case is not None:
        if minutes_per_case < 0:
            raise ValueError("minutes_per_case must be non-negative")
        result["hypothetical_minutes_per_case"] = float(minutes_per_case)
        result["hypothetical_flagged_minutes"] = float(n_reviewed * minutes_per_case)
        result["hypothetical_all_cases_minutes"] = float(n_total * minutes_per_case)

    return result


def compute_review_capture_curve(df: pd.DataFrame) -> pd.DataFrame:
    """Compute low-quality capture rates across all review capacities 0..N cases."""
    ranked = rank_cases_for_review(df)
    n_total = len(ranked)
    rows: list[dict[str, Any]] = []
    for k in range(0, n_total + 1):
        pct = (k / n_total) * 100.0 if n_total > 0 else 0.0
        sim = simulate_review_policy(ranked, pct)
        rows.append(
            {
                "n_reviewed": sim["n_reviewed"],
                "review_capacity_pct": pct,
                "uncertainty_capture_rate": sim["capture_rate"],
                "random_capture_rate": sim["expected_random_capture_rate"],
                "oracle_capture_rate": sim["oracle_capture_rate"],
                "uncertainty_captured": sim["low_quality_captured"],
                "random_captured": sim["expected_random_captured"],
                "oracle_captured": sim["oracle_captured"],
            }
        )
    return pd.DataFrame(rows)


def compute_risk_coverage_curve(df: pd.DataFrame) -> pd.DataFrame:
    """Compute risk (mean unreviewed segmentation error) vs coverage (unreviewed fraction)."""
    ranked = rank_cases_for_review(df)
    n_total = len(ranked)
    rows: list[dict[str, Any]] = []
    for n_reviewed in range(0, n_total + 1):
        n_unreviewed = n_total - n_reviewed
        coverage = n_unreviewed / n_total if n_total > 0 else 0.0
        pct = (n_reviewed / n_total) * 100.0 if n_total > 0 else 0.0
        sim = simulate_review_policy(ranked, pct)
        rows.append(
            {
                "n_reviewed": n_reviewed,
                "n_unreviewed": n_unreviewed,
                "coverage": coverage,
                "coverage_pct": coverage * 100.0,
                "uncertainty_risk": sim["mean_unreviewed_error"],
                "random_risk": sim["random_mean_unreviewed_error"],
                "oracle_risk": sim["oracle_mean_unreviewed_error"],
            }
        )
    return pd.DataFrame(rows)


def _evaluate_cases_with_model(
    model: Any,
    data_dir: Path,
    case_ids: list[str],
    device: Any,
    dilation_iterations: int,
    collect_arrays: bool = True,
) -> tuple[pd.DataFrame, dict[str, np.ndarray], float]:
    """Run deterministic inference on canonical full-brain volumes and compute metrics."""
    from model import (
        binarize_whole_tumour,
        compute_case_uncertainty,
        extract_flair_channel,
        load_nifti_canonical,
        predict_volume,
        select_default_slices,
    )

    records: list[dict[str, Any]] = []
    arrays: dict[str, np.ndarray] = {}
    max_fp16_abs_diff = 0.0

    for cid in case_ids:
        img_path = data_dir / "imagesTr_flair" / f"{cid}.nii.gz"
        lbl_path = data_dir / "labelsTr_wt" / f"{cid}.nii.gz"
        if not img_path.exists():
            img_path = data_dir / "imagesTr" / f"{cid}.nii.gz"
            lbl_path = data_dir / "labelsTr" / f"{cid}.nii.gz"

        raw_img, spacing, _ = load_nifti_canonical(img_path, dtype=np.float32)
        raw_lbl, _, _ = load_nifti_canonical(lbl_path, dtype=np.uint8)
        image = extract_flair_channel(raw_img, flair_index=0)
        gt_mask = binarize_whole_tumour(raw_lbl)

        pred_mask, entropy_map, _, latency_ms = predict_volume(model, image, device=device)
        uncertainty_score, is_empty_pred = compute_case_uncertainty(
            pred_mask,
            entropy_map,
            dilation_iterations=dilation_iterations,
        )

        per_class_dice = compute_dice_per_class(pred_mask, gt_mask, class_ids=FOREGROUND_CLASSES)
        mean_dice = compute_mean_foreground_dice(per_class_dice)
        seg_error = 1.0 - mean_dice
        hd95_wt = compute_hd95_mm(pred_mask, gt_mask, spacing, class_id=1)

        slices = select_default_slices(pred_mask, image=image)
        records.append(
            {
                "case_id": cid,
                "mean_dice": round(mean_dice, 6),
                "whole_tumour_dice": round(per_class_dice[1], 6),
                "segmentation_error": round(seg_error, 6),
                "hd95_mm": None if hd95_wt is None else round(hd95_wt, 4),
                "uncertainty_score": round(uncertainty_score, 6),
                "is_empty_prediction": bool(is_empty_pred),
                "latency_ms": round(latency_ms, 2),
                "default_axial": slices["axial"],
                "default_coronal": slices["coronal"],
                "default_sagittal": slices["sagittal"],
                "pred_fg_voxels": int(np.sum(pred_mask > 0)),
                "gt_fg_voxels": int(np.sum(gt_mask > 0)),
            }
        )

        if collect_arrays:
            # Store display-scaled FLAIR keeping skull-stripped zero background strictly 0.0
            nz_vals = image[image > 0]
            scale_ref = float(np.percentile(nz_vals, 99.5)) if nz_vals.size > 0 else 1.0
            scale_ref = scale_ref if scale_ref > 1e-8 else 1.0
            scaled_f32 = np.clip(image / scale_ref, 0.0, 4.0).astype(np.float32)
            scaled_f16 = scaled_f32.astype(np.float16)
            diff = float(np.max(np.abs(scaled_f32 - scaled_f16.astype(np.float32))))
            if diff > max_fp16_abs_diff:
                max_fp16_abs_diff = diff

            arrays[f"{cid}__image"] = scaled_f16
            arrays[f"{cid}__pred"] = pred_mask.astype(np.uint8)
            arrays[f"{cid}__gt"] = gt_mask.astype(np.uint8)
            arrays[f"{cid}__entropy"] = entropy_map.astype(np.float16)
            arrays[f"{cid}__spacing"] = np.asarray(spacing, dtype=np.float32)

    return pd.DataFrame(records), arrays, max_fp16_abs_diff


def _select_illustrative_cases(ranked_df: pd.DataFrame) -> list[dict[str, Any]]:
    """Select illustrative benchmark cases dynamically using descriptive criteria.

    Never fabricates a low-uncertainty failure if none falls below the median uncertainty.
    """
    n_cases = len(ranked_df)
    if n_cases == 0:
        return []

    illustrative: list[dict[str, Any]] = []
    used_ids: set[str] = set()
    med_unc = float(ranked_df["uncertainty_score"].median())
    med_dice = float(ranked_df["mean_dice"].median())

    low_q_df = ranked_df[ranked_df["is_low_quality"]]
    if not low_q_df.empty:
        cand = low_q_df.sort_values(
            by=["uncertainty_score", "mean_dice", "case_id"],
            ascending=[True, True, True],
            kind="mergesort",
        ).iloc[0]
        if float(cand["uncertainty_score"]) < med_unc:
            cid = str(cand["case_id"])
            used_ids.add(cid)
            illustrative.append(
                {
                    "case_id": cid,
                    "role": "low_uncertainty_failure",
                    "button_label": (
                        f"Low-unc failure: {cid} "
                        f"(Dice {cand['mean_dice']:.3f}, Rank #{int(cand['review_rank'])})"
                    ),
                    "description": (
                        "Observed low-quality Whole Tumour segmentation with "
                        "below-median predictive uncertainty."
                    ),
                    "mean_dice": round(float(cand["mean_dice"]), 5),
                    "uncertainty_score": round(float(cand["uncertainty_score"]), 5),
                    "review_rank": int(cand["review_rank"]),
                }
            )

    n_budget_20 = max(1, math.floor(n_cases * 0.20))
    flagged_high_dice = ranked_df[
        (ranked_df["review_rank"] <= n_budget_20)
        & (ranked_df["mean_dice"] >= med_dice)
        & (~ranked_df["case_id"].isin(used_ids))
    ]
    if not flagged_high_dice.empty:
        cand2 = flagged_high_dice.sort_values(
            by=["mean_dice", "review_rank"],
            ascending=[False, True],
            kind="mergesort",
        ).iloc[0]
        cid2 = str(cand2["case_id"])
        illustrative.append(
            {
                "case_id": cid2,
                "role": "high_dice_high_uncertainty",
                "button_label": (
                    f"High-Dice / high-unc: {cid2} "
                    f"(Dice {cand2['mean_dice']:.3f}, Rank #{int(cand2['review_rank'])})"
                ),
                "description": (
                    "Above-median Whole Tumour Dice case ranked in the top 20% "
                    "review priority queue."
                ),
                "mean_dice": round(float(cand2["mean_dice"]), 5),
                "uncertainty_score": round(float(cand2["uncertainty_score"]), 5),
                "review_rank": int(cand2["review_rank"]),
            }
        )
    else:
        remaining = ranked_df[~ranked_df["case_id"].isin(used_ids)].copy()
        if not remaining.empty:
            remaining["dist_med"] = (remaining["mean_dice"] - med_dice).abs()
            cand2 = remaining.sort_values(by=["dist_med", "case_id"], kind="mergesort").iloc[0]
            cid2 = str(cand2["case_id"])
            illustrative.append(
                {
                    "case_id": cid2,
                    "role": "typical_case",
                    "button_label": (
                        f"Typical case: {cid2} "
                        f"(Dice {cand2['mean_dice']:.3f}, Rank #{int(cand2['review_rank'])})"
                    ),
                    "description": "Case nearest the frozen test median Whole Tumour Dice.",
                    "mean_dice": round(float(cand2["mean_dice"]), 5),
                    "uncertainty_score": round(float(cand2["uncertainty_score"]), 5),
                    "review_rank": int(cand2["review_rank"]),
                }
            )

    return illustrative


def _build_demo_bundle(
    artifacts_dir: Path,
    demo_dir: Path,
    ranked_df: pd.DataFrame,
    arrays: dict[str, np.ndarray],
    summary: dict[str, Any],
    splits_meta: dict[str, Any],
    max_demo_cases: int = 8,
) -> float:
    """Create a lightweight full-brain public demo bundle without PyTorch checkpoints."""
    demo_dir.mkdir(parents=True, exist_ok=True)
    n_cases = len(ranked_df)
    target_n = min(max_demo_cases, n_cases)

    # Select informative examples across top, mid, and bottom review ranks plus illustrative cases.
    illustrative_ids = [item["case_id"] for item in summary.get("illustrative_cases", [])]
    top_ids = ranked_df.iloc[: min(3, n_cases)]["case_id"].tolist()
    mid_start = max(0, (n_cases // 2) - 1)
    mid_ids = ranked_df.iloc[mid_start : min(mid_start + 3, n_cases)]["case_id"].tolist()
    bot_ids = ranked_df.iloc[max(0, n_cases - 2) :]["case_id"].tolist()

    ordered_candidates: list[str] = []
    for cid in illustrative_ids + top_ids + mid_ids + bot_ids:
        if cid not in ordered_candidates:
            ordered_candidates.append(cid)
        if len(ordered_candidates) >= target_n:
            break

    rank_order = {cid: i for i, cid in enumerate(ranked_df["case_id"].tolist())}
    demo_case_ids = sorted(ordered_candidates, key=lambda cid: rank_order[cid])

    demo_arrays: dict[str, np.ndarray] = {}
    max_demo_ent_err = 0.0
    for cid in demo_case_ids:
        for suffix in ("image", "pred", "gt", "spacing"):
            key = f"{cid}__{suffix}"
            demo_arrays[key] = arrays[key]
        ent_raw = arrays[f"{cid}__entropy"].astype(np.float32)
        ent_q = (np.round(ent_raw * 256.0) / 256.0).astype(np.float16)
        ent_err = float(np.max(np.abs(ent_raw - ent_q.astype(np.float32))))
        if ent_err > max_demo_ent_err:
            max_demo_ent_err = ent_err
        demo_arrays[f"{cid}__entropy"] = ent_q

    demo_npz_path = demo_dir / "viewer_cases.npz"
    np.savez_compressed(demo_npz_path, **demo_arrays)
    demo_npz_mib = demo_npz_path.stat().st_size / (1024.0**2)

    demo_df = ranked_df.copy()
    demo_df["in_viewer"] = demo_df["case_id"].isin(demo_case_ids)
    demo_df.to_csv(demo_dir / "case_results.csv", index=False)

    demo_summary = dict(summary)
    demo_summary["demo_viewer_case_count"] = len(demo_case_ids)
    demo_summary["demo_viewer_case_ids"] = demo_case_ids
    demo_summary["demo_viewer_npz_mib"] = round(demo_npz_mib, 2)
    demo_summary["max_demo_entropy_abs_error"] = round(max_demo_ent_err, 6)
    with (demo_dir / "evaluation_summary.json").open("w", encoding="utf-8") as handle:
        json.dump(demo_summary, handle, indent=2)

    hist_src = artifacts_dir / "training_history.json"
    if hist_src.exists():
        shutil.copy2(hist_src, demo_dir / "training_history.json")

    ds_lic = splits_meta.get("license", "CC-BY-SA 4.0")
    ds_ref = splits_meta.get("reference", "https://www.med.upenn.edu/sbia/brats2017.html")
    ds_rel = splits_meta.get("release", "2.0 04/05/2018")
    max_img_err = float(summary.get("max_float16_image_abs_error", 0.0))
    attribution = (
        "# Public Demo Data Attribution and CC BY-SA 4.0 Notice\n\n"
        f"- **Title:** Medical Segmentation Decathlon - Task01 BrainTumour (`release {ds_rel}`)\n"
        "- **Source / Benchmark Origin:** BraTS 2016 and 2017 multi-institutional preoperative "
        f"glioma MRI benchmark ({ds_ref}) via Medical Segmentation Decathlon "
        "(Simpson et al., 2019; Antonelli et al., Nature Communications 2022)\n"
        "- **Official Source URL:** https://medicaldecathlon.com/ "
        "(AWS Open Data archive: `s3://msd-for-monai/Task01_BrainTumour.tar`)\n"
        f"- **License:** Creative Commons Attribution-ShareAlike 4.0 International ({ds_lic})\n"
        "- **License Text:** https://creativecommons.org/licenses/by-sa/4.0/\n\n"
        "## Modifications and Redistribution Notice\n\n"
        "The public demonstration bundle contains subset derivatives of CC BY-SA 4.0 data:\n\n"
        f"1. **`demo_data/viewer_cases.npz` (`{demo_npz_mib:.2f} MiB`):** Contains "
        f"`{len(demo_case_ids)}` canonical RAS+ full-brain `(240, 240, 155)` FLAIR MRI volumes "
        "(single-channel FLAIR extracted from the 4D source NIfTI, scaled relative to 99.5th "
        f"non-zero percentile and compressed losslessly as `float16` with max abs precision delta "
        f"`{max_img_err:.6f}` without spatial downsampling) from the `{n_cases}` frozen internal "
        "test cases, paired with binary Whole Tumour ground-truth masks (union of source labels "
        "1, 2, 3), ScanMagnify 3D U-Net binary Whole Tumour predictions (`uint8`), and predictive "
        "entropy display maps (`1/256`-stepped `float16`, max display delta "
        f"`{max_demo_ent_err:.6f}`, leaving all aggregate metrics in `evaluation_summary.json` "
        "and `case_results.csv` computed from raw `float32` inference).\n"
        "2. **`images/dashboard-overview.png` and `images/segmentation-uncertainty.png`:** "
        "Dashboard screenshots depicting CC BY-SA 4.0 full-brain FLAIR MRI slices with overlaid "
        "Whole Tumour segmentations, predictive entropy maps, and evaluation error overlays.\n\n"
        "Per CC BY-SA 4.0 ShareAlike terms, these adapted MRI arrays, derived segmentation "
        "outputs, and medical image screenshots remain licensed under **CC BY-SA 4.0** "
        "(https://creativecommons.org/licenses/by-sa/4.0/).\n\n"
        "The ScanMagnify Python source code (`model.py`, `train.py`, `evaluate.py`, "
        "`dashboard.py`, `fetch_task01_subset.py`, `tests/`) is licensed separately under "
        "the **MIT License** (see repository [LICENSE](../LICENSE)).\n"
    )
    (demo_dir / "ATTRIBUTION.md").write_text(attribution, encoding="utf-8")
    return demo_npz_mib


def run_evaluation(
    data_dir: Path,
    artifacts_dir: Path,
    demo_dir: Path,
    dilation_iterations: int = 2,
    device_name: str = "cpu",
    max_demo_cases: int = 8,
) -> dict[str, Any]:
    """Run validation threshold freezing and frozen full-brain test evaluation."""
    import torch

    from model import DEFAULT_DILATION_ITERATIONS, load_checkpoint

    if dilation_iterations is None:
        dilation_iterations = DEFAULT_DILATION_ITERATIONS

    splits_path = artifacts_dir / "splits.json"
    ckpt_path = artifacts_dir / "best_model.pt"
    if not splits_path.exists():
        raise FileNotFoundError(f"Missing splits manifest: {splits_path}")
    if not ckpt_path.exists():
        raise FileNotFoundError(f"Missing model checkpoint: {ckpt_path}")

    with splits_path.open("r", encoding="utf-8") as handle:
        splits_meta = json.load(handle)

    device = torch.device(device_name)
    model, ckpt_meta = load_checkpoint(ckpt_path, device=device)

    val_ids = splits_meta["splits"]["val"]
    test_ids = splits_meta["splits"]["test"]

    print(f"Step 1/2: Evaluating validation split ({len(val_ids)} cases) on {device.type}...")
    val_df, _, _ = _evaluate_cases_with_model(
        model,
        data_dir,
        val_ids,
        device=device,
        dilation_iterations=dilation_iterations,
        collect_arrays=False,
    )
    low_quality_threshold = float(np.quantile(val_df["mean_dice"].to_numpy(dtype=float), 0.25))
    val_summary = {
        "val_mean_dice": round(float(val_df["mean_dice"].mean()), 5),
        "val_median_dice": round(float(val_df["mean_dice"].median()), 5),
        "val_q1_dice_cutoff": round(low_quality_threshold, 5),
        "val_empty_predictions": int(val_df["is_empty_prediction"].sum()),
    }
    print(f"Frozen validation Q1 Whole Tumour Dice cutoff: {low_quality_threshold:.5f}")

    print(f"Step 2/2: Evaluating frozen test split ({len(test_ids)} cases) on {device.type}...")
    test_df, test_arrays, max_fp16_diff = _evaluate_cases_with_model(
        model,
        data_dir,
        test_ids,
        device=device,
        dilation_iterations=dilation_iterations,
        collect_arrays=True,
    )
    test_df["is_low_quality"] = test_df["mean_dice"] < low_quality_threshold
    ranked_df = rank_cases_for_review(test_df)
    ranked_df["in_viewer"] = True

    fd_metrics = compute_failure_detection_metrics(ranked_df)
    budget_20 = simulate_review_policy(ranked_df, review_capacity_pct=20.0)
    illustrative_cases = _select_illustrative_cases(ranked_df)

    hd_valid = ranked_df["hd95_mm"].dropna()

    summary: dict[str, Any] = {
        "dataset": splits_meta.get("dataset", "Task01_BrainTumour"),
        "dataset_license": splits_meta.get("license", "CC-BY-SA 4.0"),
        "dataset_release": splits_meta.get("release", "2.0 04/05/2018"),
        "dataset_reference": splits_meta.get("reference", ""),
        "modality": splits_meta.get("modality", "FLAIR (channel 0)"),
        "target": splits_meta.get("target", "Binary Whole Tumour"),
        "grouping": splits_meta.get("grouping", "case_level_anonymized_brats_id"),
        "grouping_note": splits_meta.get("grouping_note", ""),
        "split_counts": splits_meta.get("counts", {}),
        "checkpoint_metadata": ckpt_meta,
        "evaluation_device": device.type,
        "uncertainty_policy": POLICY_NAME,
        "dilation_iterations": int(dilation_iterations),
        "frozen_low_quality_dice_threshold": round(low_quality_threshold, 6),
        "low_quality_criterion": "Validation lower quartile (Q1) Whole Tumour Dice",
        "validation_summary": val_summary,
        "max_float16_image_abs_error": round(max_fp16_diff, 6),
        "test_metrics": {
            "n_cases": int(len(ranked_df)),
            "mean_foreground_dice": round(float(ranked_df["mean_dice"].mean()), 5),
            "median_foreground_dice": round(float(ranked_df["mean_dice"].median()), 5),
            "std_foreground_dice": round(float(ranked_df["mean_dice"].std(ddof=1)), 5),
            "iqr_foreground_dice": round(
                float(
                    ranked_df["mean_dice"].quantile(0.75) - ranked_df["mean_dice"].quantile(0.25)
                ),
                5,
            ),
            "hd95_mean_valid_mm": None if hd_valid.empty else round(float(hd_valid.mean()), 4),
            "hd95_median_valid_mm": (
                None if hd_valid.empty else round(float(hd_valid.median()), 4)
            ),
            "hd95_undefined_count": int(ranked_df["hd95_mm"].isna().sum()),
            "mean_uncertainty_score": round(float(ranked_df["uncertainty_score"].mean()), 5),
            "empty_prediction_count": int(ranked_df["is_empty_prediction"].sum()),
            "mean_latency_ms": round(float(ranked_df["latency_ms"].mean()), 2),
            "median_latency_ms": round(float(ranked_df["latency_ms"].median()), 2),
        },
        "failure_detection": fd_metrics,
        "review_budget_20pct": budget_20,
        "illustrative_cases": illustrative_cases,
    }

    artifacts_dir.mkdir(parents=True, exist_ok=True)
    ranked_df.to_csv(artifacts_dir / "case_results.csv", index=False)
    np.savez_compressed(artifacts_dir / "viewer_cases.npz", **test_arrays)
    with (artifacts_dir / "evaluation_summary.json").open("w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2)

    demo_npz_mib = _build_demo_bundle(
        artifacts_dir,
        demo_dir,
        ranked_df,
        test_arrays,
        summary,
        splits_meta,
        max_demo_cases=max_demo_cases,
    )
    summary["demo_viewer_npz_mib"] = round(demo_npz_mib, 2)
    print(f"Saved public demo bundle ({demo_npz_mib:.2f} MiB): {demo_dir / 'viewer_cases.npz'}")
    print(json.dumps(summary, indent=2))
    return summary


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate trained ScanMagnify model on frozen Task01 test split."
    )
    parser.add_argument("--data-dir", type=Path, default=Path("data/Task01_BrainTumour"))
    parser.add_argument("--artifacts-dir", type=Path, default=Path("artifacts"))
    parser.add_argument("--demo-dir", type=Path, default=Path("demo_data"))
    parser.add_argument("--dilation-iterations", type=int, default=2)
    parser.add_argument("--max-demo-cases", type=int, default=8)
    parser.add_argument("--device", type=str, default="mps", choices=["cpu", "mps", "cuda"])
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    run_evaluation(
        data_dir=args.data_dir,
        artifacts_dir=args.artifacts_dir,
        demo_dir=args.demo_dir,
        dilation_iterations=args.dilation_iterations,
        device_name=args.device,
        max_demo_cases=args.max_demo_cases,
    )


if __name__ == "__main__":
    main()
