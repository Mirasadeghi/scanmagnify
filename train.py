"""Training script for ScanMagnify lightweight 3D U-Net brain tumour segmentation."""

from __future__ import annotations

import argparse
import json
import shutil
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from monai.losses import DiceCELoss

from evaluate import compute_dice_per_class
from model import (
    BRAIN_CROP_MARGIN,
    DEFAULT_MODEL_CONFIG,
    PAD_DIVISOR,
    binarize_whole_tumour,
    build_unet,
    compute_brain_crop_bbox,
    count_parameters,
    crop_volume,
    extract_flair_channel,
    load_nifti_canonical,
    normalize_volume,
    pad_to_divisible,
    save_checkpoint,
    unpad_volume,
)

FEASIBILITY_DEV_IDS = ("BRATS_206", "BRATS_220", "BRATS_306", "BRATS_457")


def select_deterministic_subset(
    all_case_ids: list[str],
    sample_count: int = 200,
    train_count: int = 120,
    val_count: int = 40,
    test_count: int = 40,
    seed: int = 42,
) -> dict[str, list[str]]:
    """Deterministically select subset and split with feasibility dev cases kept out of test."""
    if train_count + val_count + test_count != sample_count:
        raise ValueError("Split counts must sum to sample_count")
    sorted_ids = sorted(set(all_case_ids))
    if len(sorted_ids) < sample_count:
        raise ValueError(f"Need at least {sample_count} cases, got {len(sorted_ids)}")

    rng = np.random.default_rng(seed)
    perm = rng.permutation(len(sorted_ids))
    selected = [sorted_ids[int(i)] for i in perm[:sample_count]]

    forced_train = sorted(cid for cid in selected if cid in FEASIBILITY_DEV_IDS)
    remaining = [cid for cid in selected if cid not in FEASIBILITY_DEV_IDS]
    need_train = train_count - len(forced_train)
    if need_train < 0:
        raise ValueError("More feasibility dev cases than train_count")

    train_ids = sorted(forced_train + remaining[:need_train])
    val_ids = sorted(remaining[need_train : need_train + val_count])
    test_ids = sorted(remaining[need_train + val_count : need_train + val_count + test_count])
    return {"train": train_ids, "val": val_ids, "test": test_ids}


def create_or_load_splits(
    data_dir: Path,
    splits_path: Path,
    seed: int = 42,
    sample_count: int | None = None,
) -> dict[str, Any]:
    """Load frozen splits.json or deterministically create one from dataset.json."""
    if splits_path.exists():
        with splits_path.open("r", encoding="utf-8") as handle:
            return json.load(handle)

    dataset_json = data_dir / "dataset.json"
    if not dataset_json.exists():
        raise FileNotFoundError(f"dataset.json not found in {data_dir}")

    with dataset_json.open("r", encoding="utf-8") as handle:
        meta = json.load(handle)

    case_ids = sorted(
        {
            Path(entry["image"]).name.removesuffix(".nii.gz")
            for entry in meta.get("training", [])
            if not Path(entry["image"]).name.startswith("._")
        }
    )
    n_total = len(case_ids) if sample_count is None else min(len(case_ids), sample_count)
    if n_total < 10:
        raise ValueError(f"Expected at least 10 labeled volumes, found {n_total}")

    n_train = round(n_total * 0.60)
    n_val = round(n_total * 0.20)
    n_test = n_total - n_train - n_val
    splits = select_deterministic_subset(
        case_ids,
        sample_count=n_total,
        train_count=n_train,
        val_count=n_val,
        test_count=n_test,
        seed=seed,
    )

    payload = {
        "dataset": "Task01_BrainTumour",
        "dataset_name": str(meta.get("name", "BRATS")),
        "license": str(meta.get("licence", "CC-BY-SA 4.0")),
        "release": str(meta.get("release", "2.0 04/05/2018")),
        "reference": str(meta.get("reference", "")).strip(),
        "modality": "FLAIR (channel 0 verified)",
        "target": "Binary Whole Tumour (union of verified labels 1, 2, 3)",
        "seed": int(seed),
        "grouping": "case_level_anonymized_brats_id",
        "feasibility_dev_ids": list(FEASIBILITY_DEV_IDS),
        "feasibility_ids_in_test": sorted(set(splits["test"]) & set(FEASIBILITY_DEV_IDS)),
        "counts": {
            "source_num_training": int(meta.get("numTraining", len(case_ids))),
            "source_num_test_unlabeled": int(meta.get("numTest", 0)),
            "selected_total": n_total,
            "train": len(splits["train"]),
            "val": len(splits["val"]),
            "test": len(splits["test"]),
        },
        "splits": splits,
    }
    splits_path.parent.mkdir(parents=True, exist_ok=True)
    with splits_path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2)
    return payload


def load_case_pair(
    data_dir: Path,
    case_id: str,
) -> tuple[np.ndarray, np.ndarray, tuple[float, float, float]]:
    """Load canonical FLAIR image and binary Whole Tumour mask for one case ID."""
    flair_path = data_dir / "imagesTr_flair" / f"{case_id}.nii.gz"
    wt_path = data_dir / "labelsTr_wt" / f"{case_id}.nii.gz"
    if not flair_path.exists():
        flair_path = data_dir / "imagesTr" / f"{case_id}.nii.gz"
        wt_path = data_dir / "labelsTr" / f"{case_id}.nii.gz"

    raw_img, spacing, _ = load_nifti_canonical(flair_path, dtype=np.float32)
    raw_lbl, _, _ = load_nifti_canonical(wt_path, dtype=np.uint8)
    image = extract_flair_channel(raw_img, flair_index=0)
    label = binarize_whole_tumour(raw_lbl)
    if image.shape != label.shape:
        raise ValueError(f"Shape mismatch for {case_id}: {image.shape} vs {label.shape}")
    return image, label, spacing


def preprocess_case_for_training(
    image: np.ndarray,
    label: np.ndarray,
    crop_margin: int = BRAIN_CROP_MARGIN,
) -> tuple[np.ndarray, np.ndarray]:
    """Apply image-derived brain crop and non-zero z-score normalization."""
    bbox = compute_brain_crop_bbox(image, margin=crop_margin)
    cropped_img = crop_volume(image, bbox)
    cropped_lbl = crop_volume(label, bbox)
    norm_img = normalize_volume(cropped_img, nonzero_only=True)
    return norm_img.astype(np.float16), cropped_lbl.astype(np.uint8)


def augment_training_pair(
    image: np.ndarray,
    label: np.ndarray,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray]:
    """Apply lightweight training-only augmentation preserving skull-stripped zero background."""
    aug_img = np.asarray(image, dtype=np.float32).copy()
    aug_lbl = np.asarray(label, dtype=np.uint8).copy()

    if rng.random() < 0.5:
        aug_img = np.flip(aug_img, axis=0).copy()
        aug_lbl = np.flip(aug_lbl, axis=0).copy()

    fg_mask = aug_img != 0.0
    if np.any(fg_mask):
        if rng.random() < 0.5:
            scale = float(rng.uniform(0.9, 1.1))
            shift = float(rng.uniform(-0.1, 0.1))
            aug_img[fg_mask] = aug_img[fg_mask] * scale + shift

        if rng.random() < 0.5:
            noise = rng.normal(0.0, 0.05, size=int(np.sum(fg_mask))).astype(np.float32)
            aug_img[fg_mask] = aug_img[fg_mask] + noise

    return aug_img.astype(np.float32), aug_lbl.astype(np.uint8)


def select_device(requested: str = "auto") -> torch.device:
    """Select and smoke-test training device (MPS, CUDA, or CPU fallback)."""
    candidates: list[str]
    if requested == "auto":
        candidates = []
        if torch.cuda.is_available():
            candidates.append("cuda")
        if torch.backends.mps.is_available():
            candidates.append("mps")
        candidates.append("cpu")
    else:
        candidates = [requested]

    for dev_name in candidates:
        dev = torch.device(dev_name)
        if dev_name == "cpu":
            return dev
        try:
            probe = build_unet(DEFAULT_MODEL_CONFIG).to(dev)
            loss_fn = DiceCELoss(include_background=False, to_onehot_y=True, softmax=True)
            x = torch.randn((1, 1, 16, 16, 16), device=dev, dtype=torch.float32)
            y = torch.zeros((1, 1, 16, 16, 16), device=dev, dtype=torch.long)
            y[:, :, 4:8, 4:8, 4:8] = 1
            out = probe(x)
            loss = loss_fn(out, y)
            loss.backward()
            if torch.isfinite(loss):
                return dev
        except Exception as exc:
            print(f"Device {dev_name} failed smoke check ({exc}); trying fallback.")
            if requested != "auto":
                raise
    return torch.device("cpu")


def prepare_tensors(
    image: np.ndarray,
    label: np.ndarray,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, tuple[tuple[int, int], ...]]:
    """Pad normalized 3D image and integer label mask for UNet forward pass."""
    padded_img, pad_widths = pad_to_divisible(
        np.asarray(image, dtype=np.float32), divisor=PAD_DIVISOR
    )
    padded_lbl, _ = pad_to_divisible(label, divisor=PAD_DIVISOR)
    x = torch.from_numpy(padded_img[None, None, ...]).to(device=device, dtype=torch.float32)
    y = torch.from_numpy(padded_lbl[None, None, ...]).to(device=device, dtype=torch.long)
    return x, y, pad_widths


def evaluate_split(
    model: torch.nn.Module,
    cases: list[tuple[str, np.ndarray, np.ndarray]],
    loss_fn: DiceCELoss,
    device: torch.device,
) -> dict[str, float]:
    """Run deterministic validation evaluation on unpadded canonical brain-cropped grids."""
    model.eval()
    losses: list[float] = []
    wt_dices: list[float] = []
    empty_preds = 0

    with torch.no_grad():
        for _, norm_img, label in cases:
            x, y, pad_widths = prepare_tensors(norm_img, label, device)
            logits = model(x)
            loss = loss_fn(logits, y)
            losses.append(float(loss.item()))

            probs_padded = torch.softmax(logits, dim=1).squeeze(0).detach().cpu().numpy()
            probs = unpad_volume(probs_padded, pad_widths)
            pred_mask = np.argmax(probs, axis=0).astype(np.uint8)
            if not np.any(pred_mask > 0):
                empty_preds += 1

            per_class = compute_dice_per_class(pred_mask, label, class_ids=(1,))
            wt_dices.append(per_class[1])

    return {
        "val_loss": float(np.mean(losses)),
        "val_mean_dice": float(np.mean(wt_dices)),
        "val_empty_predictions": float(empty_preds),
    }


def _load_split_cases(
    data_dir: Path,
    case_ids: list[str],
) -> list[tuple[str, np.ndarray, np.ndarray]]:
    loaded: list[tuple[str, np.ndarray, np.ndarray]] = []
    for cid in case_ids:
        img, lbl, _ = load_case_pair(data_dir, cid)
        norm_crop, lbl_crop = preprocess_case_for_training(img, lbl)
        loaded.append((cid, norm_crop, lbl_crop))
    return loaded


def _mps_memory_stats(device: torch.device) -> tuple[float, float]:
    if device.type != "mps":
        return 0.0, 0.0
    torch.mps.synchronize()
    alloc_mb = torch.mps.current_allocated_memory() / (1024.0**2)
    drv_mb = torch.mps.driver_allocated_memory() / (1024.0**2)
    return alloc_mb, drv_mb


def run_benchmark_and_overfit_test(
    data_dir: Path,
    artifacts_dir: Path,
    device: torch.device,
    seed: int = 42,
) -> dict[str, Any]:
    """Run preprocessing, forward/backward smoke test, 2-case overfit test, and 1 full epoch."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    rng = np.random.default_rng(seed)

    splits_meta = create_or_load_splits(
        data_dir=data_dir,
        splits_path=artifacts_dir / "splits.json",
        seed=seed,
    )
    train_ids = splits_meta["splits"]["train"]
    val_ids = splits_meta["splits"]["val"]

    t_load0 = time.perf_counter()
    train_cases = _load_split_cases(data_dir, train_ids)
    val_cases = _load_split_cases(data_dir, val_ids)
    load_sec = time.perf_counter() - t_load0
    crop_shapes = np.array([c[1].shape for c in train_cases])
    print(
        f"Loaded & cropped {len(train_cases)} train + {len(val_cases)} val in {load_sec:.1f}s | "
        f"median crop={tuple(int(x) for x in np.median(crop_shapes, axis=0))}, "
        f"max crop={tuple(int(x) for x in crop_shapes.max(axis=0))}"
    )

    # 1. 2-case overfit smoke test (10 steps)
    model_smoke = build_unet(DEFAULT_MODEL_CONFIG).to(device)
    loss_fn = DiceCELoss(include_background=False, to_onehot_y=True, softmax=True)
    opt_smoke = torch.optim.AdamW(model_smoke.parameters(), lr=3e-3, weight_decay=1e-4)
    subset = train_cases[:2]
    init_m = evaluate_split(model_smoke, subset, loss_fn, device)
    print(
        f"2-case overfit test ({device.type}): init loss={init_m['val_loss']:.4f}, "
        f"init WT Dice={init_m['val_mean_dice']:.4f}"
    )
    for step in range(1, 11):
        model_smoke.train()
        for _, norm_img, lbl in subset:
            x, y, _ = prepare_tensors(norm_img, lbl, device)
            opt_smoke.zero_grad(set_to_none=True)
            logits = model_smoke(x)
            loss = loss_fn(logits, y)
            loss.backward()
            opt_smoke.step()
        if step in {1, 5, 10}:
            m = evaluate_split(model_smoke, subset, loss_fn, device)
            print(
                f"  smoke step {step:02d}/10: loss={m['val_loss']:.4f}, "
                f"WT Dice={m['val_mean_dice']:.4f}"
            )
    del model_smoke, opt_smoke
    if device.type == "mps":
        torch.mps.empty_cache()

    # 2. Representative 1 full training epoch + 1 validation pass
    model = build_unet(DEFAULT_MODEL_CONFIG).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    n_params = count_parameters(model)

    t_tr0 = time.perf_counter()
    model.train()
    tr_losses: list[float] = []
    for idx in rng.permutation(len(train_cases)):
        _, norm_img, lbl = train_cases[int(idx)]
        aug_img, aug_lbl = augment_training_pair(norm_img, lbl, rng)
        x, y, _ = prepare_tensors(aug_img, aug_lbl, device)
        optimizer.zero_grad(set_to_none=True)
        logits = model(x)
        loss = loss_fn(logits, y)
        loss.backward()
        optimizer.step()
        tr_losses.append(float(loss.item()))
    alloc_mb, drv_mb = _mps_memory_stats(device)
    train_ep_sec = time.perf_counter() - t_tr0

    t_val0 = time.perf_counter()
    val_m = evaluate_split(model, val_cases, loss_fn, device)
    val_ep_sec = time.perf_counter() - t_val0

    free_gb = shutil.disk_usage(data_dir).free / (1024.0**3)
    report = {
        "device": device.type,
        "n_params": n_params,
        "preprocess_load_sec": round(load_sec, 2),
        "one_train_epoch_sec": round(train_ep_sec, 2),
        "one_val_epoch_sec": round(val_ep_sec, 2),
        "total_epoch_sec": round(train_ep_sec + val_ep_sec, 2),
        "epoch1_train_loss": round(float(np.mean(tr_losses)), 4),
        "epoch1_val_wt_dice": round(val_m["val_mean_dice"], 4),
        "mps_alloc_mb": round(alloc_mb, 1),
        "mps_driver_mb": round(drv_mb, 1),
        "free_disk_gib": round(free_gb, 2),
    }
    print("BENCHMARK SUMMARY:", json.dumps(report, indent=2))
    return report


def train_model(
    data_dir: Path,
    artifacts_dir: Path,
    max_epochs: int = 30,
    patience: int = 8,
    lr: float = 1e-3,
    weight_decay: float = 1e-4,
    seed: int = 42,
    requested_device: str = "auto",
) -> dict[str, Any]:
    """Train 3D U-Net with early stopping on validation Whole Tumour Dice."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    rng = np.random.default_rng(seed)

    splits_path = artifacts_dir / "splits.json"
    splits_meta = create_or_load_splits(data_dir=data_dir, splits_path=splits_path, seed=seed)
    train_ids = splits_meta["splits"]["train"]
    val_ids = splits_meta["splits"]["val"]

    device = select_device(requested_device)
    print(f"Training on device: {device.type} | train={len(train_ids)}, val={len(val_ids)}")

    train_cases = _load_split_cases(data_dir, train_ids)
    val_cases = _load_split_cases(data_dir, val_ids)

    model = build_unet(DEFAULT_MODEL_CONFIG).to(device)
    n_params = count_parameters(model)
    print(f"Model: MONAI 3D UNet (out_channels=2) | trainable parameters: {n_params:,}")

    loss_fn = DiceCELoss(include_background=False, to_onehot_y=True, softmax=True)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max_epochs)

    history: list[dict[str, Any]] = []
    best_val_dice = -1.0
    best_epoch = 0
    epochs_without_improve = 0
    best_ckpt_path = artifacts_dir / "best_model.pt"

    train_start = time.perf_counter()
    for epoch in range(1, max_epochs + 1):
        ep_start = time.perf_counter()
        model.train()
        order = rng.permutation(len(train_cases))
        train_losses: list[float] = []

        for idx in order:
            _, norm_img, lbl = train_cases[int(idx)]
            aug_img, aug_lbl = augment_training_pair(norm_img, lbl, rng)
            x, y, _ = prepare_tensors(aug_img, aug_lbl, device)
            optimizer.zero_grad(set_to_none=True)
            logits = model(x)
            loss = loss_fn(logits, y)
            loss.backward()
            optimizer.step()
            train_losses.append(float(loss.item()))

        if device.type == "mps":
            torch.mps.synchronize()
        scheduler.step()
        val_metrics = evaluate_split(model, val_cases, loss_fn, device)
        ep_duration = time.perf_counter() - ep_start
        train_loss = float(np.mean(train_losses))

        row = {
            "epoch": epoch,
            "train_loss": round(train_loss, 5),
            "val_loss": round(val_metrics["val_loss"], 5),
            "val_mean_dice": round(val_metrics["val_mean_dice"], 5),
            "val_empty_predictions": int(val_metrics["val_empty_predictions"]),
            "lr": round(float(optimizer.param_groups[0]["lr"]), 7),
            "duration_sec": round(ep_duration, 2),
        }
        history.append(row)

        improved = val_metrics["val_mean_dice"] > best_val_dice
        if improved:
            best_val_dice = val_metrics["val_mean_dice"]
            best_epoch = epoch
            epochs_without_improve = 0
            save_checkpoint(
                best_ckpt_path,
                model,
                DEFAULT_MODEL_CONFIG,
                metadata={
                    "dataset": "Task01_BrainTumour",
                    "modality": "FLAIR",
                    "target": "Whole Tumour (binary)",
                    "best_epoch": best_epoch,
                    "best_val_mean_dice": round(best_val_dice, 5),
                    "seed": seed,
                    "device_trained": device.type,
                    "n_params": n_params,
                },
            )
        else:
            epochs_without_improve += 1

        marker = " *" if improved else ""
        print(
            f"Epoch {epoch:02d}/{max_epochs} ({ep_duration:.1f}s) | "
            f"train_loss={train_loss:.4f} | val_loss={val_metrics['val_loss']:.4f} | "
            f"val_wt_dice={val_metrics['val_mean_dice']:.4f} "
            f"(empty={int(val_metrics['val_empty_predictions'])})"
            f"{marker}",
            flush=True,
        )

        if epochs_without_improve >= patience:
            print(f"Early stopping triggered at epoch {epoch} (patience={patience}).")
            break

    total_duration_sec = time.perf_counter() - train_start
    history_payload = {
        "dataset": "Task01_BrainTumour",
        "device": device.type,
        "seed": seed,
        "max_epochs": max_epochs,
        "patience": patience,
        "lr": lr,
        "weight_decay": weight_decay,
        "n_params": n_params,
        "best_epoch": best_epoch,
        "best_val_mean_dice": round(best_val_dice, 5),
        "total_duration_sec": round(total_duration_sec, 2),
        "epochs": history,
    }
    history_path = artifacts_dir / "training_history.json"
    history_path.parent.mkdir(parents=True, exist_ok=True)
    with history_path.open("w", encoding="utf-8") as handle:
        json.dump(history_payload, handle, indent=2)

    print(
        f"Training finished in {total_duration_sec:.1f}s | "
        f"best_epoch={best_epoch} | best_val_wt_dice={best_val_dice:.4f}"
    )
    return history_payload


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train ScanMagnify 3D U-Net on Task01 FLAIR.")
    parser.add_argument("--data-dir", type=Path, default=Path("data/Task01_BrainTumour"))
    parser.add_argument("--artifacts-dir", type=Path, default=Path("artifacts"))
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--patience", type=int, default=5)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--device", type=str, default="auto", choices=["auto", "mps", "cuda", "cpu"]
    )
    parser.add_argument(
        "--benchmark-epoch",
        action="store_true",
        help="Run 2-case overfit smoke test and 1 representative epoch timing/memory benchmark.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.benchmark_epoch:
        device = select_device(args.device)
        run_benchmark_and_overfit_test(
            data_dir=args.data_dir,
            artifacts_dir=args.artifacts_dir,
            device=device,
            seed=args.seed,
        )
        return

    train_model(
        data_dir=args.data_dir,
        artifacts_dir=args.artifacts_dir,
        max_epochs=args.epochs,
        patience=args.patience,
        lr=args.lr,
        seed=args.seed,
        requested_device=args.device,
    )


if __name__ == "__main__":
    main()
