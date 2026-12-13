"""Training script for ScanMagnify lightweight 3D U-Net segmentation."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from monai.losses import DiceCELoss
from sklearn.model_selection import GroupShuffleSplit

from evaluate import compute_dice_per_class, compute_mean_foreground_dice
from model import (
    DEFAULT_MODEL_CONFIG,
    PAD_DIVISOR,
    build_unet,
    count_parameters,
    load_nifti_canonical,
    normalize_volume,
    pad_to_divisible,
    save_checkpoint,
    unpad_volume,
)


def infer_proxy_group_id(case_id: str) -> int:
    """Infer conservative odd-even proxy group ID: (numeric_volume_id + 1) // 2.

    Used only when confirmed participant identifiers are absent; pairs consecutive
    odd-even IDs (e.g., 1 & 2, 3 & 4, 359 & 360) into the same inferred group.
    """
    token = case_id.rsplit("_", maxsplit=1)[-1]
    if not token.isdigit():
        raise ValueError(f"Cannot extract numeric volume ID from case_id '{case_id}'")
    numeric_id = int(token)
    if numeric_id < 1:
        raise ValueError(f"Expected positive numeric volume ID, got {numeric_id} for '{case_id}'")
    return (numeric_id + 1) // 2


def create_or_load_splits(
    data_dir: Path,
    splits_path: Path,
    seed: int = 42,
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
) -> dict[str, Any]:
    """Create or load frozen group-aware train/val/test splits from dataset.json."""
    if splits_path.exists():
        with splits_path.open("r", encoding="utf-8") as handle:
            existing = json.load(handle)
        return existing

    dataset_json = data_dir / "dataset.json"
    if not dataset_json.exists():
        raise FileNotFoundError(f"dataset.json not found in {data_dir}")

    with dataset_json.open("r", encoding="utf-8") as handle:
        meta = json.load(handle)

    case_ids: list[str] = []
    for entry in meta.get("training", []):
        img_rel = Path(entry["image"])
        lbl_rel = Path(entry["label"])
        if img_rel.name.startswith("._") or lbl_rel.name.startswith("._"):
            continue
        img_path = data_dir / img_rel
        lbl_path = data_dir / lbl_rel
        if not img_path.exists() or not lbl_path.exists():
            raise FileNotFoundError(f"Missing pair for entry: {entry}")
        case_id = img_rel.name.removesuffix(".nii.gz")
        case_ids.append(case_id)

    case_ids = sorted(set(case_ids))
    n_total = len(case_ids)
    if n_total < 10:
        raise ValueError(f"Expected at least 10 labeled volumes, found {n_total}")

    groups = np.array([infer_proxy_group_id(cid) for cid in case_ids], dtype=int)
    unique_groups, group_sizes = np.unique(groups, return_counts=True)
    if len(unique_groups) < 3:
        raise ValueError(f"Need at least 3 inferred groups, found {len(unique_groups)}")

    temp_ratio = 1.0 - train_ratio
    val_within_temp = val_ratio / temp_ratio
    test_within_temp = 1.0 - val_within_temp

    gss_train = GroupShuffleSplit(n_splits=1, test_size=temp_ratio, random_state=seed)
    train_idx, temp_idx = next(gss_train.split(case_ids, groups=groups))

    gss_val_test = GroupShuffleSplit(n_splits=1, test_size=test_within_temp, random_state=seed)
    val_rel, test_rel = next(gss_val_test.split(temp_idx, groups=groups[temp_idx]))
    val_idx = temp_idx[val_rel]
    test_idx = temp_idx[test_rel]

    train_ids = sorted(case_ids[int(i)] for i in train_idx)
    val_ids = sorted(case_ids[int(i)] for i in val_idx)
    test_ids = sorted(case_ids[int(i)] for i in test_idx)

    # Strict volume and inferred-group isolation assertions
    if (
        set(train_ids) & set(val_ids)
        or set(train_ids) & set(test_ids)
        or set(val_ids) & set(test_ids)
    ):
        raise RuntimeError("Volume overlap detected across data splits.")
    if len(train_ids) + len(val_ids) + len(test_ids) != n_total:
        raise RuntimeError("Not all labeled volumes were assigned across splits.")

    train_groups = {infer_proxy_group_id(cid) for cid in train_ids}
    val_groups = {infer_proxy_group_id(cid) for cid in val_ids}
    test_groups = {infer_proxy_group_id(cid) for cid in test_ids}

    if (train_groups & val_groups) or (train_groups & test_groups) or (val_groups & test_groups):
        raise RuntimeError("Inferred proxy group overlap detected across splits.")

    payload = {
        "dataset": str(meta.get("name", "Hippocampus")),
        "license": str(meta.get("licence", "CC-BY-SA 4.0")),
        "reference": str(meta.get("reference", "")).strip(),
        "seed": int(seed),
        "grouping": "proxy_bilateral_pairs",
        "grouping_rule": "group_id = (numeric_volume_id + 1) // 2",
        "grouping_note": (
            "Dataset filenames and NIfTI headers contain no confirmed participant identifiers. "
            "Conservative proxy grouping assigns consecutive odd-even volume IDs to the same "
            "inferred group; this is a group-aware internal evaluation rather than a verified "
            "patient-independent external validation."
        ),
        "group_statistics": {
            "total_labeled_volumes": n_total,
            "total_inferred_groups": int(len(unique_groups)),
            "groups_with_two_volumes": int(np.sum(group_sizes == 2)),
            "groups_with_one_volume": int(np.sum(group_sizes == 1)),
            "cross_split_group_overlaps": 0,
        },
        "counts": {
            "total_labeled": n_total,
            "train": len(train_ids),
            "val": len(val_ids),
            "test": len(test_ids),
        },
        "group_counts": {
            "total_groups": int(len(unique_groups)),
            "train": len(train_groups),
            "val": len(val_groups),
            "test": len(test_groups),
        },
        "splits": {
            "train": train_ids,
            "val": val_ids,
            "test": test_ids,
        },
    }

    splits_path.parent.mkdir(parents=True, exist_ok=True)
    with splits_path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2)
    return payload


def load_case_pair(
    data_dir: Path, case_id: str
) -> tuple[np.ndarray, np.ndarray, tuple[float, float, float]]:
    """Load canonical image and label arrays for one case ID."""
    img_path = data_dir / "imagesTr" / f"{case_id}.nii.gz"
    lbl_path = data_dir / "labelsTr" / f"{case_id}.nii.gz"
    image, spacing, _ = load_nifti_canonical(img_path, dtype=np.float32)
    label, _, _ = load_nifti_canonical(lbl_path, dtype=np.uint8)
    if image.shape != label.shape:
        raise ValueError(f"Shape mismatch for {case_id}: {image.shape} vs {label.shape}")
    return image, label, spacing


def augment_training_pair(
    image: np.ndarray,
    label: np.ndarray,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray]:
    """Apply lightweight training-only augmentation preserving A-P anatomical labels.

    Only Left-Right flips (axis 0 in canonical RAS+) are allowed because Anterior (1)
    and Posterior (2) are anatomically asymmetric along axis 1.
    """
    aug_img = image.copy()
    aug_lbl = label.copy()

    if rng.random() < 0.5:
        aug_img = np.flip(aug_img, axis=0).copy()
        aug_lbl = np.flip(aug_lbl, axis=0).copy()

    if rng.random() < 0.5:
        scale = float(rng.uniform(0.9, 1.1))
        shift = float(rng.uniform(-0.1, 0.1))
        aug_img = aug_img * scale + shift

    if rng.random() < 0.5:
        noise = rng.normal(0.0, 0.05, size=aug_img.shape).astype(np.float32)
        aug_img = aug_img + noise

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
            probe = build_unet().to(dev)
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
    padded_img, pad_widths = pad_to_divisible(image, divisor=PAD_DIVISOR)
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
    """Run deterministic validation evaluation on unpadded canonical grids."""
    model.eval()
    losses: list[float] = []
    mean_dices: list[float] = []
    ant_dices: list[float] = []
    post_dices: list[float] = []

    with torch.no_grad():
        for _, norm_img, label in cases:
            x, y, pad_widths = prepare_tensors(norm_img, label, device)
            logits = model(x)
            loss = loss_fn(logits, y)
            losses.append(float(loss.item()))

            probs_padded = torch.softmax(logits, dim=1).squeeze(0).detach().cpu().numpy()
            probs = unpad_volume(probs_padded, pad_widths)
            pred_mask = np.argmax(probs, axis=0).astype(np.uint8)

            per_class = compute_dice_per_class(pred_mask, label, class_ids=(1, 2))
            ant_dices.append(per_class[1])
            post_dices.append(per_class[2])
            mean_dices.append(compute_mean_foreground_dice(per_class))

    return {
        "val_loss": float(np.mean(losses)),
        "val_mean_dice": float(np.mean(mean_dices)),
        "val_anterior_dice": float(np.mean(ant_dices)),
        "val_posterior_dice": float(np.mean(post_dices)),
    }


def run_overfit_test(
    data_dir: Path,
    case_ids: list[str],
    device: torch.device,
    seed: int = 42,
    steps: int = 40,
) -> None:
    """Verify forward/backward optimization on 2 training volumes."""
    torch.manual_seed(seed)
    subset = case_ids[:2]
    loaded = []
    for cid in subset:
        img, lbl, _ = load_case_pair(data_dir, cid)
        loaded.append((cid, normalize_volume(img), lbl))

    model = build_unet(DEFAULT_MODEL_CONFIG).to(device)
    loss_fn = DiceCELoss(include_background=False, to_onehot_y=True, softmax=True)
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=1e-4)

    init_metrics = evaluate_split(model, loaded, loss_fn, device)
    print(
        f"Overfit smoke test ({len(loaded)} cases on {device.type}) - "
        f"initial loss: {init_metrics['val_loss']:.4f}, "
        f"initial Dice: {init_metrics['val_mean_dice']:.4f}"
    )

    for step in range(1, steps + 1):
        model.train()
        for _, norm_img, lbl in loaded:
            x, y, _ = prepare_tensors(norm_img, lbl, device)
            optimizer.zero_grad(set_to_none=True)
            logits = model(x)
            loss = loss_fn(logits, y)
            loss.backward()
            optimizer.step()
        if step in {1, 10, 20, steps}:
            m = evaluate_split(model, loaded, loss_fn, device)
            print(
                f"  step {step:02d}/{steps}: loss={m['val_loss']:.4f}, "
                f"mean_dice={m['val_mean_dice']:.4f}"
            )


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
    """Train 3D U-Net with early stopping on validation Dice and save best checkpoint."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    rng = np.random.default_rng(seed)

    splits_path = artifacts_dir / "splits.json"
    splits_meta = create_or_load_splits(data_dir=data_dir, splits_path=splits_path, seed=seed)
    train_ids = splits_meta["splits"]["train"]
    val_ids = splits_meta["splits"]["val"]

    device = select_device(requested_device)
    print(f"Training on device: {device.type} | train={len(train_ids)}, val={len(val_ids)}")

    train_cases = []
    for cid in train_ids:
        img, lbl, _ = load_case_pair(data_dir, cid)
        train_cases.append((cid, normalize_volume(img), lbl))

    val_cases = []
    for cid in val_ids:
        img, lbl, _ = load_case_pair(data_dir, cid)
        val_cases.append((cid, normalize_volume(img), lbl))

    model = build_unet(DEFAULT_MODEL_CONFIG).to(device)
    n_params = count_parameters(model)
    print(f"Model: MONAI 3D UNet | trainable parameters: {n_params:,}")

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

        scheduler.step()
        val_metrics = evaluate_split(model, val_cases, loss_fn, device)
        ep_duration = time.perf_counter() - ep_start
        train_loss = float(np.mean(train_losses))

        row = {
            "epoch": epoch,
            "train_loss": round(train_loss, 5),
            "val_loss": round(val_metrics["val_loss"], 5),
            "val_mean_dice": round(val_metrics["val_mean_dice"], 5),
            "val_anterior_dice": round(val_metrics["val_anterior_dice"], 5),
            "val_posterior_dice": round(val_metrics["val_posterior_dice"], 5),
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
                    "best_epoch": best_epoch,
                    "best_val_mean_dice": round(best_val_dice, 5),
                    "best_val_anterior_dice": round(val_metrics["val_anterior_dice"], 5),
                    "best_val_posterior_dice": round(val_metrics["val_posterior_dice"], 5),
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
            f"val_dice={val_metrics['val_mean_dice']:.4f} "
            f"(ant={val_metrics['val_anterior_dice']:.4f}, "
            f"post={val_metrics['val_posterior_dice']:.4f})"
            f"{marker}"
        )

        if epochs_without_improve >= patience:
            print(f"Early stopping triggered at epoch {epoch} (patience={patience}).")
            break

    total_duration_sec = time.perf_counter() - train_start
    history_payload = {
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
        f"best_epoch={best_epoch} | best_val_mean_dice={best_val_dice:.4f}"
    )
    return history_payload


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train ScanMagnify 3D U-Net segmentation model.")
    parser.add_argument("--data-dir", type=Path, default=Path("data/Task04_Hippocampus"))
    parser.add_argument("--artifacts-dir", type=Path, default=Path("artifacts"))
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--patience", type=int, default=8)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--device", type=str, default="auto", choices=["auto", "mps", "cuda", "cpu"]
    )
    parser.add_argument(
        "--overfit-test",
        action="store_true",
        help="Run a 2-case overfitting smoke test without overwriting trained artifacts.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.overfit_test:
        splits = create_or_load_splits(
            data_dir=args.data_dir,
            splits_path=args.artifacts_dir / "splits.json",
            seed=args.seed,
        )
        device = select_device(args.device)
        run_overfit_test(
            data_dir=args.data_dir,
            case_ids=splits["splits"]["train"],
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
