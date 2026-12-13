"""Selective HTTP Range downloader and verifier for MSD Task01_BrainTumour."""

from __future__ import annotations

import argparse
import gzip
import hashlib
import http.client
import json
import tarfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import nibabel as nib
import numpy as np

from model import (
    BRAIN_CROP_MARGIN,
    binarize_whole_tumour,
    compute_brain_crop_bbox,
    extract_flair_channel,
)

S3_HOST = "msd-for-monai.s3-us-west-2.amazonaws.com"
TAR_PATH = "/Task01_BrainTumour.tar"
SOURCE_URL = f"https://{S3_HOST}{TAR_PATH}"
DATASET_JSON_OFFSET = 1024
DATASET_JSON_SIZE = 46231
IMAGES_TR_START_OFFSET = 49152
FEASIBILITY_DEV_IDS = ("BRATS_206", "BRATS_220", "BRATS_306", "BRATS_457")

_THREAD_LOCAL = threading.local()


def _get_conn() -> http.client.HTTPSConnection:
    conn = getattr(_THREAD_LOCAL, "conn", None)
    if conn is None:
        conn = http.client.HTTPSConnection(S3_HOST, timeout=60)
        _THREAD_LOCAL.conn = conn
    return conn


def _reset_conn() -> None:
    conn = getattr(_THREAD_LOCAL, "conn", None)
    if conn is not None:
        try:
            conn.close()
        except Exception:
            pass
        _THREAD_LOCAL.conn = None


def http_head() -> tuple[int, str]:
    """Return total byte length and ETag of the official Task01 archive."""
    for attempt in range(3):
        try:
            conn = _get_conn()
            conn.request("HEAD", TAR_PATH)
            resp = conn.getresponse()
            resp.read()
            if resp.status != 200:
                raise RuntimeError(f"Unexpected HEAD status {resp.status}")
            length = int(resp.getheader("Content-Length", "0"))
            etag = str(resp.getheader("ETag", "")).strip('"')
            accept_ranges = str(resp.getheader("Accept-Ranges", ""))
            if "bytes" not in accept_ranges.lower() or length <= 0:
                raise RuntimeError(
                    f"Archive does not advertise byte ranges: {accept_ranges!r}, len={length}"
                )
            return length, etag
        except Exception:
            _reset_conn()
            if attempt == 2:
                raise
            time.sleep(1.0)
    raise RuntimeError("Unreachable HEAD failure")


def fetch_range(start: int, length: int) -> bytes:
    """Download exact [start, start + length - 1] byte range over keep-alive HTTPS."""
    end = start + length - 1
    for attempt in range(4):
        try:
            conn = _get_conn()
            conn.request("GET", TAR_PATH, headers={"Range": f"bytes={start}-{end}"})
            resp = conn.getresponse()
            data = resp.read()
            if resp.status not in (200, 206):
                raise RuntimeError(f"Range GET {start}-{end} failed with HTTP {resp.status}")
            if len(data) != length:
                raise RuntimeError(
                    f"Range GET {start}-{end} returned {len(data)} bytes, expected {length}"
                )
            return data
        except Exception:
            _reset_conn()
            if attempt == 3:
                raise
            time.sleep(0.5 * (attempt + 1))
    raise RuntimeError("Unreachable Range GET failure")


def select_deterministic_subset(
    all_case_ids: list[str],
    sample_count: int = 200,
    train_count: int = 120,
    val_count: int = 40,
    test_count: int = 40,
    seed: int = 42,
) -> dict[str, list[str]]:
    """Deterministically select subset and split with feasibility cases excluded from test."""
    if train_count + val_count + test_count != sample_count:
        raise ValueError("Split counts must sum to sample_count")
    if len(all_case_ids) < sample_count:
        raise ValueError(f"Need at least {sample_count} cases, got {len(all_case_ids)}")

    sorted_ids = sorted(set(all_case_ids))
    rng = np.random.default_rng(seed)
    perm = rng.permutation(len(sorted_ids))
    selected = [sorted_ids[int(i)] for i in perm[:sample_count]]

    # Hold previously inspected feasibility cases in train (never test).
    forced_train = sorted(cid for cid in selected if cid in FEASIBILITY_DEV_IDS)
    remaining = [cid for cid in selected if cid not in FEASIBILITY_DEV_IDS]

    need_train = train_count - len(forced_train)
    if need_train < 0:
        raise ValueError("More forced_train cases than train_count")

    train_ids = sorted(forced_train + remaining[:need_train])
    val_ids = sorted(remaining[need_train : need_train + val_count])
    test_ids = sorted(remaining[need_train + val_count : need_train + val_count + test_count])

    if set(test_ids) & set(FEASIBILITY_DEV_IDS):
        raise RuntimeError("Feasibility dev case leaked into test split")

    return {"train": train_ids, "val": val_ids, "test": test_ids}


def _safe_tar_member_name(name: str) -> bool:
    """Validate tar entry path is relative within Task01_BrainTumour without traversal."""
    if not name.startswith("Task01_BrainTumour/"):
        return False
    parts = Path(name).parts
    if any(p in ("..", "") for p in parts):
        return False
    if Path(name).name.startswith("._"):
        return False
    return True


def index_tar_entries(
    target_ids: list[str],
    total_bytes: int,
) -> tuple[dict[str, tuple[int, int]], dict[str, tuple[int, int]]]:
    """Locate exact (payload_offset, size) for selected imagesTr and labelsTr members."""
    needed_imgs = {f"Task01_BrainTumour/imagesTr/{cid}.nii.gz": cid for cid in target_ids}
    needed_lbls = {f"Task01_BrainTumour/labelsTr/{cid}.nii.gz": cid for cid in target_ids}

    img_offsets: dict[str, tuple[int, int]] = {}
    lbl_offsets: dict[str, tuple[int, int]] = {}

    # 1. Hop tar headers from start of imagesTr until all target image entries are indexed.
    offset = IMAGES_TR_START_OFFSET
    while offset + 512 <= total_bytes and len(img_offsets) < len(needed_imgs):
        hdr = fetch_range(offset, 512)
        if hdr == b"\x00" * 512:
            break
        info = tarfile.TarInfo.frombuf(hdr, encoding="utf-8", errors="surrogateescape")
        if _safe_tar_member_name(info.name) and info.name in needed_imgs:
            img_offsets[needed_imgs[info.name]] = (offset + 512, int(info.size))
        elif info.name.startswith("Task01_BrainTumour/imagesTs/"):
            break
        offset += 512 + ((info.size + 511) // 512) * 512

    # 2. Scan backwards from EOF in 4 MB aligned chunks to locate all target labelsTr entries.
    chunk_bytes = 4 * 1024 * 1024
    overlap = 1024
    end_pos = total_bytes
    scanned = 0
    max_scan_bytes = 48 * 1024 * 1024

    while end_pos > 0 and scanned < max_scan_bytes and len(lbl_offsets) < len(needed_lbls):
        start_pos = max(0, end_pos - chunk_bytes - overlap)
        start_pos = (start_pos // 512) * 512
        buf = fetch_range(start_pos, end_pos - start_pos)
        scanned += max(0, end_pos - start_pos - overlap)

        for target_name, cid in needed_lbls.items():
            if cid in lbl_offsets:
                continue
            needle = target_name.encode("ascii")
            pos = 0
            while True:
                idx = buf.find(needle, pos)
                if idx == -1:
                    break
                abs_off = start_pos + idx
                if abs_off % 512 == 0 and idx + 512 <= len(buf):
                    try:
                        info = tarfile.TarInfo.frombuf(
                            buf[idx : idx + 512],
                            encoding="utf-8",
                            errors="surrogateescape",
                        )
                        if (
                            _safe_tar_member_name(info.name)
                            and info.name == target_name
                            and info.size > 0
                        ):
                            lbl_offsets[cid] = (abs_off + 512, int(info.size))
                            break
                    except Exception:
                        pass
                pos = idx + 1

        end_pos = start_pos + overlap if start_pos > 0 else 0

    missing_imgs = sorted(set(target_ids) - set(img_offsets))
    missing_lbls = sorted(set(target_ids) - set(lbl_offsets))
    if missing_imgs or missing_lbls:
        raise RuntimeError(
            f"Missing tar entries: images={missing_imgs[:5]}, labels={missing_lbls[:5]}"
        )
    return img_offsets, lbl_offsets


def _download_and_prepare_case(
    cid: str,
    img_loc: tuple[int, int],
    lbl_loc: tuple[int, int],
    img_out_dir: Path,
    lbl_out_dir: Path,
) -> tuple[dict[str, Any], np.ndarray]:
    """Download one 4D image + label pair, verify integrity, and save FLAIR + binary WT."""
    img_raw = fetch_range(img_loc[0], img_loc[1])
    lbl_raw = fetch_range(lbl_loc[0], lbl_loc[1])

    if img_raw[:2] != b"\x1f\x8b" or lbl_raw[:2] != b"\x1f\x8b":
        raise ValueError(f"{cid}: downloaded payload is not valid gzip")

    img_sha256 = hashlib.sha256(img_raw).hexdigest()
    lbl_sha256 = hashlib.sha256(lbl_raw).hexdigest()

    img_nii_raw = nib.Nifti1Image.from_bytes(gzip.decompress(img_raw))
    lbl_nii_raw = nib.Nifti1Image.from_bytes(gzip.decompress(lbl_raw))
    img_nii = nib.as_closest_canonical(img_nii_raw)
    lbl_nii = nib.as_closest_canonical(lbl_nii_raw)

    img_arr = np.asarray(img_nii.dataobj, dtype=np.float32)
    lbl_arr = np.asarray(lbl_nii.dataobj, dtype=np.int16)

    if img_arr.ndim != 4 or img_arr.shape[3] != 4:
        raise ValueError(f"{cid}: expected 4-modality volume, got {img_arr.shape}")
    if img_arr.shape[:3] != lbl_arr.shape:
        raise ValueError(f"{cid}: spatial mismatch {img_arr.shape[:3]} vs {lbl_arr.shape}")

    img_zooms = tuple(float(z) for z in img_nii.header.get_zooms()[:3])
    lbl_zooms = tuple(float(z) for z in lbl_nii.header.get_zooms()[:3])
    if not np.allclose(img_zooms, lbl_zooms, atol=1e-3):
        raise ValueError(f"{cid}: spacing mismatch {img_zooms} vs {lbl_zooms}")
    if not np.allclose(img_nii.affine, lbl_nii.affine, atol=1e-3):
        raise ValueError(f"{cid}: affine mismatch between image and label")

    flair = extract_flair_channel(img_arr, flair_index=0)
    wt_mask = binarize_whole_tumour(lbl_arr, valid_labels=(0, 1, 2, 3))

    bbox = compute_brain_crop_bbox(flair, margin=BRAIN_CROP_MARGIN)
    wt_total = int(np.sum(wt_mask))
    wt_in_crop = int(np.sum(wt_mask[bbox]))
    truncated_voxels = wt_total - wt_in_crop
    if truncated_voxels != 0:
        raise ValueError(f"{cid}: brain crop truncated {truncated_voxels} reference tumour voxels")

    out_img_nii = nib.Nifti1Image(flair.astype(np.float32), img_nii.affine)
    out_img_nii.set_data_dtype(np.float32)
    out_img_nii.header.set_zooms(img_zooms)
    nib.save(out_img_nii, str(img_out_dir / f"{cid}.nii.gz"))

    out_lbl_nii = nib.Nifti1Image(wt_mask.astype(np.uint8), lbl_nii.affine)
    out_lbl_nii.set_data_dtype(np.uint8)
    out_lbl_nii.header.set_zooms(lbl_zooms)
    nib.save(out_lbl_nii, str(lbl_out_dir / f"{cid}.nii.gz"))

    # Compact fingerprint (mean across 8x8x8 coarse grid) for near-duplicate checking.
    nz = flair > 0
    f_vals = flair[nz] if np.any(nz) else flair.ravel()
    normed = np.zeros_like(flair, dtype=np.float32)
    std = float(f_vals.std())
    if np.any(nz) and std > 1e-8:
        normed[nz] = (f_vals - float(f_vals.mean())) / std
    fp = normed[::16, ::16, ::12].astype(np.float32).ravel()

    record = {
        "case_id": cid,
        "source_image_member": f"Task01_BrainTumour/imagesTr/{cid}.nii.gz",
        "source_label_member": f"Task01_BrainTumour/labelsTr/{cid}.nii.gz",
        "source_image_bytes": int(img_loc[1]),
        "source_label_bytes": int(lbl_loc[1]),
        "source_image_sha256": img_sha256,
        "source_label_sha256": lbl_sha256,
        "shape": list(flair.shape),
        "spacing_mm": [round(z, 4) for z in img_zooms],
        "axcodes": list(nib.aff2axcodes(img_nii.affine)),
        "brain_crop_bbox": [[s.start, s.stop] for s in bbox],
        "wt_voxels": wt_total,
        "wt_truncated_by_brain_crop": truncated_voxels,
        "raw_label_values": [int(v) for v in np.unique(lbl_arr)],
    }
    return record, fp


def audit_near_duplicates(
    records: list[dict[str, Any]],
    fingerprints: dict[str, np.ndarray],
    splits: dict[str, list[str]],
) -> dict[str, Any]:
    """Verify hash uniqueness and check coarse spatial intensity similarity across splits."""
    img_hashes = [r["source_image_sha256"] for r in records]
    lbl_hashes = [r["source_label_sha256"] for r in records]

    cids = sorted(fingerprints.keys())
    mat = np.stack([fingerprints[c] for c in cids], axis=0)
    norms = np.linalg.norm(mat, axis=1, keepdims=True)
    norms = np.where(norms > 1e-8, norms, 1.0)
    unit = mat / norms
    sim = unit @ unit.T
    np.fill_diagonal(sim, -1.0)
    max_cos_sim = float(np.max(sim))

    high_pairs = []
    if max_cos_sim > 0.995:
        split_of = {c: sp for sp, ids in splits.items() for c in ids}
        rows, cols = np.where(sim > 0.995)
        for i, j in zip(rows.tolist(), cols.tolist(), strict=True):
            if i < j:
                high_pairs.append(
                    {
                        "case_a": cids[i],
                        "split_a": split_of[cids[i]],
                        "case_b": cids[j],
                        "split_b": split_of[cids[j]],
                        "cosine_similarity": round(float(sim[i, j]), 5),
                    }
                )

    return {
        "unique_image_sha256": len(set(img_hashes)),
        "unique_label_sha256": len(set(lbl_hashes)),
        "exact_duplicate_count": len(records) - len(set(img_hashes)),
        "max_coarse_cosine_similarity": round(max_cos_sim, 5),
        "near_duplicate_pairs_gt_0_995": high_pairs,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Fetch verified 200-case Task01 FLAIR subset.")
    parser.add_argument("--data-dir", type=Path, default=Path("data/Task01_BrainTumour"))
    parser.add_argument("--artifacts-dir", type=Path, default=Path("artifacts"))
    parser.add_argument("--sample-count", type=int, default=200)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()

    t0 = time.perf_counter()
    total_bytes, etag = http_head()
    print(f"Archive: {SOURCE_URL} | bytes={total_bytes:,} | ETag={etag}")

    hdr = fetch_range(DATASET_JSON_OFFSET, 512)
    info = tarfile.TarInfo.frombuf(hdr, encoding="utf-8", errors="surrogateescape")
    if info.name != "Task01_BrainTumour/dataset.json":
        raise RuntimeError(f"Unexpected entry at {DATASET_JSON_OFFSET}: {info.name}")
    ds_bytes = fetch_range(DATASET_JSON_OFFSET + 512, int(info.size))
    ds_meta = json.loads(ds_bytes.decode("utf-8"))

    if ds_meta.get("modality", {}).get("0") != "FLAIR":
        raise RuntimeError(f"Unexpected modality 0: {ds_meta.get('modality')}")
    if int(ds_meta.get("numTraining", 0)) != 484:
        raise RuntimeError(f"Expected numTraining=484, got {ds_meta.get('numTraining')}")

    all_ids = [
        Path(entry["image"]).name.removesuffix(".nii.gz")
        for entry in ds_meta["training"]
        if not Path(entry["image"]).name.startswith("._")
    ]
    splits = select_deterministic_subset(
        all_ids,
        sample_count=args.sample_count,
        train_count=120,
        val_count=40,
        test_count=40,
        seed=args.seed,
    )
    selected_ids = sorted(splits["train"] + splits["val"] + splits["test"])

    print(f"Indexing {len(selected_ids)} selected entries from Task01_BrainTumour.tar...")
    img_offsets, lbl_offsets = index_tar_entries(selected_ids, total_bytes)

    img_out_dir = args.data_dir / "imagesTr_flair"
    lbl_out_dir = args.data_dir / "labelsTr_wt"
    img_out_dir.mkdir(parents=True, exist_ok=True)
    lbl_out_dir.mkdir(parents=True, exist_ok=True)
    (args.data_dir / "dataset.json").write_bytes(ds_bytes)

    records: list[dict[str, Any]] = []
    fingerprints: dict[str, np.ndarray] = {}
    split_of = {cid: sp for sp, cids in splits.items() for cid in cids}

    print(f"Downloading and verifying {len(selected_ids)} FLAIR + WT pairs...")
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = {
            pool.submit(
                _download_and_prepare_case,
                cid,
                img_offsets[cid],
                lbl_offsets[cid],
                img_out_dir,
                lbl_out_dir,
            ): cid
            for cid in selected_ids
        }
        done = 0
        for fut in as_completed(futures):
            rec, fp = fut.result()
            rec["split"] = split_of[rec["case_id"]]
            records.append(rec)
            fingerprints[rec["case_id"]] = fp
            done += 1
            if done % 25 == 0 or done == len(selected_ids):
                print(f"  completed {done}/{len(selected_ids)}")

    records.sort(key=lambda r: r["case_id"])
    dup_audit = audit_near_duplicates(records, fingerprints, splits)
    raw_downloaded_bytes = sum(r["source_image_bytes"] + r["source_label_bytes"] for r in records)

    dropped_twins = [
        {
            "dropped_id": p["case_b"],
            "kept_twin_id": p["case_a"],
            "cosine_similarity": p["cosine_similarity"],
        }
        for p in sorted(
            dup_audit.get("near_duplicate_pairs_gt_0_995", []),
            key=lambda x: str(x["case_b"]),
        )
    ]
    dropped_ids = {d["dropped_id"] for d in dropped_twins}
    if dropped_ids:
        dedup_ids = [cid for cid in selected_ids if cid not in dropped_ids]
        n_dedup = len(dedup_ids)
        n_tr = round(n_dedup * 0.5934)
        n_va = (n_dedup - n_tr) // 2
        n_te = n_dedup - n_tr - n_va
        splits = select_deterministic_subset(
            dedup_ids,
            sample_count=n_dedup,
            train_count=n_tr,
            val_count=n_va,
            test_count=n_te,
            seed=args.seed,
        )
        split_of = {cid: sp for sp, cids in splits.items() for cid in cids}
        for rec in records:
            rec["split"] = (
                "dropped_duplicate" if rec["case_id"] in dropped_ids else split_of[rec["case_id"]]
            )
    else:
        n_dedup = len(selected_ids)

    dedup_meta = {
        "sampled_total": len(selected_ids),
        "duplicates_removed": len(dropped_ids),
        "deduplicated_total": n_dedup,
        "rule": (
            "Drop higher-ID twin (case_b) from each verified BraTS 2016/2017 "
            "near-duplicate pair (cosine_similarity > 0.995)"
        ),
        "dropped_duplicate_ids": dropped_twins,
    }

    args.artifacts_dir.mkdir(parents=True, exist_ok=True)
    splits_payload = {
        "dataset": "Task01_BrainTumour",
        "dataset_name": str(ds_meta.get("name", "BRATS")),
        "license": str(ds_meta.get("licence", "CC-BY-SA 4.0")),
        "release": str(ds_meta.get("release", "2.0 04/05/2018")),
        "reference": str(ds_meta.get("reference", "")).strip(),
        "modality": "FLAIR (channel 0 verified)",
        "target": "Binary Whole Tumour (union of verified labels 1, 2, 3)",
        "seed": int(args.seed),
        "grouping": "case_level_anonymized_brats_id",
        "deduplication": dedup_meta,
        "grouping_note": (
            "MSD Task01 filenames (BRATS_XXX) are anonymized BraTS 2016/2017 volumes without "
            "institutional patient IDs. Similarity audit detected near-duplicate pairs across "
            "cohorts; removing higher-ID duplicates avoids cross-split leakage."
        ),
        "feasibility_dev_ids": list(FEASIBILITY_DEV_IDS),
        "feasibility_ids_in_test": sorted(set(splits["test"]) & set(FEASIBILITY_DEV_IDS)),
        "counts": {
            "source_num_training": int(ds_meta["numTraining"]),
            "source_num_test_unlabeled": int(ds_meta["numTest"]),
            "sampled_initial": len(selected_ids),
            "duplicates_removed": len(dropped_ids),
            "selected_total": n_dedup,
            "train": len(splits["train"]),
            "val": len(splits["val"]),
            "test": len(splits["test"]),
        },
        "splits": splits,
    }
    with (args.artifacts_dir / "splits.json").open("w", encoding="utf-8") as handle:
        json.dump(splits_payload, handle, indent=2)

    manifest_payload = {
        "source_archive_url": SOURCE_URL,
        "source_archive_bytes": total_bytes,
        "source_archive_etag": etag,
        "source_release": str(ds_meta.get("release", "2.0 04/05/2018")),
        "source_license": str(ds_meta.get("licence", "CC-BY-SA 4.0")),
        "verified_modalities": ds_meta.get("modality", {}),
        "selected_modality_index": 0,
        "selected_modality_name": "FLAIR",
        "verified_raw_labels": ds_meta.get("labels", {}),
        "target_definition": {"0": "background", "1": "whole_tumour (union of raw 1, 2, 3)"},
        "raw_payload_bytes_downloaded": int(raw_downloaded_bytes),
        "raw_payload_mib_downloaded": round(raw_downloaded_bytes / (1024**2), 2),
        "brain_crop_margin_voxels": BRAIN_CROP_MARGIN,
        "duplicate_audit": dup_audit,
        "deduplication_summary": dedup_meta,
        "cases": records,
    }
    with (args.artifacts_dir / "dataset_manifest.json").open("w", encoding="utf-8") as handle:
        json.dump(manifest_payload, handle, indent=2)

    elapsed = time.perf_counter() - t0
    print(
        f"Done in {elapsed:.1f}s | downloaded={raw_downloaded_bytes / (1024**2):.1f} MiB | "
        f"train={len(splits['train'])}, val={len(splits['val'])}, test={len(splits['test'])} | "
        f"duplicates={dup_audit['exact_duplicate_count']}"
    )


if __name__ == "__main__":
    main()
