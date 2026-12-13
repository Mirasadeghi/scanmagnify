# ScanMagnify - Medical Imaging Quality Intelligence

[![CI](https://github.com/Mirasadeghi/scanmagnify/actions/workflows/ci.yml/badge.svg)](https://github.com/Mirasadeghi/scanmagnify/actions/workflows/ci.yml)
[![Streamlit App](https://img.shields.io/badge/Live%20Demo-Streamlit%20Cloud-4F171A)](https://scanmagnify.streamlit.app)
[![License: MIT](https://img.shields.io/badge/Code%20License-MIT-376F85)](LICENSE)

**Repository:** https://github.com/Mirasadeghi/scanmagnify  
**Live public workstation:** https://scanmagnify.streamlit.app

**Can medical AI recognize when its predictions need a second look?**

ScanMagnify is a lightweight, reproducible medical imaging AI research prototype that segments Whole Tumour regions in full-brain 3D FLAIR MRI volumes and evaluates whether single-pass predictive uncertainty can prioritize potentially inaccurate segmentations for human quality review.

> **Research prototype. Not for diagnosis or clinical decision-making.** This educational benchmark is not a medical device, has no regulatory clearance, and is not validated for clinical workflows.

---

## Business and research problem

Automated 3D segmentation models can achieve solid average overlap across a benchmark while still producing poor masks on challenging individual scans. Reviewing every generated mask manually is time-consuming in large research pipelines, so teams often ask whether an uncertainty score can flag low-quality outputs for human inspection under constrained review capacity.

ScanMagnify investigates this question empirically on a frozen internal test split:

1. Generate a 3D binary Whole Tumour segmentation mask from full-brain FLAIR MRI.
2. Compute voxel-level normalized predictive entropy from the softmax output.
3. Aggregate entropy over the dilated predicted foreground into a case-level uncertainty score.
4. Rank cases for human review and compare against random selection across review budgets (`0%` to `100%`).

Crucially, the project separates **segmentation accuracy**, **predictive uncertainty**, **observed errors**, and **clinical reliability**: high uncertainty does not guarantee an error, and low uncertainty never guarantees clinical safety.

---

## Dashboard preview

![ScanMagnify Dashboard Overview](images/dashboard-overview.png)

![Full-Brain Synchronized 2x2 Workstation](images/segmentation-uncertainty.png)

---

## Main capabilities

- **Full-brain 3D FLAIR segmentation:** Lightweight MONAI 3D U-Net (`281,609` parameters) trained with Dice + Cross-Entropy loss (`include_background=False`) on canonical RAS+ full-brain FLAIR volumes (`240 x 240 x 155`, `1.0 mm` isotropic), using image-derived brain-bounding-box cropping during forward inference and full-grid spatial restoration afterward.
- **Binary predictive entropy:** Voxel-level Shannon entropy normalized to `[0, 1]` via `H / log(2)` with zero-probability safeguards.
- **Prediction-only review ranking:** Case uncertainty computed over the 2-iteration dilated predicted foreground mask (never reference labels), paired with an explicit `Empty-mask safeguard`.
- **Human review capacity simulator:** Interactive budget simulation (`0%` to `100%`, floor-rounded) comparing uncertainty ranking against analytical random review and an evaluation-only risk-coverage curve.
- **High-contrast 2x2 medical imaging workstation:** Axial-first synchronized inspection (with Coronal and Sagittal planes, display-only tight brain framing, zoom `50-150%`, Bilinear display vs Native pixels, and adjustable window/level) featuring Electric Cyan (`#00E5FF`) Whole Tumour predictions, Plasma/Inferno/Turbo (`0.00-1.00`) predictive entropy overlays, and an evaluation-only 4th viewport (Vivid Yellow `#FFD600` ground-truth contour or Bright Emerald / Electric Blue / Hot Pink TP/FP/FN error map).
- **Reusable evaluation workflow:** Streamlit-independent and PyTorch-independent metrics, ranking, and review simulation functions in `evaluate.py`.

---

## Quick start

### Option A - Public demo mode (no raw dataset, PyTorch, or MONAI required)

Try the live hosted workstation at **https://scanmagnify.streamlit.app** (running `8` precomputed full-resolution `(240, 240, 155)` public research examples with no live GPU inference), or run the lightweight `20.43 MiB` `demo_data/` bundle locally:

```bash
python3.11 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
streamlit run dashboard.py --server.port 8505 --server.address 127.0.0.1
```

### Option B - Full local research reproduction

1. Install training, evaluation, and test dependencies:

```bash
python3.11 -m venv .venv
source .venv/bin/activate
pip install -r requirements-train.txt
```

2. Fetch and verify the `200`-case `FLAIR` + binary `Whole Tumour` subset selectively via HTTP Range requests (automatically deduplicating verified BraTS 2016/2017 twin pairs down to `182` distinct brains without downloading the full `7.09 GiB` multi-modal archive):

```bash
python fetch_task01_subset.py --sample-count 200 --seed 42
```

3. Run the 2-case overfit smoke check and 1-epoch hardware benchmark, train the 3D U-Net on MPS/CPU/CUDA, and run frozen validation-cutoff + test evaluation:

```bash
python train.py --benchmark-epoch --device auto
python train.py --epochs 15 --patience 5 --seed 42 --device auto
python evaluate.py --data-dir data/Task01_BrainTumour --artifacts-dir artifacts --demo-dir demo_data --device auto
```

4. Launch the dashboard in local research mode and run automated checks:

```bash
streamlit run dashboard.py --server.port 8505 --server.address 127.0.0.1
pytest -v
ruff check .
ruff format --check .
```

---

## Migration from cropped hippocampus ROIs (`hippocampus-v1`)

An initial iteration of ScanMagnify (preserved cleanly under Git tag `hippocampus-v1` and archived locally outside tracked files) used `MSD Task04_Hippocampus`, which distributes small cropped `31x40x24` to `43x59x47` T1 ROIs without world-space crop offsets or publicly available original full-brain scans. Because whole-brain context could not be restored without fabricating anatomy, ScanMagnify migrated to **MSD Task01 BrainTumour** full-brain glioma MRI volumes so the workstation displays complete `240 x 240 x 155` brain anatomy with high-contrast overlays while reusing the same lightweight 3D U-Net, normalized predictive entropy, and review simulator architecture.

---

## Dataset and methodology

- **Source:** Medical Segmentation Decathlon - Task01 BrainTumour ([medicaldecathlon.com](https://medicaldecathlon.com/)), AWS Open Data (`s3://msd-for-monai/Task01_BrainTumour.tar`, `7,608,266,240` bytes, `release 2.0 04/05/2018`, derived from BraTS 2016 and 2017 multi-institutional glioma scans at `https://www.med.upenn.edu/sbia/brats2017.html`).
- **License:** Source data, the `8`-case `demo_data/viewer_cases.npz` bundle (`20.43 MiB`), and MRI screenshots in `images/` are licensed under **CC BY-SA 4.0** (https://creativecommons.org/licenses/by-sa/4.0/), kept separate from the **MIT** license on ScanMagnify code.
- **Verified dataset properties:** `484` labeled training cases and `266` official unlabeled test cases (`750` total), canonical `RAS+` orientation, `240 x 240 x 155 x 4` dimensions, `1.0 x 1.0 x 1.0 mm` voxel spacing, modalities `{0: FLAIR, 1: T1w, 2: t1gd, 3: T2w}`, labels `{0: background, 1: edema, 2: non-enhancing tumor, 3: enhancing tumour}`.
- **Modality, target, and duplicate-pair audit:** Uses `FLAIR` (channel `0`) only and converts verified labels into binary **Whole Tumour** (`1 = labels 1, 2, or 3`, `0 = background`). From `200` deterministically sampled labeled cases (`seed=42`, `1,878.82 MiB` verified via HTTP Range), `0` exact SHA-256 duplicates were found, but cross-cohort FLAIR similarity auditing flagged `18` near-duplicate twin pairs (`brain corr = 1.0000`, `WT IoU = 0.8956-1.0000`) reflecting BraTS 2016/2017 overlap inside MSD Task01 (`0` other pairs above cosine similarity `0.95`). Dropping the `18` higher-ID twins left **`182` distinct volumes**, split deterministically (`seed=42`) into **`108` train / `37` validation / `37` frozen test**, with feasibility-inspected cases (`BRATS_206`, `BRATS_306`, `BRATS_457`) and kept twin `BRATS_220` pinned to `train` (`0` feasibility/twin IDs in `test`).
- **Preprocessing and restoration:** Non-zero brain-only z-score normalization (`nonzero_only=True`, keeping skull-stripped zero background exact `0.0`), image-derived brain-bounding-box crop (`margin=4`, verified `0` truncated tumour voxels across all `200` downloaded cases), and padding to multiples of `4`. During inference, outputs (`pred_mask`, `entropy_map`, `probs`) are unpadded and restored onto the full canonical `(240, 240, 155)` spatial grid with zero continuous mask interpolation.
- **Model and training (fresh from scratch on Apple M1 Pro `mps`):** MONAI 3D `UNet` (`channels=(16, 32, 64)`, `strides=(2, 2)`, `num_res_units=2`, `norm="instance"`, `out_channels=2`, `281,609` trainable parameters), `DiceCELoss(include_background=False, to_onehot_y=True, softmax=True)`, `AdamW(lr=1e-3, weight_decay=1e-4)`, cosine annealing schedule, batch size `1`, `15` epochs (`patience=5`) in `3602.2s` (`239s` avg/epoch; `4,980.8 MB` MPS driver peak). Best checkpoint selected strictly by validation Whole Tumour Dice (`best_epoch=15`, `val_mean_dice=0.79986`).
- **Frozen uncertainty protocol:** Prior to test inspection, the validation lower quartile (`Q1`) Whole Tumour Dice cutoff was frozen at `0.75159` (`val_median_dice=0.85129`).

---

## Actual measured results (Exploratory frozen internal test split, n = 37)

| Metric | Measured result |
|---|---|
| Test cases evaluated | `37` distinct full-brain FLAIR volumes (`0` duplicates) |
| Mean / median Whole Tumour Dice | `0.79215` / `0.84449` (SD `0.15602`, IQR `0.14847`) |
| Valid HD95 (Whole Tumour) | `17.1352 mm` mean / `8.3666 mm` median (`0` undefined cases) |
| Experimental low-quality cases (`Dice < 0.75159`) | `11` of `37` cases |
| Empty-mask safeguard triggered | `0` of `37` cases |
| Uncertainty-error Spearman correlation | `rho = 0.8215` (`p < 0.001`, exact `4.66e-10`) |
| Failure detection AUROC / Average Precision | `0.934` / `0.873` |
| Requested 20% budget (`7` of `37` flagged, `18.9%` workload) | `6 / 11` low-quality captured (`54.5%`) vs `2.08 / 11` (`18.9%`) expected random (Oracle: `7 / 11`) |
| Mean unreviewed error at 20% budget | `0.1591` (uncertainty) vs `0.2078` (random baseline) |
| Inference latency (M1 Pro MPS, full-grid pipeline) | `658.04 ms` mean (`638.81 ms` median) per volume |

---

## Key finding

**On full-brain FLAIR Whole Tumour segmentation, foreground-focused predictive entropy strongly tracks case-level segmentation error and substantially improves low-quality review capture over random selection.**

- Across the `37` frozen test volumes in this exploratory internal benchmark, case uncertainty correlates monotonically with observed `1 - Dice` error (`Spearman rho = 0.8215`, `p < 0.001`, `4.66e-10`) and ranks experimental low-quality segmentations with `AUROC = 0.934` and `AP = 0.873` (measuring failure ranking only, not clinical tumour diagnosis).
- Under a requested `20%` review budget (actual integer workload: `7` of `37` volumes, `18.9%`), uncertainty ranking captured `6` of `11` low-quality cases (`54.5%`, vs `2.08` expected randomly and `7` oracle upper bound), reducing mean segmentation error among the remaining `30` unreviewed cases from `0.2078` to `0.1591`. All `6` top-ranked cases (`BRATS_175`, `BRATS_087`, `BRATS_177`, `BRATS_069`, `BRATS_167`, `BRATS_359`) were actual low-quality segmentations, while `5` of `11` low-quality cases remained unreviewed.
- Even with strong discrimination on this `n=37` benchmark, predictive entropy remains uncalibrated relative to clinical failure severity, and flagged outputs still leave `5` of `11` below-cutoff cases unreviewed at `20%` capacity.

---

## Architecture

```mermaid
flowchart LR
    A["3D FLAIR MRI (240x240x155)"] --> B["RAS+ & Brain Crop (margin=4) & Non-Zero Z-Score"]
    B --> C["MONAI 3D U-Net (281,609 params)"]
    C --> D["Full-Grid Whole Tumour Mask & Entropy H/log(2)"]
    D --> E["Dilated-FG Uncertainty & Review Simulator"]
    E --> F["2x2 High-Contrast Workstation (Streamlit)"]
```

---

## Reusable evaluation example

`evaluate.py` has zero Streamlit or PyTorch runtime dependencies and can evaluate uncertainty rankings from any compatible case-level table:

```python
import pandas as pd
from evaluate import compute_failure_detection_metrics, simulate_review_policy

cases = pd.DataFrame(
    [
        {
            "case_id": "scan_01",
            "uncertainty_score": 0.37,
            "is_empty_prediction": False,
            "segmentation_error": 0.45,
            "is_low_quality": True,
        },
        {
            "case_id": "scan_02",
            "uncertainty_score": 0.32,
            "is_empty_prediction": False,
            "segmentation_error": 0.31,
            "is_low_quality": True,
        },
        {
            "case_id": "scan_03",
            "uncertainty_score": 0.24,
            "is_empty_prediction": False,
            "segmentation_error": 0.12,
            "is_low_quality": False,
        },
        {
            "case_id": "scan_04",
            "uncertainty_score": 0.19,
            "is_empty_prediction": False,
            "segmentation_error": 0.15,
            "is_low_quality": False,
        },
        {
            "case_id": "scan_05",
            "uncertainty_score": 0.15,
            "is_empty_prediction": False,
            "segmentation_error": 0.06,
            "is_low_quality": False,
        },
    ]
)

fd = compute_failure_detection_metrics(cases)
budget_20 = simulate_review_policy(cases, review_capacity_pct=20.0, minutes_per_case=3.0)
print(f"Spearman rho: {fd['spearman_rho']:.3f}, AUROC: {fd['auroc']:.3f}")
print(
    f"Flagged: {budget_20['n_reviewed']}, "
    f"Captured: {budget_20['low_quality_captured']}/{budget_20['low_quality_total']}"
)
```

---

## Limitations and responsible use

- **Educational research prototype only:** Not intended for diagnosis, triage, treatment planning, or clinical decision-making.
- **Single modality and binary target:** Uses preoperative FLAIR MRI only and predicts a single Whole Tumour region; it does not separate edema from necrotic or enhancing tumour subregions, diagnose glioma subtypes, or detect brain metastases.
- **Restricted internal subset and small test sample:** Trained and evaluated on a deterministic `182`-volume deduplicated subset (`108` train / `37` val / `37` test) of BraTS 2016/2017 glioma cases without external hospital validation or confirmed institutional patient IDs.
- **Through-plane slice resolution:** Coronal and sagittal views may look vertically softer than axial slices when source clinical FLAIR scans were acquired with thicker axial slice spacing resampled to `1.0 mm` isotropic.
- **Uncalibrated uncertainty and review assumptions:** Single-pass predictive entropy measures softmax probability ambiguity only (`demo_data/` stores `1/256`-stepped `float16` display entropy with `max_abs_err = 0.001953`, while aggregate metrics use `float32`); low-uncertainty predictions are not guaranteed to be safe to skip clinically, flagging does not prove human error correction, and simulator workload minutes are hypothetical illustrations.

---

## Author and licenses

**Samira Sadeghi**
M.Sc. Data Science candidate - Medical Imaging, Machine Learning and Applied AI

- Authored code in this repository: **MIT License** ([LICENSE](LICENSE))
- Public MRI arrays (`demo_data/viewer_cases.npz`, `20.43 MiB`) and MRI screenshots (`images/`): **CC BY-SA 4.0** (https://creativecommons.org/licenses/by-sa/4.0/) - adapted from Medical Segmentation Decathlon Task01 BrainTumour (`release 2.0 04/05/2018`, BraTS 2016/2017 benchmark; see [demo_data/ATTRIBUTION.md](demo_data/ATTRIBUTION.md))
