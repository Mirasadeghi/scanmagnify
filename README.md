# ScanMagnify - Medical Imaging Quality Intelligence

**Can medical AI recognize when its predictions need a second look?**

ScanMagnify is a lightweight, reproducible medical imaging AI research prototype that segments the anterior and posterior hippocampus in 3D T1-weighted MRI volumes and evaluates whether single-pass predictive uncertainty can prioritize potentially inaccurate segmentations for human quality review.

> **Research prototype. Not for diagnosis or clinical decision-making.** This educational benchmark is not a medical device, has no regulatory clearance, and is not validated for clinical workflows.

---

## Business and research problem

Automated 3D segmentation models can achieve strong average overlap across a benchmark while still producing localized errors on individual scans. Reviewing every generated mask manually is time-consuming in high-volume research pipelines, so teams often ask whether an automated confidence or uncertainty signal can triage cases for human inspection.

ScanMagnify investigates this question empirically on a frozen test split:

1. Generate a 3D segmentation mask for anterior and posterior hippocampus.
2. Compute voxel-level normalized predictive entropy from the softmax output.
3. Aggregate entropy into a prediction-only case uncertainty score.
4. Rank cases for human review and compare against random selection under constrained review budgets.

Crucially, the project separates **segmentation accuracy**, **predictive uncertainty**, **observed errors**, and **clinical reliability**: uncertain outputs are not automatically wrong, and confident outputs are not guaranteed to be correct.

---

## Dashboard preview

![ScanMagnify Dashboard Overview](images/dashboard-overview.png)

---

## Main capabilities

- **3D MRI segmentation:** Lightweight MONAI 3D U-Net (`282,610` parameters) trained with Dice + Cross-Entropy loss on canonical RAS+ MRI volumes.
- **Predictive entropy:** Voxel-level Shannon entropy normalized to `[0, 1]` via `H / log(K)` with numerical zero-probability safeguards.
- **Case-level uncertainty ranking:** Mean entropy computed strictly over the dilated predicted foreground (never reference masks), paired with an explicit `Empty-mask safeguard`.
- **Human review capacity simulator:** Interactive budget simulation (`0%` to `100%`) comparing uncertainty ranking against analytical random review and an evaluation-only risk-coverage curve.
- **Synchronized 2x2 medical imaging workstation:** Inspect Original MRI (with display-only window/level and optional bilinear display smoothing), Predicted segmentation (Teal Anterior, Amber Posterior, thin contours), Predictive entropy heatmap over MRI (`0.0-1.0` fixed scale), and an unmistakably labeled Evaluation-only 4th viewport (reference contours, foreground error, or Anterior/Posterior class error), plus focused single-viewport mode and quick-jump illustrative cases (`hippocampus_360`, `hippocampus_087`).
- **Reusable evaluation workflow:** Streamlit-independent and PyTorch-independent metrics, ranking, and simulator functions in `evaluate.py`.

---

## Quick start

### Option A - Public demo mode (no raw dataset or PyTorch required)

Run the lightweight dashboard immediately using the precomputed `demo_data/` bundle:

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

2. Download and extract the public dataset into `data/Task04_Hippocampus`:

```bash
mkdir -p data
curl -fsSL https://msd-for-monai.s3-us-west-2.amazonaws.com/Task04_Hippocampus.tar -o data/Task04_Hippocampus.tar
tar -xf data/Task04_Hippocampus.tar -C data
```

3. Verify the forward/backward pass on 2 cases, train the 3D U-Net, and evaluate the frozen test split:

```bash
python train.py --overfit-test --device auto
python train.py --epochs 30 --patience 8 --seed 42 --device auto
python evaluate.py --device cpu
```

4. Launch the dashboard in local research mode and run automated tests:

```bash
streamlit run dashboard.py --server.port 8505 --server.address 127.0.0.1
pytest -v
ruff check .
```

---

## Dataset and methodology

- **Source:** Medical Segmentation Decathlon - Task04 Hippocampus ([medicaldecathlon.com](https://medicaldecathlon.com/)), attributed to Vanderbilt University Medical Center, `release 1.0 04/05/2018`.
- **License:** Dataset files, the `12`-case `demo_data/viewer_cases.npz` subset, and rendered MRI screenshots in `images/` are licensed under **CC BY-SA 4.0** (https://creativecommons.org/licenses/by-sa/4.0/), kept separate from the **MIT** license on ScanMagnify code.
- **Verified disk audit (`390` vs `394` reconciliation):** The downloaded official archive (`release 1.0 04/05/2018`) contains `260` labeled training volumes (`imagesTr`/`labelsTr`) and `130` unlabeled official test volumes (`imagesTs`), totaling `390` volumes (case IDs `1..394` with `4` omitted IDs: `31, 32, 85, 86`). Canonical `RAS` orientation, isotropic `1.0 x 1.0 x 1.0 mm` voxel spacing, spatial shapes ranging from `[31, 40, 24]` to `[43, 59, 47]`, labels `{0: background, 1: Anterior, 2: Posterior}`. Zero missing pairs, zero exact duplicates, and zero shape/std near-duplicates.
- **Confirmed vs suspected participant grouping:** Filenames and NIfTI headers contain **no confirmed subject identifiers**, so splits were constructed at the **volume level** (`seed=42`: `182` train / `39` validation / `39` frozen test). However, auditing consecutive odd-even IDs `(2k-1, 2k)` across all `195` pairs shows `100%` matching voxel dtype and `r = 0.9996` mean/std intensity correlation (versus `r = 0.678` for `(2k, 2k+1)`), strongly indicating paired left/right hippocampus crops from the `195` source participants. Under this unconfirmed pairing heuristic, `90` pairs fall inside `imagesTr`, producing `12` suspected train-test, `8` val-test, and `17` train-val cross-split pairs (including `hippocampus_360` <-> `359` and `hippocampus_087` <-> `088`). Therefore, independent subject-level evaluation cannot be claimed, and grouped re-evaluation is required before external release as a subject-independent benchmark.
- **Preprocessing and augmentation:** Canonical `RAS+` loading via NiBabel, per-volume z-score normalization, zero-padding to multiples of `4` with exact inverse cropping (`unpad_volume`, zero label interpolation). Training-only augmentation applies Left-Right flips along axis 0 only (never Anterior-Posterior or Inferior-Superior) plus mild intensity scaling, shift, and Gaussian noise.
- **Model and training:** MONAI 3D `UNet` (`channels=(16, 32, 64)`, `strides=(2, 2)`, `num_res_units=2`, `norm="instance"`, `282,610` trainable parameters), `DiceCELoss(include_background=False, to_onehot_y=True, softmax=True)`, `AdamW(lr=1e-3, weight_decay=1e-4)`, cosine annealing schedule, batch size `1`, max `30` epochs with early stopping (`patience=8`) on Apple M1 Pro `mps`. Best checkpoint selected exclusively on validation mean foreground Dice (`best_epoch=17`, `val_mean_dice=0.8674`, total training time `260.0s`).
- **Frozen evaluation protocol:** Before inspecting test labels, the experimental low-quality threshold was frozen as the validation lower quartile (`Q1`) mean foreground Dice: `0.85036`. Case uncertainty aggregates normalized entropy over the 2-iteration dilated predicted foreground mask (`Empty-mask safeguard` ranks empty predictions first).

---

## Actual measured results (frozen internal test split, n = 39)

| Metric | Measured result |
|---|---|
| Mean / median foreground Dice | `0.8803` / `0.8815` (SD `0.0260`, IQR `0.0330`) |
| Anterior / Posterior hippocampus Dice | `0.8893` / `0.8713` |
| Valid HD95 (Anterior / Posterior / Mean) | `1.32 mm` / `1.29 mm` / `1.30 mm` (`0` undefined cases) |
| Experimental low-quality cases (`Dice < 0.85036`) | `5` of `39` cases |
| Empty-mask safeguard triggered | `0` of `39` cases |
| Uncertainty-error Spearman correlation | `rho = 0.012` (`p = 0.9415`) |
| Failure detection AUROC / Average Precision | `0.365` / `0.123` |
| Review budget 20% (`7` of `39` flagged, `17.9%` workload) | `1 / 5` low-quality captured (`20.0%`) vs `0.90 / 5` (`17.9%`) expected random |
| Mean unreviewed error at 20% budget | `0.1201` (uncertainty) vs `0.1197` (random baseline) |
| Inference latency (M1 Pro CPU, single pass) | `10.94 ms` mean (`11.07 ms` median) per volume |

---

## Key finding

**On this well-trained lightweight 3D U-Net (`mean Dice = 0.8803`), single-pass dilated-foreground predictive entropy did not outperform random review.**

- The Spearman correlation between case-level entropy and segmentation error (`1 - Dice`) was near zero (`rho = 0.012`, `p = 0.9415`), and failure-detection AUROC was `0.365`.
- At the predefined `20%` review budget (`7` cases flagged), uncertainty ranking captured `1` of `5` low-quality cases (`20.0%`), virtually identical to the `0.90` cases (`17.9%`) expected from random selection.
- Inspection of individual cases explains why: the lowest-Dice test volumes (`hippocampus_358` at Dice `0.8211`, rank `#23`; `hippocampus_360` at Dice `0.8457`, rank `#39` with the lowest uncertainty `0.0839`) exhibited **confident boundary misclassifications** with sharp softmax distributions, whereas clean cases with slight boundary ambiguity (`hippocampus_087`, Dice `0.9228`, rank `#4`) had marginally higher boundary entropy (`0.0956`).

This negative empirical result demonstrates why uncertainty-based triage policies must be benchmarked rather than assumed effective.

---

## Architecture

```mermaid
flowchart LR
    A["3D MRI (NIfTI)"] --> B["Canonical RAS+ & Z-Score & Divisible Pad"]
    B --> C["MONAI 3D U-Net (282,610 params)"]
    C --> D["Unpadded Mask & Normalized Entropy (0-1)"]
    D --> E["Dilated-FG Score & Frozen Evaluation"]
    E --> F["Streamlit Quality Intelligence Dashboard"]
```

---

## Reusable evaluation example

`evaluate.py` has zero Streamlit or PyTorch runtime dependencies and can evaluate uncertainty rankings from any compatible arrays or case-level table:

```python
import pandas as pd
from evaluate import compute_failure_detection_metrics, simulate_review_policy

cases = pd.DataFrame(
    [
        {
            "case_id": "scan_01",
            "uncertainty_score": 0.42,
            "is_empty_prediction": False,
            "segmentation_error": 0.28,
            "is_low_quality": True,
        },
        {
            "case_id": "scan_02",
            "uncertainty_score": 0.31,
            "is_empty_prediction": False,
            "segmentation_error": 0.11,
            "is_low_quality": False,
        },
        {
            "case_id": "scan_03",
            "uncertainty_score": 0.19,
            "is_empty_prediction": False,
            "segmentation_error": 0.24,
            "is_low_quality": True,
        },
        {
            "case_id": "scan_04",
            "uncertainty_score": 0.14,
            "is_empty_prediction": False,
            "segmentation_error": 0.07,
            "is_low_quality": False,
        },
        {
            "case_id": "scan_05",
            "uncertainty_score": 0.11,
            "is_empty_prediction": False,
            "segmentation_error": 0.09,
            "is_low_quality": False,
        },
    ]
)

fd = compute_failure_detection_metrics(cases)
budget_20 = simulate_review_policy(cases, review_capacity_pct=20.0, minutes_per_case=3.0)
print(f"Spearman rho: {fd['spearman_rho']:.3f}, AUROC: {fd['auroc']:.3f}")
print(
    f"Flagged: {budget_20['n_reviewed']}, Captured: {budget_20['low_quality_captured']}/{budget_20['low_quality_total']}"
)
```

---

## Limitations and responsible use

- **Educational research prototype only:** Not intended for diagnosis, triage, patient safety decisions, or clinical use.
- **Single public ROI benchmark:** Evaluated only on `39` internal test volumes of cropped T1-weighted hippocampus ROIs from MSD Task04; does not generalize to whole-brain scans, other anatomies, scanners, or hospital sites.
- **Volume-level splitting and suspected cross-split pairs:** Lack of confirmed patient metadata prevented subject-level splitting; consecutive odd-even `(2k-1, 2k)` intensity correlation (`r = 0.9996`) strongly suggests paired left/right crops from `195` subjects (`12` suspected train-test and `8` suspected val-test pairs). Grouped re-evaluation is required before claiming subject-level independence.
- **Experimental quality threshold:** The validation `Q1` Dice cutoff (`0.85036`) is a relative benchmark criterion, not a clinically validated acceptance bar.
- **Uncalibrated entropy and confident failures:** Normalized predictive entropy reflects softmax distribution ambiguity within one deterministic forward pass, not calibrated error probability; confident missegmentations occur.
- **Review assumptions:** Flagging a case does not prove a reviewer would detect or correct the error, and workload minutes in the simulator are hypothetical illustrations only.

---

## Author and licenses

**Samira Sadeghi**
M.Sc. Data Science candidate - Medical Imaging, Machine Learning and Applied AI

- Authored code in this repository: **MIT License** ([LICENSE](LICENSE))
- Public MRI data, `demo_data/viewer_cases.npz`, and dashboard MRI screenshots (`images/`): **CC BY-SA 4.0** (https://creativecommons.org/licenses/by-sa/4.0/) - adapted from Medical Segmentation Decathlon Task04 Hippocampus (`release 1.0 04/05/2018`, Vanderbilt University Medical Center; see [demo_data/ATTRIBUTION.md](demo_data/ATTRIBUTION.md))
