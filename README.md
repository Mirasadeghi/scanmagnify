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
- **Confirmed vs suspected grouping and conservative proxy split:** Filenames and NIfTI headers contain **no confirmed participant identifiers**. Statistical inspection of consecutive odd-even IDs `(2k-1, 2k)` across all `195` pairs shows `100%` matching voxel dtype and `r = 0.9996` mean/std intensity correlation (versus `r = 0.678` for `(2k, 2k+1)`), strongly indicating paired left/right hippocampus crops from the `195` source participants. In the initial volume-level benchmark (`182` train / `39` val / `39` test), this produced `12` suspected train-test, `8` val-test, and `17` train-val cross-split pairs. The primary benchmark therefore uses **group-aware internal evaluation using inferred bilateral hippocampus pairings** (`group_id = (numeric_volume_id + 1) // 2` via `GroupShuffleSplit`, `seed=42`) across the `260` labeled volumes (`170` inferred groups: `90` size-2 pairs, `80` size-1 singletons): `182` train (`118` groups) / `41` validation (`25` groups) / `37` frozen test (`27` groups), with **`0` cross-split proxy group overlaps**. Because true participant IDs are unconfirmed and this is a follow-up internal evaluation on an already examined dataset, patient-level independence and external clinical validity cannot be claimed.
- **Preprocessing and augmentation:** Canonical `RAS+` loading via NiBabel, per-volume z-score normalization, zero-padding to multiples of `4` with exact inverse cropping (`unpad_volume`, zero label interpolation). Training-only augmentation applies Left-Right flips along axis 0 only (never Anterior-Posterior or Inferior-Superior) plus mild intensity scaling, shift, and Gaussian noise.
- **Model and training (fresh from scratch):** MONAI 3D `UNet` (`channels=(16, 32, 64)`, `strides=(2, 2)`, `num_res_units=2`, `norm="instance"`, `282,610` trainable parameters), `DiceCELoss(include_background=False, to_onehot_y=True, softmax=True)`, `AdamW(lr=1e-3, weight_decay=1e-4)`, cosine annealing schedule, batch size `1`, max `30` epochs with early stopping (`patience=8`) on Apple M1 Pro `mps`. Best checkpoint selected exclusively on validation mean foreground Dice (`best_epoch=20`, `val_mean_dice=0.8630`, `28` epochs executed in `255.4s`).
- **Frozen evaluation protocol:** Before inspecting grouped test labels, the experimental low-quality threshold was derived and frozen as the validation lower quartile (`Q1`) mean foreground Dice: `0.84531`. Case uncertainty aggregates normalized entropy over the 2-iteration dilated predicted foreground mask (`Empty-mask safeguard` ranks empty predictions first).

---

## Actual measured results (Primary experiment: group-aware internal test split, n = 37)

| Metric | Measured result |
|---|---|
| Test volumes / inferred groups | `37` volumes / `27` inferred groups (`0` cross-split overlaps) |
| Mean / median foreground Dice | `0.87645` / `0.88467` (SD `0.03589`, IQR `0.03236`) |
| Anterior / Posterior hippocampus Dice | `0.88270` / `0.87021` |
| Valid HD95 (Anterior / Posterior / Mean) | `1.3901 mm` / `1.3479 mm` / `1.3690 mm` (`0` undefined cases) |
| Experimental low-quality cases (`Dice < 0.84531`) | `8` of `37` cases |
| Empty-mask safeguard triggered | `0` of `37` cases |
| Uncertainty-error Spearman correlation | `rho = 0.1325` (`p = 0.4343`) |
| Failure detection AUROC / Average Precision | `0.634` / `0.408` |
| Review budget 20% (`7` of `37` flagged, `18.9%` workload) | `2 / 8` low-quality captured (`25.0%`) vs `1.51 / 8` (`18.9%`) expected random |
| Mean unreviewed error at 20% budget | `0.1233` (uncertainty) vs `0.1235` (random baseline) |
| Inference latency (M1 Pro CPU, single pass) | `10.99 ms` mean (`11.04 ms` median) per volume |

### Original (volume-level) vs Primary (group-aware) comparison

| Metric | Original experiment (volume-level split) | Primary experiment (group-aware proxy split) |
|---|---|---|
| Split strategy | Random volume-level (`seed=42`) | `GroupShuffleSplit` on `(numeric_id + 1) // 2` (`seed=42`) |
| Volume counts (train / val / test) | `182 / 39 / 39` | `182 / 41 / 37` |
| Group counts (train / val / test) | Not grouped (`170` total inferred) | `118 / 25 / 27` (`170` total inferred) |
| Suspected cross-split pair overlap | `12` train-test, `8` val-test, `17` train-val | `0` under inferred proxy grouping |
| Frozen val Q1 Dice cutoff | `0.85036` (`5` low-quality test cases) | `0.84531` (`8` low-quality test cases) |
| Mean foreground Dice | `0.88031` | `0.87645` |
| Anterior / Posterior Dice | `0.88934` / `0.87129` | `0.88270` / `0.87021` |
| Mean HD95 (mm) | `1.3046` (`0` undefined) | `1.3690` (`0` undefined) |
| Uncertainty-error Spearman rho | `0.0121` (`p = 0.9415`) | `0.1325` (`p = 0.4343`) |
| Failure detection AUROC / AP | `0.365` / `0.123` | `0.634` / `0.408` |
| 20% review capture vs random | `1 / 5` (`20.0%`) vs `0.90` random (`7 / 39` flagged) | `2 / 8` (`25.0%`) vs `1.51` random (`7 / 37` flagged) |

*Note: These two experiments evaluate different test volume subsets (`39` vs `37` scans) and separate validation-derived low-quality cutoffs (`0.85036` vs `0.84531`). They are not directly paired statistical measurements, and numerical differences cannot be attributed exclusively to leakage prevention.*

---

## Key finding

**Good average segmentation performance does not guarantee reliable failure detection.**

- Even after removing suspected cross-split bilateral pairing leakage (`mean Dice = 0.87645`, `mean HD95 = 1.3690 mm`), single-pass predictive entropy showed a weak, statistically non-significant association with segmentation error (`Spearman rho = 0.1325`, `p = 0.4343`; `AUROC = 0.634`, `AP = 0.408`).
- At the predefined `20%` review budget (`7` of `37` cases flagged), uncertainty ranking captured `2` of `8` low-quality cases (`25.0%`) compared with `1.51` cases (`18.9%`) expected under random selection (`+0.49` cases above random, leaving mean unreviewed error at `0.1233` vs `0.1235` for random). There is no evidence of statistically meaningful superiority over random review.
- Case inspection confirms why: the model can still make **confident boundary mistakes** (for example, `hippocampus_042` scored `0.8098` Dice while ranking `#34` of `37` with below-median uncertainty `0.0760`), while accurate cases near anatomical boundaries can carry higher entropy (`hippocampus_133` scored `0.9165` Dice yet ranked `#3` with `0.0863` uncertainty).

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
- **Single public ROI benchmark (follow-up internal evaluation):** Evaluated on `37` grouped internal test volumes (`27` inferred bilateral groups) of cropped T1-weighted hippocampus ROIs from MSD Task04 after the dataset was already examined in the earlier volume-level run; does not generalize to whole-brain scans, other anatomies, scanners, or external hospital cohorts.
- **Proxy participant grouping without confirmed IDs:** Because MSD Task04 provides no confirmed participant identifiers, `group_id = (numeric_volume_id + 1) // 2` is a conservative proxy rule (`0` cross-split proxy overlaps) rather than a verified patient-independent clinical evaluation.
- **Experimental quality threshold:** The validation `Q1` Dice cutoff (`0.84531`) is a relative benchmark criterion, not a clinically validated acceptance bar.
- **Uncalibrated entropy and confident failures:** Normalized predictive entropy reflects softmax distribution ambiguity within one deterministic forward pass, not calibrated error probability; confident missegmentations occur.
- **Review assumptions:** Flagging a case does not prove a reviewer would detect or correct the error, and workload minutes in the simulator are hypothetical illustrations only.

---

## Author and licenses

**Samira Sadeghi**
M.Sc. Data Science candidate - Medical Imaging, Machine Learning and Applied AI

- Authored code in this repository: **MIT License** ([LICENSE](LICENSE))
- Public MRI data, `demo_data/viewer_cases.npz`, and dashboard MRI screenshots (`images/`): **CC BY-SA 4.0** (https://creativecommons.org/licenses/by-sa/4.0/) - adapted from Medical Segmentation Decathlon Task04 Hippocampus (`release 1.0 04/05/2018`, Vanderbilt University Medical Center; see [demo_data/ATTRIBUTION.md](demo_data/ATTRIBUTION.md))
