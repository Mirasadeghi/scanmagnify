# AGENTS.md - ScanMagnify Project Rules

## Scope and Safety
- Work strictly inside `/Users/samira/Projects/ScanMagnify`.
- Do not modify `BankMagnify`, `FraudMagnify`, or unrelated projects.
- Use public research data only (`Task01_BrainTumour`, CC BY-SA 4.0). Do not use confidential clinical files or unpublished thesis data.
- Keep zero additional paid spend (EUR 0).
- Research prototype only. Never claim clinical readiness, diagnostic validity, or patient safety.

## Typography and Dash Rule
- NEVER use Unicode em dash (U+2014) or en dash (U+2013) in any authored file, docstring, comment, UI text, chart label, error message, test, or Git commit message.
- Use ASCII hyphens (`-`) only.

## Code Quality and Architecture
- Keep code simple, readable, and junior-maintainable (KISS, DRY, YAGNI).
- Do not add extra neural architectures, ensembles, second uncertainty methods, extra datasets, databases, FastAPI, or Docker.
- Keep `model.py` and `evaluate.py` independent of Streamlit.
- Keep `dashboard.py` independent of `torch`, `monai`, and `nibabel` so public demo deployment remains lightweight.

## Scientific and Evaluation Discipline
- Freeze `artifacts/splits.json` before model training and never tune thresholds or hyperparameters on the test split.
- Canonical RAS+ orientation (`nibabel.as_closest_canonical`), FLAIR channel `0` only, binary Whole Tumour target (union of raw labels `1, 2, 3`).
- During training augmentation, allow Left-Right flips along axis 0 only and keep skull-stripped background strictly `0.0`.
- Apply intensity normalization strictly over non-zero brain voxels; use image-derived non-zero brain cropping (`BRAIN_CROP_MARGIN=4`) and restore all predictions and entropy maps onto the full canonical `(240, 240, 155)` spatial grid.
- Never interpolate segmentation masks with continuous/linear interpolation; use exact inverse padding/uncropping or nearest-neighbor only.
- Predictive entropy is normalized to `[0, 1]` via `H / log(2)`. It measures predicted class distribution uncertainty, NOT calibrated probability of clinical failure.
- Case-level uncertainty uses dilated predicted foreground only (never reference masks). Empty predicted foreground is handled by the explicit safeguard (`Empty-mask safeguard`).
- Freeze the experimental low-quality Dice cutoff (`val Q1`) on validation data before inspecting test results.

## Visual and Public Demo Contract
- Application shell palette: Signature Burgundy `#4F171A`, Deep Wine `#361213`, Warm Ivory `#ECE8E7`, Soft Stone `#D5D2CF`, Warm Taupe `#A9A19C`, Dark Espresso `#1C0908`, Canvas `#FAF9F7`.
- High-contrast full-brain medical workstation: 2x2 synchronized Axial-first viewports on dark charcoal `#16171A`, grayscale FLAIR MRI (never Burgundy-tinted), Electric Cyan `#00E5FF` Whole Tumour prediction, Vivid Yellow `#FFD600` ground truth contour, Bright Emerald `#00E676` TP, Electric Blue `#448AFF` FP, Hot Pink `#FF1744` FN, and fixed uncertainty scale `0.0` to `1.0` (`plasma` default, `inferno` or `turbo` selectable). Display-only bilinear MRI smoothing and tight brain framing must never alter source data or categorical masks (always nearest-neighbor).
- Public demo mode (`demo_data/`) must start cleanly without `data/`, `artifacts/`, PyTorch/MONAI, or GPU, and without displaying missing-file warnings.
- Dataset split disclosure: MSD Task01 `release 2.0 04/05/2018` (`484` labeled glioma volumes, BraTS 2016/2017) uses anonymized `BRATS_XXX` identifiers without institutional patient IDs. Across `200` deterministically sampled cases (`seed=42`), a coarse-grid similarity audit detected `18` near-duplicate pairs (`brain corr = 1.0000` across cohorts); removing the `18` higher-ID duplicates left `182` distinct volumes (`108` train / `37` val / `37` test, with feasibility-inspected IDs and twins pinned to train).
