# AGENTS.md - ScanMagnify Project Rules

## Scope and Safety
- Work strictly inside `/Users/samira/Projects/ScanMagnify`.
- Do not modify `BankMagnify`, `FraudMagnify`, or unrelated projects.
- Use public research data only (`Task04_Hippocampus`, CC BY-SA 4.0). Do not use confidential clinical files or unpublished thesis data.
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
- Canonical RAS+ orientation (`nibabel.as_closest_canonical`): during training augmentation, allow Left-Right flips along axis 0 only; NEVER flip Anterior-Posterior (axis 1) or Inferior-Superior (axis 2).
- Never interpolate segmentation masks with continuous/linear interpolation; use exact inverse padding/cropping or nearest-neighbor only.
- Predictive entropy is normalized to `[0, 1]` via `H / log(K)`. It measures predicted class distribution uncertainty, NOT calibrated probability of clinical failure.
- Case-level uncertainty uses dilated predicted foreground only (never reference masks). Empty predicted foreground is handled by the explicit safeguard (`Empty-mask safeguard`).
- Freeze the experimental low-quality Dice cutoff on validation data before inspecting test results.

## Visual and Public Demo Contract
- Brand palette: Signature Burgundy `#4F171A`, Deep Wine `#361213`, Warm Ivory `#ECE8E7`, Soft Stone `#D5D2CF`, Warm Taupe `#A9A19C`, Dark Espresso `#1C0908`, Canvas `#FAF9F7`.
- Medical viewer: grayscale MRI (never Burgundy-tinted), Anterior `#318579`, Posterior `#C49A45`, fixed uncertainty scale `0.0` to `1.0` (`inferno`).
- Public demo mode (`demo_data/`) must start cleanly without `data/`, `artifacts/`, or GPU, and without displaying missing-file warnings.
