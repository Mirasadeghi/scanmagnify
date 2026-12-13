# Public Demo Data Attribution and CC BY-SA 4.0 Notice

- **Title:** Medical Segmentation Decathlon - Task01 BrainTumour (`release 2.0 04/05/2018`)
- **Source / Benchmark Origin:** BraTS 2016 and 2017 multi-institutional preoperative glioma MRI benchmark (https://www.med.upenn.edu/sbia/brats2017.html) via Medical Segmentation Decathlon (Simpson et al., 2019; Antonelli et al., Nature Communications 2022)
- **Official Source URL:** https://medicaldecathlon.com/ (AWS Open Data archive: `s3://msd-for-monai/Task01_BrainTumour.tar`)
- **License:** Creative Commons Attribution-ShareAlike 4.0 International (CC-BY-SA 4.0)
- **License Text:** https://creativecommons.org/licenses/by-sa/4.0/

## Modifications and Redistribution Notice

The public demonstration bundle contains subset derivatives of CC BY-SA 4.0 data:

1. **`demo_data/viewer_cases.npz` (`20.43 MiB`):** Contains `8` canonical RAS+ full-brain `(240, 240, 155)` FLAIR MRI volumes (single-channel FLAIR extracted from the 4D source NIfTI, scaled relative to 99.5th non-zero percentile and compressed losslessly as `float16` with max abs precision delta `0.000972` without spatial downsampling) from the `37` frozen internal test cases, paired with binary Whole Tumour ground-truth masks (union of source labels 1, 2, 3), ScanMagnify 3D U-Net binary Whole Tumour predictions (`uint8`), and predictive entropy display maps (`1/256`-stepped `float16`, max display delta `0.001953`, leaving all aggregate metrics in `evaluation_summary.json` and `case_results.csv` computed from raw `float32` inference).
2. **`images/dashboard-overview.png` and `images/segmentation-uncertainty.png`:** Dashboard screenshots depicting CC BY-SA 4.0 full-brain FLAIR MRI slices with overlaid Whole Tumour segmentations, predictive entropy maps, and evaluation error overlays.

Per CC BY-SA 4.0 ShareAlike terms, these adapted MRI arrays, derived segmentation outputs, and medical image screenshots remain licensed under **CC BY-SA 4.0** (https://creativecommons.org/licenses/by-sa/4.0/).

The ScanMagnify Python source code (`model.py`, `train.py`, `evaluate.py`, `dashboard.py`, `fetch_task01_subset.py`, `tests/`) is licensed separately under the **MIT License** (see repository [LICENSE](../LICENSE)).
