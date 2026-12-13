# Public Demo Data Attribution and CC BY-SA 4.0 Notice

- **Title:** Medical Segmentation Decathlon - Task04 Hippocampus (`release 1.0 04/05/2018`)
- **Author / Source:** Vanderbilt University Medical Center (via Medical Segmentation Decathlon)
- **Official Source URL:** https://medicaldecathlon.com/ (AWS Open Data archive: `s3://msd-for-monai/Task04_Hippocampus.tar`)
- **License:** Creative Commons Attribution-ShareAlike 4.0 International (CC-BY-SA 4.0)
- **License Text:** https://creativecommons.org/licenses/by-sa/4.0/

## Derivative and Subset Notice (Modifications Made)

This repository includes two derivative/subset artifacts derived from the CC BY-SA 4.0 MRI source volumes:

1. **`demo_data/viewer_cases.npz`:** Contains `12` representative canonical RAS+ cropped T1-weighted hippocampus MRI ROI volumes (per-volume z-score normalized and stored as `float16` for compact web demo display) from the `37` frozen group-aware internal test cases (`390`-volume release), paired with ScanMagnify 3D U-Net predicted masks and normalized predictive entropy maps, alongside aggregate evaluation tables (`evaluation_summary.json`, `case_results.csv`) covering all `37` test cases.
2. **`images/dashboard-overview.png` and `images/segmentation-uncertainty.png`:** Application screenshots displaying rendered slices of the same CC BY-SA 4.0 cropped hippocampus MRI ROIs with overlaid segmentation contours and entropy maps.

Per CC BY-SA 4.0 ShareAlike terms, these adapted MRI subsets, derivative masks/entropy arrays, and derivative medical image screenshots remain licensed under **CC BY-SA 4.0** (https://creativecommons.org/licenses/by-sa/4.0/).

The ScanMagnify Python source code (`model.py`, `train.py`, `evaluate.py`, `dashboard.py`, `tests/`) is licensed separately under the **MIT License** (see repository [LICENSE](../LICENSE)).
