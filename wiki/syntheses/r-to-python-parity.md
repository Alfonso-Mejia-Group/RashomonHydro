---
title: R-to-Python parity
description: 'How the Python port is verified against saved R outputs: preprocessing
  NA counts, untuned and tuned model metrics'
aliases:
- parity checks
created: '2026-10-06'
updated: '2026-10-06'
---

How the Python port of the Guntersville R thesis code is proven equivalent without an R install. Three scripts, each pinning a different layer against ground truth the R left behind. [[sources/03-r-to-python-parity-checks]]

## Ground truth available

| Layer | Script | Reference | Tolerance |
|---|---|---|---|
| Preprocessing | `check_preprocess_parity.py` | NA counts the R scripts embed as console-output comments | exact integer match |
| Untuned models (`gaussprLinear`, `glm`) | `check_model_parity.py` | `model_metrics.csv` saved by GuntersvilleReconstruction | 5e-6 absolute |
| Tuned models (`svmLinear`, `pcr`) | `02_check_tuned_parity.py` | `model_metrics.csv` + `model_hyperparameters.csv` | 5e-6 absolute, plus chosen C / nComp must match |

All model checks compare six metrics (train/test/full RMSE, train/test MAE, test ME) per feature set, built with the reconstruction's best moving-average window and `align="center"`.

## Why the layers are staged this way
- **NA counts pin the interpolation rules.** The embedded counts are checked under both precipitation caps (reconstruction 101.6 mm vs prediction 4 mm). Any change to a gap-fill rule moves a count, so this is a tight test despite being only integers. Expected values transcribed from the R comment blocks: [[sources/03-r-to-python-parity-checks]]
  - Met record after interpolation (GuntersvilleReconstruction.R lines 116-119 / GuntersvillePrediction.R 109-111): TA 877, TD 2509, PP 1654, RW 1328, US 1668, UD 1669.
  - Reservoir + met + tailwater inner merge, before `na.omit` (GuntersvillePrediction.R lines 117-120): PP 95, US 21, UD 21.
  - A third stage only prints the shape, columns and date range of the full `preprocess_all()` reconstruction frame (no expected values).
- **Untuned models are the clean end-to-end pipeline test.** With no tuning parameter, caret's timeslice resampling cannot influence the final fit, which is simply fit on the whole training block. A mismatch here is a data/feature bug, not a resampling bug.
- **Tuned models require reproducing caret's resampling**, because the resampling picks the hyperparameter the final model is refit with: about 1,644 timeslice resamples per feature set per grid point, using the reconstruction's best horizon and fixed-window setting. Matching the selected hyperparameter (R `svr_C` / `pcr_nComp` vs Python, via `np.isclose`) is checked separately from matching the metrics, so a wrong pick is distinguishable from a wrong fit.

Each model script reports PASS/FAIL per (model, feature set), lists any checks outside tolerance, and prints the overall max absolute difference. Only the tuned-model script persists its results, to `parity_tuned_models.csv` in the output directory.

