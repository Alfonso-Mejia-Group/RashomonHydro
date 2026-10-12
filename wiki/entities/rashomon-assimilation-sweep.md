---
title: Rashomon assimilation sweep
description: 'Scripts 03-07: hindcast model-space enumeration (family x feature set
  x MA window x alignment), three-way split ending at the gage drift, sparsity robustness,
  outputs.'
created: '2026-10-06'
updated: '2026-10-06'
---

# Rashomon assimilation sweep

The hindcast (assimilation-task) model-space enumeration behind the [[concepts/rashomon-set]] analysis: `scripts/03_rashomon_assimilation.py` runs it, `04_rashomon_report.py` summarises it for the manuscript, `06_augment_sweep.py` adds [[concepts/specification-complexity]] post hoc, and `07_task_feasibility.py` intersects it with [[concepts/task-feasibility]] [[sources/04-rashomon-set-analysis]].

## Model space |F|
Product of 4 families (GPR-linear, GLM, SVR-linear, PCR) x 8 feature sets (`final_temp`, `final_res`, `final_met`, `final_temp_res`, `final_temp_met`, `final_res_met`, `final_temp_res_met`, `manual_selection`) x MA windows {24, 72, 168, 336 h} x MA alignment {center, right}. Each family carries a small hyperparameter grid — GPR `var` in {0.1, 1, 10}, SVR `C` in {0.01, 0.1, 1}, PCR `ncomp` at {p/4, p/2, 3p/4, p} of the feature count p, GLM none — collapsed to one model per cell by minimum MSE on the selection window (never on test) [[sources/04-rashomon-set-analysis]].

**Causality is a dimension of the space, not an assumption**: centred (look-ahead) and right-aligned (deployable) moving averages are both enumerated, so the "cost of causality" is reported as `right - center` min test RMSE per feature set (median across sets).

## Splits (extended record 2021-08 to 2025-01, UTC)

- train: before 2023-07-01; select: 2023-07-01 to 2024-02-01; test: 2024-02-01 to 2024-09-15.
- Test ends at **2024-09-15 because the target sensor steps by about -2.2 degC** there and never recovers (TW minus BFN_04_half sits at +0.16 degC for three years, then -2.04 degC; same step against a second independent depth sensor). Scoring against a known-wrong reference measures the reference, so the drifted period is treated as a detection result instead.
- Cells with fewer than 500 rows in any block are skipped.

## Robustness under sparsity

Each selected model is refit on the last 3, 6, 12, 24 months or all of train (skipped below 200 rows) and re-scored on test (`mse_3mo` .. `mse_allmo`). **robustness = MSE_all / MSE_3mo** (1.0 = no degradation from training on 3 months). Note the ratio direction: higher means less benefit from extra data, not necessarily better.

## Outputs
`rashomon_assimilation.csv` (one row per candidate: select MSE, test MSE/RMSE, robustness, `mse_*mo` sparsity curve, plus the complexity card from `complexity.describe` with `n_inputs_required` = distinct sensors), `rashomon_curve.csv`, `rashomon_pareto.csv`. The report (`04_rashomon_report.py`) additionally prints median test MSE by family for each training-window length and median robustness by family, the composition of R by family and alignment, and checks GP shrinkage — whether GPR-linear has fewer effective dof than OLS on identical features (`manual_selection`, ma168, center) [[sources/04-rashomon-set-analysis]].

