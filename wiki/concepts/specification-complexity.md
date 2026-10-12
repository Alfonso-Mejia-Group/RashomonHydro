---
title: Specification complexity
description: Count-based complexity (hyper + learned + engineered) under storage vs
  free conventions, regenerated from code to replace the hand-kept ModelComplexity.xlsx.
created: '2026-10-06'
updated: '2026-10-06'
---

# Specification complexity

A count-based complexity measure (hyperparameters + learned parameters + feature-dependent/engineered features) that reproduces the study's hand-maintained `Thesis/ModelComplexity.xlsx` taxonomy from fitted models, as a complement to **effective degrees of freedom** used for the [[concepts/rashomon-set]] Pareto front [[sources/04-rashomon-set-analysis]].

## Two counting conventions
| convention | meaning | PCR learned | SVR learned |
|---|---|---|---|
| `storage` | numbers persisted for deployment | k*p + k + 1 | nSV*p + 1 |
| `free` | quantities actually fit from data | k + 1 | nSV + 1 |

GPR-linear learns p, GLM p + 1 under both. Hyperparameters = resampling hyperparameters + family hyperparameters; feature-dependent = number of `_ma` engineered columns in the feature set (independent of the MA window value). The convention choice moves only the SVR and PCR learned counts, so those totals are the ones sensitive to it.

Workbook totals (`Thesis/ModelComplexity.xlsx` row 54), printed by the script for comparison: SVR 560-1630, SVR-GA 507-1609, SVR-SA 594-1804, glm 10, glm-GA 25, glm_SA 16, gausspr 8, pcr 11-32 [[sources/04-rashomon-set-analysis]].

## Implementation
`05_specification_complexity.py` refits representative models — feature sets `manual_selection` (MA 168 h, centred) and `final_temp` (MA 72 h, centred), trained before 2023-07-01, with gausspr `var=10`, glm, pcr `ncomp=max(2, p//2)` and SVR `C=0.01` — reports both conventions alongside `effective_dof`, and lists `cx.SPEC_DISCREPANCIES` against the workbook (so the hand table cannot drift silently); output `specification_complexity.csv`. `06_augment_sweep.py` derives the counts post hoc for every row of [[entities/rashomon-assimilation-sweep]] without refitting (adding `hyperparameters`, `learned_parameters`, `feature_dependent`, `spec_total`, `spec_total_free`), since they depend only on family, feature count, support-vector count, selected ncomp and engineered-feature count; it then prints the median specification burden by family within the Rashomon set (`loss <= MSE_ACCEPTANCE`) [[sources/04-rashomon-set-analysis]].

