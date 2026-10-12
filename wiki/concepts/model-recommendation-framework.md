---
title: Model recommendation framework
description: Goal-directed search from target + inputs + operational goals to a ranked,
  explained pipeline; evolved from hard-constraint Criteria to weights-only three-axis
  taxonomy.
aliases:
- recommend
- auto_recommend
- taxonomy selection
created: '2026-10-06'
updated: '2026-10-06'
---

# Model recommendation framework

The goal-directed half of the thesis: the user names a **target, candidate inputs and operational goals**; transformation (moving-average window/alignment), feature subset, model family and hyperparameters are searched, and the answer is a ranked, explained pipeline rather than a single "best" model [[sources/05-model-recommendation-and-selection]]. It operationalises selection inside the [[concepts/rashomon-set]].

## Three generations (scripts 08-10)
| script | entry point | user supplies | can fail? |
|---|---|---|---|
| `08_recommend.py` | `framework.recommend` over a pre-built frame (MA 72 h, right-aligned) | `Criteria`: task, accuracy threshold, metric weights, optional hard `constraints` | yes |
| `09_auto_recommend.py` | `autosearch.auto_recommend` on the raw frame | same `Criteria`, plus forecast `lead_hours` | yes; reports what it softened, or raises `ValueError` |
| `10_taxonomy_select.py` | `taxonomy.score(candidates, Preferences)` | model use, output type (deterministic/probabilistic), axis weights | no |

`Criteria.weights` mix metrics such as `loss`, `missing_robustness`, `robustness`, `n_inputs_required`, `effective_dof`, `spec_total`, `features_for_90pct` (see [[concepts/specification-complexity]]); `accuracy_threshold` is `cfg.MSE_ACCEPTANCE` except in the infeasible case. Demonstrated personas show the same data yielding different answers [[sources/05-model-recommendation-and-selection]]:

- **08** (all three use task `ASSIMILATION`, `SearchSpace(sparsity_months=(3, 12, None))`):
  - operational forecast — loss 0.25, missing_robustness 0.25, robustness 0.20, n_inputs_required 0.15, effective_dof 0.15 ("a lost sensor must not stop it");
  - regulatory submission — hard constraint `interpretability_rank = 0`; effective_dof 0.30, spec_total 0.20, loss 0.20, features_for_90pct 0.15, n_inputs_required 0.15;
  - new site (months of record) — robustness 0.45, loss 0.25, effective_dof 0.20, n_inputs_required 0.10.
- **09** (`SearchSpace(ma_windows=(72, 336), sparsity_months=(3, None), gp_var=(1, 10), svr_c=(0.01, 0.1), pcr_fractions=(0.25, 0.5, 1.0))`):
  - A. operational forecast, task `FORECAST`, `lead_hours=120`, drives Delft3D — same weights as the 08 operational case;
  - B. assimilation gap-fill of a completed record — loss 0.45, effective_dof 0.20, missing_robustness 0.20, n_inputs_required 0.15;
  - C. deliberately infeasible — threshold 0.1 degC^2 with constraint `n_inputs_required <= 3`; weights loss 0.5, effective_dof 0.25, n_inputs_required 0.25.
- **10** enumerates MA window {72, 336} x alignment x feature set (each category plus `manual_selection`) x family/hyperparameters {GPR-linear var 1, 10; GLM; SVR-linear C 0.01, 0.1; PCR ncomp 2, 6}, scoring each with `scoring.score_candidate` (effective DOF from `complexity.effective_dof`, inputs counted as `complexity.distinct_sensors`). Per model use (simulation, forecast) it ranks under three presets: deterministic equal weights 1:1:1, deterministic accuracy-led 3:1:1, probabilistic governance-led 1:2:2 (accuracy : maintainability : interpretability).

Outputs: 08 writes `outputs/framework_candidates.csv` (operational case); 09 writes `tradeoffs_<case>.png`, `candidates_<case>.csv`, `pipeline.to_text()` and a `report.decision_trail`; 10 writes `selection_<use>_<label>.png/.csv`.

## Why weights replaced constraints

Script 09 deliberately requests 0.1 degC^2 with <=3 sensors to show hard constraints can over-specify the problem into infeasibility. The taxonomy design takes **weights only** across three axes (accuracy / maintainability / interpretability, equal metric weights within an axis by default), so every candidate stays visible and comparable; ranking agreement with the dashboard is gated by [[entities/ranking-parity-check]].

## Invariants
- Model use fixes the data path before scoring: forecast candidates use right-aligned MAs only (centred windows see the future) and feature sets failing [[concepts/task-feasibility]] (`inventory.is_feasible_set(cols, task, 0.0)`) are dropped, not scored poorly.
- Scripts 08 and 09 split train < 2023-07-01 <= select < 2024-02-01 <= test < 2024-09-15; script 10 has no separate selection period (train < 2024-02-01 <= test < 2024-09-15). The test end is the target-gage drift onset in every script [[sources/05-model-recommendation-and-selection]].
- Script 10's grid skips any MA configuration leaving fewer than 500 train or test rows.

