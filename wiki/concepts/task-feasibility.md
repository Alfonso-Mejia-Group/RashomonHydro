---
title: Task feasibility
description: Input availability per task (assimilation vs forecast); no assimilation
  Rashomon member is forecast-deployable because depth temperatures are not forecast.
created: '2026-10-06'
updated: '2026-10-06'
---

# Task feasibility

A model that is admissible for one task can be unrunnable for another because its inputs are not available at prediction time. `guntersville.availability` encodes, per input category and task (ASSIMILATION vs FORECAST, with lead time), whether a column is available; a feature set is feasible only if every column is, and `max_forecast_horizon` gives the longest lead it supports [[sources/04-rashomon-set-analysis]].

## Result for this study

Intersecting the assimilation [[concepts/rashomon-set]] with forecast feasibility (`07_task_feasibility.py`): **every Rashomon member uses depth-string temperatures, which no TVA system forecasts**, so the assimilation winner cannot be run forward. The script reports whether the best forecast-feasible candidate meets `MSE_ACCEPTANCE`; the stated conclusion is that on observed inputs alone the forecast task has no admissible model, and the gap must be closed by architecture (lead-aware models, bias correction, autoregression) rather than feature selection.

## Invariant
Rashomon membership must be computed per task, after filtering to feasible inputs — never inherited from the hindcast. See [[entities/rashomon-assimilation-sweep]]. The selection scripts apply the same rule upstream: `inventory.is_feasible_set(cols, task, 0.0)` removes infeasible feature sets before scoring, so they are not candidates rather than poor ones, and forecast use also restricts moving averages to right alignment [[concepts/model-recommendation-framework]] [[sources/05-model-recommendation-and-selection]].

Feasible inputs are necessary but not sufficient: the bench's original "forecast" candidates were valid-time models restricted to forecast-feasible columns yet trained and scored on **observed** forcing with no lead dimension, so their skill silently assumed perfect input forecasts. A forecast must be backtested over real issue times with real GFS forcing, so its error includes forcing error growing with lead — done by [[entities/forecast-backtest-bench]] [[sources/08-forecast-search-and-benchmark]].

