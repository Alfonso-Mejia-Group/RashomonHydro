---
title: Forecast backtest bench
description: Scripts 14 (architecture x training-window x cadence search) and 15 (learner
  x architecture scoring and export) that backtest true lead-resolved GFS forecasts.
aliases:
- 14_forecast_search
- 15_export_forecast_bench
created: '2026-10-06'
updated: '2026-10-06'
---

# Forecast backtest bench

Two scripts that evaluate *true* forecasts — backtested over real GFS issue times on the lead-resolved frame (one row per `analysis_time` x `lead_hour`, forcing `TA`/`TD`/`RW` plus the verifying observation, from `gfs.lead_resolved_frame()`) — rather than valid-time models fed observed forcing [[sources/08-forecast-search-and-benchmark]].

## 14_forecast_search.py — design-space search
Searches architecture x training window x refit cadence **jointly**, because they interact: a per-lead design (up to 384 models) starves each lead band and needs the longest window, while a single model can use a short window and track the season. Tuning the window first fixes the wrong end of that trade.
- Training windows are a ladder in **multiples of the forecast horizon** (`F.train_window_ladder`), since a window under a few horizons cannot hold enough complete forecast/verification pairs.
- Scored origins come from `F.operational_origins`: full warm-up behind, full horizon of truth ahead.
- Learner is a bare Ridge; output `outputs/forecast_search.csv` plus an architecture x window RMSE pivot.
- Reports the Rashomon-style question: RMSE bought by the extra models of the best design over the cheapest — to be checked against the [[concepts/moving-block-bootstrap]] interval before being called real.
- `--synthetic` builds a frame with forcing error growing with lead, to check wiring before the archive exists.
- **Result (2026-10-02):** 1536 h (4 horizons) was best for every architecture by a wide margin; adopted with refit every 12 h.

## 15_export_forecast_bench.py — scoring and export
Crosses every repository learner card with every architecture (`--learners all|linear|names`; `linear` = complexity class <= 2) and writes candidates to `dashboard/data/bench.json` (under `uses.forecast`, with a `forecast_windows` block recording the interim dates, training window, horizon and `skipped_pairs`) and traces to `forecast_series.json` (see [[entities/dashboard-data-export]]). Defaults: `--origins 120` per window, `--traces 6`, `--budget 240`. Crossing separates "which structure" from "which learner": the earlier Ridge-only comparison was confined to the worst family (on the archive ExtraTrees 1.26 degC vs Ridge 2.31 degC) [[sources/08-forecast-search-and-benchmark]].

**Metrics** reuse the simulation taxonomy against the same hour-of-year climatology reference (mean of target keyed on `dayofyear*24 + hour`, fitted on cycles before the select start, falling back to the overall mean), so skills are comparable. Skill is `clip(1 - MSE(pred) / MSE(ref), 0, 1)`.
- `level_skill` on all points; `tail_skill` on obs >= 90th percentile (needs >= 10 points).
- `shape_skill` = `clip(1 - e_model / e_ref, 0, 1)`, where per issued forecast (>= 8 leads) e = mean |argmax offset| / trajectory length + mean |peak magnitude error| / obs std — the lead-resolved analogue of the simulation side's rolling-window version.
- `drift_robustness` = `clip(last-month skill / first-month skill, 0, 1)` over origin months with >= 50 rows.
- Plus RMSE, bias, RMSE-by-lead and *measured* 95% band coverage (share of `|error| <= 1.96 sd`; GP latent posteriors ran ~20 degC wide against sub-degree RMSE, so nominal coverage is not assumed).
- `crps_skill` (no predictive distribution) is left undefined and scored neutral rather than fabricated; the backtest metrics likewise compute no Shapley `feature_attribution` (no single model in a 384-model design). The candidate row instead carries a card-level `feature_attribution` of 1.0 for exact-attribution learners, else 0.3, and `reproducibility` 1.0.

**Transparency** (`structural_transparency`) is a product of learner and architecture: exact/linear/opaque learner (1.0/0.35/0.15) x model count (1 -> 1.0, <=16 -> 0.5, more -> 0.25). Anchored/autoregressive architectures are tagged `anchored` with engineered `_anchor`/`_lead` inputs, others `blind`. Persistence enters as a learner-free baseline card (complexity class 0).

**Baselines exactly once:** `Persistence` and `DampedPersistence` (decaying toward the climatology reference) are emitted *before* the learner loop, each scored over the same windows and given `model_id`/`learner`/`family` = its own label, `hyperparam` "none", `structural_transparency` and `feature_attribution` 1.0, no inputs (`n_features` 0, `dependency_surface` 0), engineered `_anchor`, complexity class 0, and tags `forecast`/`anchored`/`baseline`. They have no learner, so emitting them per learner would put twelve identical baselines in the pool and flatter every pool-relative score [[sources/09-forecast-search-and-benchmark-cont-1]].

**Cost guard:** each learner is timed on two probe origins on both a direct (anchored single model) and a recursive (autoregressive) path (a failed probe counts as infinite cost); projected cost is `unit x origins x n_models^0.75` for direct, and recursive cost x `rounds x 2` for scheduled sampling. A single direct probe underestimated an ExtraTrees scheduled-sampling pair by over 10x (recursive cost is ~128 single-row predicts per origin, unrolled over the whole training window). Pairs over `--budget` (240 s) are skipped, printed with their projected minutes and fitted-object count, and listed in `skipped_pairs`.

**Outputs:** `forecast_series.json` is written compactly with `generated` (UTC stamp), `horizon_hours`, `windows` (the `forecast_windows` block) and `series` keyed by candidate index; the script then prompts a rebuild via `python dashboard/build.py` [[sources/09-forecast-search-and-benchmark-cont-1]].

**Launching:** both scripts run via detached PowerShell launchers (`scripts/run_fcsearch.ps1`: 24 origins, refit every 12 h, lead group 24; `scripts/run_fcbench.ps1`: 60 origins, 6 traces) using the anaconda3 python with `Start-Process -WindowStyle Hidden`, logging to `logs/fcsearch|fcbench.log`, `.err` and `.pid`, because harness-backgrounded python dies [[sources/09-forecast-search-and-benchmark-cont-1]].

## Interim partitions (caveat)
The bench's simulation split (2023-07-01 / 2024-02-01) lies beyond the archive's current end (2023-05-31), so this script uses interim select 2023-02-01 and test 2023-03-20, flagged `interim: true`. They sit after the Taildeck gage outage: the target reports nothing Jul–Oct 2022 and only 30% of June and 50% of November, while GFS has 112–124 cycles in each of those months — a gage gap, not an extraction gap, so it will not fill in. An earlier select at 2022-10-01 left the sliding training window empty and every backtest returned zero rows. **Forecast and simulation halves are not yet on the same partitions; no cross-comparison is valid until they are** ([[concepts/select-test-partitioning]]) [[sources/08-forecast-search-and-benchmark]].

## Pitfall fixed
Traces are assigned per window (`series[idx][win] = tr`), not `setdefault` — re-scoring otherwise kept stale traces, which looked like the exporter failing to write `sd`.
