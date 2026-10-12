---
title: Dashboard data export
description: 'Scripts 11 and 13: fit/score every candidate into bench.json and export
  top-reachable prediction traces into series.json.'
created: '2026-10-06'
updated: '2026-10-06'
---

# Dashboard data export

Scripts `11_export_dashboard_data.py` and `13_export_series.py`, which precompute everything the interactive dashboard needs ([[sources/06-dashboard-and-series-exports]]). Part of the [[entities/scripts-driver-layer]].

## Split of work
Fitting and measuring the ten metrics is expensive and runs once in Python; normalising, weighting and re-ranking is arithmetic and runs in the browser. Browser ranking must agree with Python, which [[entities/ranking-parity-check]] gates.

## 11: candidate bench -> `dashboard/data/bench.json`
- Enumerates MA window (72, 336) x alignment (forecast: right only; simulation: right + centre, see [[concepts/task-feasibility]]) x feature set x 13 model/hyperparameter configs (GLM, Ridge, Lasso, PCR, GPR-linear, SVR-linear, RandomForest, HistGradientBoosting).
- Skips infeasible feature sets (availability inventory) and model cards infeasible for the train size; a partition under 500 rows skips the transformation.
- Each fit is scored twice: on select (metric names, what the dashboard ranks) and on test (`holdout_*`, read only after ranking). See [[concepts/select-test-partitioning]].
- Stores per-problem meta-features, flexibility ceiling, shortlist and rejection reasons ([[concepts/model-recommendation-framework]]), plus effective DoF and distinct-sensor count ([[concepts/specification-complexity]]).
- Output pool: 416 simulation + 26 forecast candidates.
- **One canonical output path**, read by `dashboard/build.py`. A second copy (`outputs/dashboard_data.json`) once kept pre-StandardScaler scores while the page showed post-fix ones, and nothing flagged it.

## 13: prediction traces -> `dashboard/data/series.json`
- Metrics say a model is good, not how it is wrong; traces show bias, lag, blown peaks or an unlearned season.
- Exports only candidates that can reach the top N (default 5) somewhere on the axis-weight simplex, sampled on a 10-step grid (66 weightings) for both deterministic and probabilistic output. Top-5 union: 55 of 416 simulation, 14 of 26 forecast.
- Imports script 11 via `importlib` rather than reimplementing it, so partitions and embargo cannot drift from the metrics run.
- Frames keyed by `ma|align` (they change which rows survive). Train keeps only hours with an observed target; select/holdout keep every hour whose predictors are present, so prediction lines run through gage outages while observed lines break. Default 3-hourly subsampling; times as integer epoch hours; NaN -> null.
- Attaches [[concepts/moving-block-bootstrap]] RMSE intervals and per-frame climatology MSE (climatology fit on train, MSE over scored hours of select and holdout).
- CLI flags (defaults): `--grid 10` simplex steps, `--top 5`, `--step 3` (keep every Nth sample; `--step 1` = full rate), `--round 2` decimal places for temperatures, `--draws 2000` bootstrap resamples.

### Refit fidelity invariants ([[sources/07-dashboard-and-series-exports-cont-1]])
- **Same estimator as the bench.** Hyperparameters are rebuilt from the bench's recorded string (`defaults` means no kwargs); a value is parsed as float only if it contains `.` or `e`, else int. Parsing everything as float turns RandomForest `max_depth=12` into `12.0`, which sklearn rejects. The model is refit on the frame's train rows only.
- **Interval on the full-rate residual.** The bootstrap runs on `pred - obs` at full rate before subsampling — subsampling is a display choice, the interval must describe the metric the bench reports.
- **GP band is latent, not predictive.** `predict_sd(include_noise=False)`: the `True` branch adds the GP's regularisation parameter as if it were observation noise (~700x the residual variance at v=10, sd ~20 degC on a 0.74 degC RMSE, 100% coverage). The latent band is what `scoring.py` feeds to CRPS, so plot and score describe the same quantity.
- **Measured 95% coverage** (`*_cover95`, |pred-obs| <= 1.959963985 sd, rounded to 4 dp) is stored so the band is never read as nominal — computed only over hours with an observation, since `NaN <= x` is False and would count every outage hour as a miss.
- **Trace entry schema.** Each entry carries `frame`, `model_id`, `family`, `feature_set`, `hyperparam`, `n_features`, then per part (`select`, `holdout`): `<part>_ci` (bootstrap interval), `<part>` (rounded, step-subsampled predictions) and, for models exposing `predict_sd`, `<part>_sd` and `<part>_cover95`. The payload is written as compact JSON; the script then prints size/trace/frame counts and reminds to rebuild with `python dashboard/build.py`.

### Detached launchers
`scripts/run_export.ps1` and `run_series.ps1` start scripts 11 / 13 with the anaconda `python.exe -u` via `Start-Process -WindowStyle Hidden -PassThru`, stdout/stderr redirected to `logs/export_threeway.log|.err` and `logs/series_export.log|.err`, and the PID written to `logs/export.pid` / `logs/series.pid`. Harness-backgrounded runs of these long scripts died silently after their first header (three times in a row; no traceback, no Windows event, 16 GB RAM free); a detached process with its own console survives — the same reason the [[entities/gfs-extraction-pipeline]] supervisor is launched that way.

