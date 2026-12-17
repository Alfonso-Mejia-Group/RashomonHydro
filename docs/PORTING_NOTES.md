# Porting notes: R -> Python

Findings from porting `GuntersvilleReconstruction.R`, `GuntersvillePrediction.R`
and `ReconstructionValidation.R`. Anything that changes a number, a figure, or a
claim in the manuscript is recorded here.

Verification status is against the **saved R outputs**, not a live R session (R is
not installed on this machine). The R scripts embed their own console output as
comments, and `outputs/*.csv` holds the published metrics, which together pin the
pipeline down tightly.

---

## 1. Parity achieved

| Check | Result |
|---|---|
| Met NA counts after interpolation (TA/TD/PP/RW/US/UD) | exact, all 6 |
| Merged reservoir+met+TW NA counts (PP/US/UD) | exact, all 3 |
| `manual_selection` predictor list (23 vars) | exact match to R's written output |
| `gaussprLinear` x 8 feature sets, 6 metrics each | **48/48** pass, max abs diff 4.8e-07 |
| `glm` x 8 feature sets, 6 metrics each | **48/48** pass, max abs diff 8.1e-07 |
| `pcr` x 8 feature sets, 6 metrics each | **48/48** pass, max abs diff 4.4e-07 |
| `pcr` selected `ncomp` | matches R in **8/8** sets (4, 11, 8, 16, 12, 18, 25, 15) |
| `svmLinear` x 8 feature sets, 6 metrics each | **30/48** pass; 5/8 sets exact |
| `svmLinear` selected `C` and support-vector count | matches R in 6/8 sets; `manual_selection` nSV = **580** in both |

**29 of the 32 model x feature-set combinations reproduce exactly**, including
every configuration the manuscript draws a conclusion from.

Reproduce with `scripts/check_preprocess_parity.py`,
`scripts/check_model_parity.py` and `scripts/02_check_tuned_parity.py`.

`gaussprLinear` and `glm` have no tuning parameters, so caret's timeslice
resampling does not affect the final fit -- they are exact end-to-end tests of
preprocessing, splitting, feature construction and the models. `svmLinear` and
`pcr` additionally require the ~1,644-resample rolling-origin loop, since the
resampling picks the value the final model is fit with.

### 1.1 The three `svmLinear` configurations that do not reproduce

| Feature set | R chose | Python chooses | Max metric diff |
|---|---|---|---|
| `final_temp` | C = 0.1 | C = 0.1 (same) | 1.9e-03 |
| `final_res` | C = 0.01 | C = 0.1 | 3.1e-01 |
| `final_res_met` | C = 0.01 | C = 0.1 | 9.5e-02 |

`final_temp` selects the same `C`; the residual ~1e-3 differences are
optimiser-tolerance noise between libsvm and kernlab's own SMO.

The other two select a different `C`, and **not** because the tuning surface is
flat -- the resample-mean RMSE prefers C = 0.1 by 6.6% and 7.9% respectively, well
outside the between-resample spread. The most likely explanation is that
kernlab's SVR fails or degrades at the larger `C` on these designs (both are
reservoir-heavy and ill-conditioned), so caret discarded that grid point. This
cannot be confirmed without an R install.

Practical impact is nil for the manuscript: both sets score test RMSE 4.8-7.5
degC, far outside the 1.5 degC acceptance threshold, and neither is used for any
reported result. `manual_selection` -- the selected feature set -- matches
exactly, down to an identical support-vector count.

`safs`/`gafs` (simulated annealing, genetic algorithm) are stochastic searches
with no seed alignment across languages and are not expected to reproduce
exactly; they are compared distributionally rather than point-for-point.

---

## 2. R semantics that required explicit handling

### 2.1 `zoo::rollapply(align="center")` labels even windows to the LEFT

For even `width`, zoo puts `(width-1) %/% 2` NAs at the front; pandas'
`rolling(center=True)` puts `width // 2`. They differ by exactly one position.
**Every moving-average window in the search grid is even** (24..336 step 24), so
using pandas directly shifts every engineered feature by one hour. Handled in
`rcompat.roll_mean`.

### 2.2 `zoo::na.approx` is positional and `maxgap` is a whole-gap test

Two divergences from `pandas.Series.interpolate`:

* zoo interpolates over index *position*. The source series have missing **rows**,
  not just missing values, so a time-based interpolation weights differently.
* `maxgap` fills a run of NAs only if the **entire** run is `<= maxgap`. pandas'
  `limit=` fills the first `limit` entries of an over-long run instead.

Handled in `rcompat.na_approx`. Getting either wrong breaks the NA-count parity
test immediately, which is how they were found.

### 2.3 `kernlab::gausspr` default noise variance is 1, not 0.001

Determined empirically: `var=1` reproduces the saved R metrics to all printed
digits on two independent feature sets; `var=0.001` collapses the linear-kernel
GP to ordinary least squares.

This is not a technicality. The regularisation is doing real work — on
`manual_selection`, test RMSE is **0.6199 at var=1 versus 0.6508 for OLS**. A
meaningful part of what the manuscript attributes to "GPR-Linear" is ridge
shrinkage, and that is worth saying explicitly given the paper's argument about
why the Bayesian formulation helps.

### 2.4 R's `lm` drops aliased columns; sklearn takes the minimum-norm solution

Preprocessing defines `QT = QG + QS`, so **every feature set containing the full
reservoir block is exactly rank-deficient**. R's pivoted QR (`dqrdc2`, tol 1e-7)
drops the dependent columns and reports `NA` coefficients; sklearn's `lstsq`
spreads weight across the collinear group. The metrics differ by up to
2.8e-2 RMSE. Implemented in `models.r_aliased_columns`.

Consequence for the manuscript: two of the 34 variables in
`final_temp_res_met` are exactly redundant and were silently dropped by R.
Reported feature counts should say so.

### 2.5 Each feature subset is split and moving-averaged independently

`Add_ma_features` only adds a `*_ma` column when its source column is present,
and only then does `na.omit` trim the window edges. So `final_temp` — which
contains none of TA/TD/RW/WHLA1_LS — keeps all 7,393 rows while the sets carrying
meteorology keep 7,226. Building every set from one pre-trimmed frame silently
changes the metrics.

### 2.6 The `full` frame is not `concat(train, test)`

`full` computes its moving averages over the whole series; `train` and `test`
compute theirs within their own block. The `*_full` metrics therefore use
slightly different features near the split boundary. Reproduced for parity.

---

## 3. Substantive issues for the manuscript

### 3.1 Train/serve skew on the moving averages — the significant one

Training uses `align='center'`: at each timestamp the 168 h MA consumes ~84 h of
**future** data. The forecast-trials code in `GuntersvilleExtraCode.R` uses
`align='right'`. The operational model is therefore fed a different feature from
the one it was trained on.

Defensible for the reconstruction (it is explicitly a smoother over a completed
record). Not defensible for the forecast model. `features.add_ma_features` takes
an `align` argument so both can be run and compared.

### 3.2 Selection and evaluation share the same test set

`ma`, `horizon`, `fixedWindow` **and** the feature set are all chosen by minimum
**test** MSE, and that same test set then reports performance. Reported test
metrics are optimistic by an unquantified amount. A three-way split or nested CV
would fix it.

### 3.3 The split is seasonal extrapolation, and this dominates the forecast results

`train_test_split` takes the **first 30%** for training and the **last 70%** for
testing (the R comment "70/30 split for test/train" means 70% test). With the
target spanning only 2021-07-31 to 2022-06-09, training is late summer through
autumn and testing runs into the following summer.

This is why met+reservoir-only models show train MSE ~0.21 against **test MSE
4.3-7.0**, while the hindcast — which has the BFN depth sensors carrying the
seasonal signal directly — reaches 0.61 degC RMSE. The gap is seasonal
extrapolation, not overfitting in the usual sense, and it is what the ARMA bias
correction in Section 3.2 is really compensating for.

Minor: `test <- df[no_row_train:no_row, ]` starts at `no_row_train`, so the last
training row is also the first test row. One row of overlap. Reproduced.

### 3.4 `PP > 4` in `GuntersvillePrediction.R` is a bug

`GuntersvilleReconstruction.R` uses `PP > NISTinchTOcm(4)*10` = 101.6 mm.
`GuntersvillePrediction.R` uses a bare `4`, which after the inch->mm conversion
nulls essentially all real precipitation.

It is a genuine regression, not a choice: the NA-count comments **inside
`GuntersvillePrediction.R` itself** record PP NA = 1654 and merged PP NA = 95,
and those reproduce only with the 101.6 mm rule. With `PP > 4` the counts are
2958 and 202. The comments were copied over from the reconstruction script and
the threshold line was changed by mistake.

Low impact in practice — PP is dropped from `manual_selection` — but the
prediction-script feature sets that retain PP are affected.

### 3.5 `BFN_04_seven > 94` never fires

The threshold is applied **after** the degF->degC conversion, so it tests for
94 degC. Presumably intended as 94 degF (34.4 degC). Reproduced as written;
changing it would alter the published reconstruction.

### 3.6 The prediction intervals are correct — an earlier concern, withdrawn

`variance_final <- variance_pre - model@scaling$y.scale$'scaled:center'` looks
like it subtracts a location from a spread, but kernlab's
`predict(type="sdeviation")` applies the full affine un-scaling
(`sd * scale + center`); subtracting the centre removes the spurious offset and
leaves `sd * scale`, the correct degC value.

Confirmed from the saved output: mean half-width 0.985 degC implies sigma ~0.492
degC, against a model full-RMSE of 0.538 degC. Consistent.

Two small refinements available: the R uses `z = 2` rather than 1.96, and the
interval covers the latent mean rather than a new observation.
`GaussprLinear.predict_interval` exposes both choices.

### 3.7 Paper/code discrepancies to reconcile

* The paper says stepwise selection used "the F-statistic and p-values to
  determine when predictor variables enter or leave". The code uses
  `caret::train(method="leapForward"/"leapBackward")`, i.e. `leaps::regsubsets`,
  which selects on **RSS**, not p-values.
* The paper's Table 1 lists "Water Temperature variables (18)" — 9 depth series
  at each of stations 4 and 14. The code keeps **10** (`DEPTH_TEMP_COLS`) and
  drops the other 10.
* The paper reports 505 model configurations from Algorithm 1; the loop as
  written is 2 x 2 x 9 x 14 = **504**.
* Section 2.3 says moving averages are "applied on the test and train sets
  independently ... to prevent data leakage". True across the split boundary, but
  it does not address the centred-window look-ahead within each block (3.1).

---

## 4. Data: the `Z:\BFN` GFS archive is extracting the wrong grid point

**The new GFS archive copied into `data/gfs_bfn/` is unusable as-is.**

Evidence:

| Test | Result |
|---|---|
| Diurnal peak, mean TA by UTC hour | GFS peaks **14:00 UTC**; observed peaks **21:00 UTC** (= 15:00 CST, correct for 87 W) |
| Dec 2022 Arctic outbreak, 2022-12-23 | observed **-16.2 degC**, archive says **+17.0 degC** |
| 4-year TA minimum | archive **-2.2 degC**; observed **-16.2 degC** |
| Annual mean dewpoint | archive **4.3 degC**; observed **11.4 degC** |
| July mean dewpoint | archive **6.0 degC**; observed **21.1 degC** |
| Lead-0 analysis vs station | r = 0.73, RMSE 6.3 degC (should be r > 0.95) |

A 14:00 UTC diurnal peak implies longitude ~0. Latitude is right (34.7 N). The
climate signature — annual mean 17.7 degC, July 29.5 degC, January 8.0 degC,
dewpoints 0-10 degC year-round, maximum 42.6 degC, minimum -2.2 degC — is a
semi-arid site in northern Algeria, not humid-subtropical northern Alabama.

**Root cause confirmed** in `RetrieveGFSForecastData.py`, `_select_point`
(was line 501):

```python
def _select_point(da, lat, lon):
    try:
        pt = da.sel(latitude=lat, longitude=lon, method="nearest")
    except Exception:
        pt = da.sel(latitude=lat, longitude=_lon_to_0360(lon), method="nearest")
    return pt.squeeze(drop=True)
```

The `_lon_to_0360` helper is correct, but it sits in an **unreachable** branch.
`method="nearest"` resolves through `pandas.Index.get_indexer`, which clamps an
out-of-range value to the closest coordinate and never raises:

```
nearest index for -87.1184 -> 0 = longitude 0.0   (silently clamped, no error)
```

So `-87.1184` resolved to longitude `0.0` on the GFS 0-360 grid, and the
`except` branch never ran. The `lat`/`lon` columns were written from the
*requested* `LAT`/`LON` constants rather than the selected cell, which is why
the metadata looked correct.

Both are fixed in the project copy of the script: the longitude is normalised up
front, a tolerance check raises if the selected cell is more than 0.2 deg from
the request, and the output records the grid cell actually used. **The copy on
`Z:\` is untouched.**

Note the trap: annual-mean TA agrees to 0.1 degC (17.7 vs 17.8) purely by
coincidence, so a bias check alone passes. The dewpoint and the cold-snap test
are what expose it.

**Re-extraction needs `lon = 272.8816` (or a library that normalises it).**
Latitude, cycle times, lead structure and file layout are all fine and can be
reused.

### 4.1 The original Delft-FEWS export is valid

`GuntersvillePrediction/GFSForecastData.zip.zip` holds 4 stored CSVs
(TA/TD/RW/UD, 2022-2023) in Delft-FEWS wide format. Spot-checked against
observations: values are in **degF** (53.65 degF = 12.0 degC against 14.2 degC
observed), and error grows with lead time as a real forecast should. This is the
usable GFS source until the archive is re-extracted, but it covers only 2022-2023
and carries only 4 variables.

### 4.2 Archive structure notes (for the re-extraction)

* Value column is named per-variable: `value_c` for t2m/d2m, `value_wm2` for dswrf.
* Lead resolution is **not constant**: 229 cycles are 3-hourly to 120 h (41
  steps), 5,614 are hourly (121 steps), and a handful are partial (19-40 steps).
  `dswrf` can be 3-hourly in a cycle where temperature is hourly, and being an
  interval flux has no lead-0 value. Downstream code must not assume a fixed step.
* One stray non-parquet file carried over: `t2m/2021/8/2021080106/19.0.1`.
* Coverage: 2020-12-31 18:00 CST to 2024-12-31 12:00 CST, 5,844 cycles.

---

## 5. Opportunity: about 3x more target data than the paper used

The manuscript states the target spans 2021-07-31 to 2022-06-09 (7,500 hourly
rows; 7,393 after the merge). `Validation/inputs/TW.csv` holds a further **18,087
rows through 2024**, and the existing validation run already scores NSE 0.99 for
both 2023 and 2024.

Retraining on the full record should materially help the forecast model, which is
the one hurt by seasonal extrapolation (3.3) — more than one annual cycle in
training would remove the extrapolation entirely.

---

## 6. Weather re-extraction (2026-09-17)

Both models are being pulled to `data/weather/<model>/BFN/<variable>/...` for
2021-01-01 to 2024-12-31 with the fixed `_select_point`.

* **gfs** -- forecasts, hourly leads 0-120 h (dswrf 3-hourly from f003).
* **gdas** -- the assimilated analysis, f000-f005 from each 6-hourly cycle so
  consecutive cycles tile the timeline hourly with no gaps or overlap. Leads of
  0-5 h are analysis-quality, not really forecasts.

Taking the historical record from GDAS rather than the BFN station puts both
sides of the study on the same model, grid and point, so the feature definitions
no longer change between training and operations. The station series remain the
independent check.

Verification of the fix, GFS cycle 2022-12-23 00Z against the station:

| | bias | RMSE | r |
|---|---|---|---|
| re-extracted | -0.70 | 2.24 | **0.937** |
| old archive | +16.60 | 18.38 | -0.392 |

over the full 121-hour forecast. The recorded grid cell is now 34.75 N, -87.00 W
-- the GFS 0.25 deg cell containing Browns Ferry.

### 6.1 Script changes

* `_select_point` -- normalise longitude up front; raise if the selected cell is
  more than 0.2 deg from the request (section 4).
* Output records the **actual grid cell**, not the requested coordinates.
* `--model {gfs,gdas}` with per-model variable specs and lead sets; the model is
  now part of the storage path so the two trees cannot collide.
* stdout/stderr forced to UTF-8. Herbie prints emoji in its status lines, and on
  a cp1252 Windows console the resulting `UnicodeEncodeError` propagated out of
  the xarray call and failed the attempt -- costing a wasted retry on the first
  run of every new date.
* `FXX_GDAS_FLUX` is a list, not a tuple: `FastHerbie` accepts only int/list/range.

### 6.2 DSWRF averaging windows -- a pre-existing inconsistency

NCEP's DSWRF is a time-average whose window **resets every 6 hours**, so within a
cycle `f003` is the mean over (0, 3] but `f006` is the mean over (0, 6], not
(3, 6]. Raw values therefore alternate 3-hour and 6-hour windows with lead time
and are not comparable across leads.

The original pipeline stored and used the raw values, so the `RW` series -- one
of the three meteorological inputs, and one the paper treats as a heat-budget
term -- mixes averaging windows. Because `RW` enters the models through a long
moving average the practical effect is modest, but it is a real inconsistency.

`guntersville.gfs.deaccumulate_flux` recovers the true 3-hour interval means via
`mean(3, 6] = 2 * mean(0, 6] - mean(0, 3]`, and records the window length per
row so nothing is silently fabricated. Raw values stay in the archive; the
correction is applied downstream where it is reviewable. Unit-tested against a
known radiation profile.

---

## 7. Units and time base (2026-09-17)

The analysis now runs in **UTC** and **SI** end to end. Both are opt-in, so the
parity path is untouched and still reproduces the R exactly:

```python
gdata.preprocess_all()                                   # parity: local time, R units
gdata.preprocess_all(tz="UTC", si=True, wind_vector=True) # analysis
gdata.preprocess_extended()                              # UTC + SI by default
```

Source files are in local time (America/Chicago, with DST), so parsing still
happens there and the conversion to UTC follows. That is lossless here: no
duplicated timestamps survive the round trip, and the single non-existent
spring-forward hour per year is dropped at parse time exactly as the R did.

`guntersville.units` holds the registry, and the manuscript's variable table is
generated from it rather than maintained by hand.

### 7.1 Reservoir storage was never in SI

The source is in **cfs-days** (cubic feet per second-day, a volume: 1 cfs-d =
86,400 ft^3). The R applied only the cfs -> m3/s factor, producing
`(m3/s)*day` -- a composite that is a volume only if multiplied by a day -- and
the variable table labels it `m3s`.

Checked against the physical system: the SI volume is a further factor of 86,400,
giving 9.01e8 m3 = **730,504 acre-ft**, against Guntersville's ~1.05 million
acre-ft at full pool. The magnitude confirms the interpretation.

A linear model is invariant to the rescaling, so **no accuracy result changes**.
What changes is the reported unit and any coefficient interpretation -- and
coefficient interpretation is the interpretability claim, so it matters here more
than it would elsewhere.

### 7.2 Wind direction is circular and was used linearly

`UD` is a bearing in degrees. As a linear predictor, 359 and 1 sit at opposite
ends of the range though they are one degree apart; **7.7% of observations lie
within 10 degrees of north**, so this is not a rare edge case.

`units.wind_components` converts (`US`, `UD`) to eastward/northward components in
m/s, which is simultaneously the SI-natural form, the physically meaningful one,
and free of the discontinuity. `units.direction_harmonics` gives the sin/cos
alternative where speed should stay a separate term.

`UD` is dropped from `manual_selection`, so the selected model is unaffected --
but the `*_met` feature sets that retain it are, and those are part of the model
space.

---

## 8. Evaluation design

### 8.1 Three-way temporal split

The original chose the moving-average window, the timeslice hyperparameters AND
the feature set by minimum TEST MSE, then reported that same test set (section
3.2). The extended record allows a clean separation:

| block | period | role |
|---|---|---|
| train  | 2021-08 to 2023-06 | fitting |
| select | 2023-07 to 2024-01 | hyperparameter and feature-set choice, ranking |
| test   | 2024-02 to 2025-01 | reported once, never used for any choice |

The test block is a **complete annual cycle** falling entirely after everything
used for fitting or selection.

**The third column was a design, not a fact, until December 2026.** An outside
review found that `guntersville/framework.py` and `scripts/03` named the select
block, used it for the hyperparameter, and then wrote the TEST MSE into the
`loss` column -- the one the Rashomon set, the Pareto front, the sparsity
curve and `apply_goals` all read. So the moving-average window, the feature
set, Rashomon membership and the final ranking were every one of them decided
on the block being reported. `scripts/10` had no select block at all, and
`autosearch.py` printed "test block never used for any choice" while doing it.

What is true now: `loss` holds the SELECT loss everywhere, the test block is
scored once into `holdout_mse`, and `tests/test_leakage.py` runs the same
search against two different test blocks and requires every column that
decides anything to come out bit-identical.

Measured on the 256-candidate assimilation sweep:

| | ranked on test (before) | ranked on select (after) |
|---|---|---|
| Rashomon set at MSE <= 1.5 | 160 / 256 | 166 / 256 |
| best by `loss` | `GPR-linear \| final_temp \| ma72 \| centre` | `SVR-linear \| final_temp_met \| ma72 \| right` |
| its **reported test RMSE** | **0.7251 degC** | **0.7803 degC** |
| `assimilation` goal picks | `GPR-linear \| final_temp \| ma72 \| centre` | `GPR-linear \| final_temp_met \| ma24 \| right` |
| `interpretable` goal picks | the same model | `GPR-linear \| final_temp \| ma336 \| centre` |
| `data_limited` goal picks | the same model | `GPR-linear \| final_temp \| ma336 \| centre` |

Three things worth reading off that table.

**The honest number is worse by 0.055 degC RMSE**, 7.5%. That is the cost of
honest selection -- the best candidate on the test block scores 0.7259 and the
one chosen without looking scores 0.7803 -- and it is precisely what ranking on
the test block was concealing. The winner's whole select-to-test rise is
+0.393, but most of that is the window: the median rise across all 256
candidates is +0.292, leaving +0.101 as the winner's curse. Attributing the
full +0.393 to selection would overstate it nearly fourfold, the same error
`11_export_dashboard_data.py` documents for the forecast bench.

**The three use cases now disagree.** Before, all three picked the same model,
because `loss` carries 25-70% of the weight in every standard goal and the
test-set argmin was far enough ahead on that one axis to dominate the others.
Goal-directed selection could not do its job while the accuracy axis was
measured on the block that chose the winner.

**The recommended transform became causal.** The old winner used a centred
moving average -- a look-ahead transform, legitimate for assimilation but not
deployable -- and the new one is right-aligned. The embargo itself moved
almost nothing: that same model scores 0.7251 un-embargoed and 0.7260
embargoed. The change is the ranking, not the gap.

Each partition's **trailing** edge is embargoed, by `ma/2` for a centred
window plus `INTERP_MAXGAP` for the bidirectional interpolation, sized by the
step-function measurement in `rashomon/transforms.py`. Leading edges are left
alone: looking back into the previous partition is what a deployed model does.

### 8.2 The resampling stride should match the issue cadence

`trainControl(method="timeslice", horizon=48, skip=0)` advances the origin one
hour at a time and scores 48 hours ahead. That does not describe how the forecast
is consumed: it is issued on the model cycle (every 6 h) and every lead out to
the full horizon drives Delft3D. A 1-hour stride over-represents origins that
never occur operationally, and a 48-hour horizon reports on a fraction of the
product.

`forecast.operational_origins` advances the origin by the issue interval and
`forecast.backtest` scores every lead of every issued forecast, so reported error
is the error a user would have experienced, resolved by lead. `refit_every`
models the fact that operational systems do not retrain every cycle.

This distinction matters much less for assimilation, where the model is fit once
over a completed record -- consistent with the expectation that the training
method is not the binding constraint on that side.

---

## 9. Rashomon framework

Built to the paper's stated aim: given data availability and a set of possibly
conflicting goals, construct the Rashomon set and then sample within it for a
model that fits the use case.

Following Rudin (2019) and Semenova, Rudin & Parr (2022),

    R(F, eps) = { f in F : L(f) <= L(f_hat) + eps }

with the **Rashomon ratio** `|R(F,eps)| / |F|`.

**The tolerance is anchored to the domain, not chosen statistically.** The study
already has a 1.5 degC MSE acceptance criterion, so the Rashomon set is "every
model that meets the requirement" -- an operationally meaningful object.

### 9.1 Complexity has to be measurable across architectures

Parameter counts do not compare a GP with an SVR with a PCR. **Effective degrees
of freedom** -- the trace of the hat matrix -- does:

| model | edf |
|---|---|
| OLS / GLM | `p + 1` |
| PCR, k components | `k + 1` |
| GP-linear, noise `v` | `sum_i lambda_i / (lambda_i + v)` over Gram eigenvalues |
| SVR-linear | no hat matrix; `p` reported as representational complexity, nSV separately |

This makes the parsimony claim quantitative: a GP-linear on 23 features is
*strictly simpler* than OLS on the same 23 features, and by a measurable amount,
because the shrinkage spends less than `p` degrees of freedom. That is the
manuscript's argument, now with a number attached.

`complexity.describe` also reports the axes a selection decision actually trades
off: features, **distinct physical sensors** required (engineered features fold
back onto their source -- `TA` and `TA_ma` are one thermometer), number of models
to maintain, and whether the model admits direct attribution.

### 9.2 Robustness under sparse data is measured, not asserted

Given the paper's data-limited framing, each candidate is retrained on shrinking
training windows (3, 6, 12, 24 months, all) and re-scored on the SELECT block.
It was the test block until December 2026, which made the ratio drawn from it
-- `robustness`, a weight in every standard goal -- one more way for the test
data to rank the models.
The learning curve is reported and reduced to a scalar. A model inside the
Rashomon set at full data but outside it at 6 months is not a safe choice for a
newly instrumented site.

### 9.3 Forecast architectures as points in the model space

Rather than fixing the 20-model per-leadtime design, the space includes:

| architecture | models to maintain |
|---|---|
| single model (+ post-hoc bias correction) | 1 |
| single model with lead time as an input | 1 |
| per-lead-band, 24 h | 5 (120 h) / 16 (384 h) |
| per-lead-band, 6 h -- the manuscript's design | 20 (120 h) / 64 (384 h) |
| per-lead, 1 h | 120 |
| autoregressive (recursive one-step) | 1 |

plus the two persistence baselines the TVA system uses today, which any proposal
must beat. Bias correction is kept as **post-processing** so the underlying
model's attribution survives -- folding it into the model would compromise the
interpretability claim.

Note the autoregressive option trades attribution away: its output is no longer a
direct function of the inputs at the valid time, which weakens exactly the
property the interpretability case rests on. That is a real entry in the
trade-off table, not a disqualification.

---

## 10. The Guntersville Taildeck gage drifts from ~2024-09-15

Found while building the honest holdout. **This is a result, not just a data
problem** -- the manuscript's stated motivation is that this gage "can suffer
from drift ... Drift and erroneous data can bias the downstream model results",
and the reconstruction model detects exactly that.

### Evidence, model-free

`TW` minus the nearest depth sensor (`BFN_04_half`), quarterly means:

| period | TW - BFN_04_half |
|---|---|
| 2021Q3 - 2024Q2 | between -0.43 and +0.72 degC, no trend |
| 2024Q3 | -0.67 |
| 2024Q4 | **-1.95** |
| 2025Q1 | **-2.08** |

Pre-2024-09-15 mean: **+0.16 degC** (n = 14,185).
Post: **-2.04 degC** (n = 2,786). Step magnitude **-2.20 degC**.

The same step appears against a second, independent sensor (`BFN_04_three`), so
it is the target series that moved, not the reference.

### Two distinct artifacts

Monthly model residuals through 2024 show these are separable:

| month | residual (degC) |
|---|---|
| 2024-01 | +0.01 |
| 2024-03 | -0.51 |
| 2024-05 | -0.75 |
| 2024-07 | **-1.28** |
| 2024-09 | +0.37 |
| 2024-10 | **+1.54** |
| 2024-12 | +1.83 |
| 2025-01 | +2.09 |

1. A **gradual drift** through the first half of 2024, residual walking from
   ~0 to -1.28 degC -- the slow decalibration the manuscript describes.
2. An **abrupt step** of about -2.2 degC around 2024-09-15 that does not recover,
   consistent with a sensor swap, re-seat or recalibration.

### Consequence for evaluation

Scoring against a reference known to be wrong measures the reference. With the
drifted period included, the best of 256 candidates reaches only MSE 1.52
(RMSE 1.23 degC) and **nothing meets the 1.5 degC^2 acceptance criterion**.
Splitting the test block at the step:

| window | n | bias | RMSE | MSE |
|---|---|---|---|---|
| pre-step (2024-02 to 2024-09-15) | 4,501 | -0.59 | 0.873 | **0.762** |
| post-step (2024-09-15 onward) | 2,625 | +1.60 | 1.680 | 2.823 |

The pre-step window passes the criterion comfortably. A constant offset over the
whole test block recovers almost nothing (3% of MSE), because the error is a
mid-block step rather than a bias.

The Rashomon evaluation window therefore ends at `TARGET_DRIFT_START =
2024-09-15`, and the drifted period is carried as a separate detection result.

### Worth making a headline

This is a concrete demonstration of the reconstruction model's operational
value, independent of its forecast accuracy: a model with a stable residual
against independent sensors flags target-sensor failure that raw QA/QC on the
series alone would not catch, because the drifted values remain physically
plausible. It also argues for the GP formulation specifically -- a calibrated
predictive interval turns "the residual looks large" into a testable statement.

---

## 11. Rashomon results, assimilation task

|F| = 256 candidates (4 families x 8 feature sets x 4 MA windows x 2 alignments).
Train 2021-08 to 2023-06, select 2023-07 to 2024-01, test 2024-02 to 2024-09-15
(stopping at the gage step, section 10), each partition's trailing edge
embargoed. **Everything below is ranked on select; test is read once,
afterwards.** The figures in this section were re-measured in December 2026
when that became true of the code as well as of the design -- see section 8.1
for what changed and by how much.

### 11.1 The Rashomon set is large

At the study's own acceptance criterion (MSE <= 1.5 degC^2):

    |R| = 166 / 256      Rashomon ratio = 0.648

Admission is on the SELECT loss. Deciding it on the test loss, as the sweep did
until December 2026 (section 8.1), gave 160 of 256 -- a set defined by the block
it was then reported on.

**Nearly two thirds of the enumerated space meets the operational requirement.**
That is the Semenova/Rudin signal that a simple, interpretable model is very
likely to exist in the set -- and here it does.

The composition is the striking part:

| split | composition of R |
|---|---|
| by family | SVR-linear 42, PCR 42, GPR-linear 41, GLM 41 |
| by MA alignment | right-aligned 86, centred 80 |
| by feature set | `final_temp` 32, `final_temp_met` 32, `final_temp_res` 32, `final_temp_res_met` 32, `manual_selection` 32, `final_res_met` 4, `final_met` 2, `final_res` 0 |

Near-balanced on the first two splits and all-or-nothing on the third.
**Model family and transform causality are not what determines admission -- the
feature set is.** Five feature sets have every one of their 32 candidates
admitted; `final_res` has none, and the two sets that carry meteorology
without the depth string scrape in with 4 and 2. The discriminator is whether the set carries the
depth-string water temperatures, and nothing else comes close. This is the
paper's thesis in one table: the choice among near-equally-accurate models is
free to be made on interpretability, robustness and operational cost.

### 11.2 Best, simplest, most robust

Chosen on select; the holdout column chose nothing.

| role | model | select RMSE | holdout RMSE | edf |
|---|---|---|---|---|
| most accurate | SVR-linear, `final_temp_met`, ma=72, right | **0.387** | 0.780 | n/a |
| simplest (edf) | PCR, `final_temp`, ma=336, centred | 0.493 | 0.807 | **3.0** |
| most robust | GLM, `final_temp`, ma=336, centred | 0.531 | 0.859 | 11.0 |

The most accurate member has no defined effective DoF -- SVR has no hat matrix
to take a trace of -- so the simplicity trade is quoted against the most
accurate member that does, PCR `final_temp_res_met` ma=336 right (edf 18.0,
select 0.395). **15.0 fewer effective parameters costs +0.097 degC RMSE on
select and +0.028 on the holdout.** Simplicity is nearly free, and the holdout
says so more strongly than select does.

**A result from the earlier run does not survive the correction.** It read: the
winning feature set is `final_temp`, the ten depth-string temperatures alone,
beating the manuscript's 23-variable expert selection 0.725 to 0.765 degC. Best
per feature set, now:

| feature set | select RMSE | holdout RMSE |
|---|---|---|
| `final_temp_met` | **0.387** | **0.780** |
| `manual_selection` | 0.397 | 0.8065 |
| `final_temp` | 0.493 | 0.8067 |

On select the expert selection beats `final_temp` by 0.096 degC, and on the
holdout the two are a dead heat to three decimals. The parsimony claim was an
artefact of ranking 256 candidates on the block that then scored them: the
depth temperatures are necessary -- section 11.1 -- but on their own they are
not the best available set. What remains true, and is the more defensible
version, is that **adding reservoir variables buys nothing**: the two leading
sets are temperature plus meteorology and the expert 23.

### 11.3 GP shrinkage, quantified

The parsimony claim, on identical features:

`manual_selection`, 23 features, ma=168, centred:

| family | edf | select RMSE | holdout RMSE |
|---|---|---|---|
| PCR (ncomp=11) | 12.0 | **0.427** | 0.799 |
| **GPR-linear (var=10)** | **16.9** | 0.430 | **0.775** |
| SVR-linear (C=0.01) | n/a | 0.429 | 0.783 |
| GLM (OLS) | 24.0 | 0.453 | 0.823 |

`final_temp`, 10 features, ma=72, centred:

| family | edf | select RMSE | holdout RMSE |
|---|---|---|---|
| PCR (ncomp=2) | **3.0** | **0.503** | 0.795 |
| **GPR-linear (var=10)** | 4.5 | 0.527 | **0.726** |
| SVR-linear (C=0.01) | n/a | 0.515 | 0.741 |
| GLM (OLS) | 11.0 | 0.534 | 0.850 |

**GPR-linear is simultaneously simpler and more accurate than OLS on the same
features** -- 4.5 effective parameters out of 11, better on select and 0.12 degC
better on the holdout. This is the manuscript's argument with a number attached,
and it is exactly the behaviour the Bayesian formulation is supposed to produce.

**But GPR is no longer the sweet spot once the ranking is honest.** On both
feature sets PCR is simpler AND better on select -- 3.0 edf at 0.503 against
4.5 at 0.527 on `final_temp`, 12.0 at 0.427 against 16.9 at 0.430 on
`manual_selection` -- so it dominates GPR on the two axes the selection
actually reads. GPR wins only on the holdout, which decides nothing. That
inversion was invisible while the ranking column WAS the holdout column, and
it is the clearest single illustration of what C6 cost: a Pareto argument
settled on the data it was supposed to be validated against.

Note the selected noise variance is **var = 10**, not kernlab's default of 1. On
an honest holdout, more shrinkage than the original used is better.

### 11.4 Causality is free

Right-aligned (deployable) minus centred (look-ahead) MA, best per feature set:

On SELECT, because "best achievable per alignment" is a minimum over
candidates, and taking it on the holdout is an argmax on the block that is
meant to decide nothing.

| feature set | centred | right | penalty degC |
|---|---|---|---|
| final_res_met | 2.0972 | 1.0762 | **-1.0211** |
| final_met | 2.1429 | 1.1324 | **-1.0104** |
| final_res | 4.3296 | 3.9694 | -0.3602 |
| final_temp_res_met | 0.4408 | 0.3955 | -0.0453 |
| manual_selection | 0.4249 | 0.3970 | -0.0279 |
| final_temp_met | 0.4098 | 0.3873 | -0.0225 |
| final_temp | 0.4927 | 0.5066 | +0.0140 |
| final_temp_res | 0.5054 | 0.5349 | +0.0295 |

Median penalty **-0.0366 degC** on select; the same statistic on the holdout is
-0.0038 degC. The earlier run reported -0.0078 degC, so the conclusion is
unchanged in direction -- it was never positive -- and is simply larger where it
is now measured.

**The centred moving average buys nothing.** On the temperature-bearing sets the
difference is a few hundredths of a degree and the sign goes both ways; on the
meteorology-only sets the causal transform is *better* by about 1 degC --
plausibly because a centred window smears frontal passages across the
transition. The train/serve skew documented in section 3.1 was therefore pure
downside: the operational model can use causal features at no accuracy cost, and
the manuscript can drop the look-ahead entirely.

### 11.5 Sparsity: which models survive a short record

Median SELECT MSE by training-window length. It was the test block until
December 2026, which made `robustness` -- the ratio drawn from this curve, and a
weight in every standard goal -- one more way for the holdout to rank the
models.

| family | 3 mo | 6 mo | 12 mo | 24 mo | all |
|---|---|---|---|---|---|
| SVR-linear | **0.608** | 0.412 | 0.410 | 0.271 | 0.271 |
| GPR-linear | **0.676** | 0.375 | 0.396 | 0.282 | 0.282 |
| PCR | 1.099 | 0.527 | 0.389 | 0.259 | 0.259 |
| GLM | 2.400 | 0.383 | 0.405 | 0.296 | 0.296 |

At 24 months every family converges. At **3 months the regularised models
(SVR, GPR) hold up roughly four times as well as unregularised OLS** -- 0.61 and
0.68 against 2.40. The gap is wider than the earlier run showed, not narrower.

This is the concrete answer to the data-limited framing: with years of record the
choice among families is immaterial, but at a newly instrumented site the
shrinkage is what keeps the model usable. A selection rule that looks only at
full-data accuracy would pick GLM as readily as GPR and be wrong for that use
case -- which is precisely why robustness belongs in the selection criteria
rather than the discussion.

---

## 12. ModelComplexity.xlsx, incorporated

The workbook is the study's own complexity accounting and was initially read but
not used -- an oversight, because it measures something effective degrees of
freedom cannot. Its three-way taxonomy is now implemented in
`complexity.specification_complexity` and regenerated from fitted models by
`scripts/05_specification_complexity.py`, so it cannot drift from the code.

| category | meaning |
|---|---|
| `hyperparameter` | set prior to training |
| `parameter` | learned during training and optimisation |
| `hyperparameter_feature_dependent` | set prior to training, but itself learned in an earlier step outside model fitting |

### 12.1 Why the third category matters

It is the one **edf misses entirely**. Choosing `ma=72` from a grid of four is a
real cost paid before the model is fit, and it appears nowhere in the hat matrix.
Counting it is what stops "optimise the transform first, then report a small
model" from looking free -- which is a live risk for this study, since
Algorithm 1 is exactly such a pre-fit search.

### 12.2 Regenerated totals

Two conventions, because they differ enough to matter. `storage` counts what must
be persisted to deploy; `free` counts what was actually fit from data.

`final_temp`, 10 features:

| model | hyper | learned (free) | feature-dep | total (free) | total (storage) | edf |
|---|---|---|---|---|---|---|
| **gausspr** | 5 | 10 | 0 | **15** | 15 | **4.5** |
| glm | 6 | 11 | 0 | 17 | 17 | 11.0 |
| pcr | 5 | 6 | 0 | 11 | 61 | 6.0 |
| SVR | 7 | 2195 | 0 | 2202 | 21948 | n/a |

`manual_selection`, 23 features:

| model | total (free) | total (storage) | edf |
|---|---|---|---|
| gausspr | 31 | 31 | 16.9 |
| glm | 33 | 33 | 24.0 |
| pcr | 20 | 273 | 12.0 |
| SVR | 1614 | 36880 | n/a |

**The workbook's central conclusion survives and is strengthened.** Its SVR range
(560-1630) matches the regenerated `free` count (1614) closely, confirming the
reading of its convention: `Total(parameter)` for SVR was the support-vector
count. SVR remains two to three orders of magnitude more expensive to specify
than any alternative, for no accuracy gain.

### 12.3 Corrections to the workbook

| model | workbook | correction |
|---|---|---|
| gausspr | `var = 0.001` | kernlab's default is **1**, proven empirically (var=1 reproduces the saved R metrics to all printed digits; var=0.001 collapses the GP to OLS). On the honest holdout **var=10** is selected. |
| gausspr | `Total(parameter) = 0` | A dot-product-kernel GP predicts through `p` linear weights, which must be stored. Counted as `p`. gausspr is no longer the single cheapest model on raw count (15 vs pcr's 11), but it still wins on edf and on accuracy. |
| glm / glm-GA / glm_SA | `Total(parameter) = True` | Spreadsheet artifact: a count coerced to `TRUE`. Should be fitted coefficients (kept columns + intercept). |
| SVR-GA / glm-GA | `model$iters = True`, `model$control$repeats = True` | Same coercion; these are counts, not flags. |
| pcr | `model$finalModel$ncomp = '?'` | Left unresolved. Recovered: ncomp is selected per feature set and reported per candidate. |

### 12.4 Specification burden earns its place on the axis

This section used to report that adding specification burden left the ranking
unchanged. Once the ranking moved off the test block (section 8.1) that stopped
being true, and the axis turned out to be doing real work.

| goal | winner | spec_total | feature_dependent | edf |
|---|---|---|---|---|
| unconstrained best by select loss | `SVR-linear \| final_temp_met \| ma72 \| right` | **29,518** | 3 | n/a |
| `interpretable` (weights spec_total) | `GPR-linear \| final_temp \| ma336 \| centre` | **15** | **0** | 4.5 |
| `data_limited` | the same GPR | 15 | 0 | 4.5 |
| `assimilation` | `GPR-linear \| final_temp_met \| ma24 \| right` | 27 | 3 | 13.3 |

Three orders of magnitude between the most accurate candidate and the one the
interpretability goal selects, for 0.13 degC RMSE on select. An SVR stores its
support vectors, so its specification burden scales with the training set and
edf cannot see it at all -- which is the argument for the axis, now with a
number that moves rather than one that does not.

The detail worth putting in the manuscript survives intact: the interpretable
winner's `feature_dependent` count is **0**. `final_temp` contains only the ten
depth-string temperatures, so it carries no moving-average columns and that
model required **no pre-fit transform decisions whatsoever**. It sidesteps
Algorithm 1 entirely.

That is a stronger parsimony result than the manuscript currently claims. The
transform search was worth running -- it is how the meteorology-bearing sets were
made competitive -- but the model the interpretability goal selects does not
need its output, and the search's cost therefore should not be charged to it.

---

## 13. Run-time data availability -- the missing stage

Added after auditing the framework against its stated design. It is the stage
that separates a model that scores well from a model that can be deployed, and
it is easy to skip because it never appears in a loss.

`guntersville.availability` declares, per input: which **tasks** it can serve,
its **latency** at issue time, the **horizon** over which a forecast of it
exists, and its **cadence**. Three properties that are routinely conflated.

### 13.1 What it caught

| task | depth temps | meteorology | reservoir |
|---|---|---|---|
| assimilation | 10 | 6 | 14 |
| forecast | **0** | **3** | 14 |

Applied to the Rashomon set:

    |F|                             = 256
    |R| at SELECT MSE <= 1.5        = 166   (ratio 0.648)
    |R| that is FORECAST-deployable =   0

**Every one of the 166 near-optimal models is undeployable as a forecast.** All
of them use the BFN depth-string temperatures, which correlate ~0.99 with the
target and are forecast by no TVA system. The selected assimilation model --
`SVR-linear | final_temp_met | ma72 | right` -- cannot be run forward a single
hour.

Nothing in accuracy, complexity, interpretability or robustness would have
revealed this. It is only visible once availability is declared, which is the
argument for making it a first-class stage rather than a modelling convention.

### 13.2 Feature-set feasibility

| feature set | assimilation | forecast | max lead | blocked by |
|---|---|---|---|---|
| final_res | yes | **yes** | 240 h | - |
| final_met | yes | no | - | PP, US, UD |
| final_res_met | yes | no | - | PP, US, UD |
| final_temp and all `*temp*` sets | yes | no | - | depth strings |

Two different causes, and only one is fundamental:

* The depth-string sets are blocked by **physics and instrumentation** -- nobody
  forecasts in-plant water temperature. Not fixable.
* `final_met` and `final_res_met` are blocked **only by PP, US and UD**, and
  solely because those three are not in the current GFS extraction. GFS carries
  all of them. This is a pipeline limitation, not a data limitation.

### 13.3 Two actionable consequences

**1. Adding PP, US and UD to the extraction unlocks the only near-admissible
forecast feature sets.** With causal transforms:

| feature set | select RMSE | select MSE | holdout RMSE | holdout MSE |
|---|---|---|---|---|
| `final_res_met` | 1.076 | **1.16** | 1.660 | 2.76 |
| `final_met` | 1.132 | **1.28** | 1.487 | 2.21 |
| `final_res` (the only feasible one today) | 3.969 | 15.76 | 3.944 | 15.55 |

Both clear the 1.5 degC^2 criterion on select -- which is why the two of them
contribute the only six non-depth-string members of the Rashomon set in section
11.1 -- and both miss it on the holdout, at 2.76 and 2.21. The earlier run,
which ranked on the holdout, reported them as missing by MSE ~2.4 and ~2.0 and
could not show the select/holdout split at all. The honest reading is that they
sit **on the threshold**: admissible where they are judged, inadmissible where
they are reported, and either way an order of magnitude better than the only
currently-feasible option.

**2. The availability layer should GENERATE feature sets, not merely filter
them.** Dropping the three unavailable columns from `final_met` leaves
TA/TD/RW plus their moving averages -- six predictors, fully forecastable, and a
set that was never enumerated because the feature sets were defined by category
rather than by availability. That is the next structural change: derive the
model space from the inventory instead of hard-coding it.

### 13.4 The honest starting point for the forecast half

On observed inputs alone, **the forecast task has no admissible model**. The
best forecast-feasible candidate -- `SVR-linear | final_res | ma336 | right` --
misses the acceptance criterion by an order of magnitude, at select MSE 15.76
against a requirement of 1.5.

That is not a failure of the search; it is the finding. It means the forecast gap
must be closed by **architecture** -- lead-aware models, bias correction,
autoregression, state initialisation -- rather than by feature selection, which
is precisely what the manuscript's Section 3.2 does with its ARMA correction and
per-leadtime models. The framework now says so before the experiments are run,
rather than after.

---

## 14. Uncertainty as a selection axis

Previously the GP produced intervals and nothing scored them, which let
"produces uncertainty" count as an unearned point in a model's favour. An
over-confident interval is worse than none, because it invites decisions the
model cannot support.

`metrics` now provides PICP (coverage), mean interval width, the **Winkler
interval score** and **Gaussian CRPS**. The last two are proper -- they cannot be
gamed by widening or narrowing alone:

| case | PICP | width | Winkler | CRPS |
|---|---|---|---|---|
| calibrated 95% | 0.952 | 3.92 | **4.67** | **0.562** |
| over-confident | 0.376 | 1.00 | 16.72 | 0.680 |
| over-wide | 1.000 | 10.00 | 10.00 | 1.032 |

PICP alone would rank the over-wide interval best. Winkler and CRPS both
correctly place the calibrated one first.

`uncertainty_report` returns NaNs rather than omitting keys for deterministic
models, so probabilistic and point candidates stay comparable in one table.

---

## 15. The recommendation framework

Assembled from the pieces built in sections 9-14 into a single entry point. The
user names an output, offers whatever inputs might explain it, and states what
matters operationally. Transformation, feature subset, model family and
hyperparameters are all searched.

    from guntersville.autosearch import auto_recommend
    from guntersville.framework import Criteria, SearchSpace

    rec = auto_recommend(frame, target="TW",
                         select_start=..., test_start=..., test_end=...,
                         criteria=Criteria(task="forecast", lead_hours=120,
                                           accuracy_threshold=1.5,
                                           weights={...}),
                         inventory=bfn_inventory())
    print(rec.explain())            # the recommendation and why
    print(rec.pipeline.to_text())   # an implementable specification
    print(decision_trail(rec))      # every decision, and anything relaxed
    tradeoff_figure(rec, path=...)  # four-panel trade-off visual

### 15.1 Stages

| stage | module |
|---|---|
| transformations (incl. whether look-ahead is permitted, by task) | `autosearch.candidate_transformations` |
| feature subsets (categories, pairs, greedy forward/backward search) | `autosearch.build_feature_sets` |
| run-time availability constraint | `availability.DataInventory` |
| model space (families x hyperparameters) | `framework._model_grid` |
| evaluation (fit / select / score once) | `framework.evaluate_candidates` |
| complexity: statistical and specification | `complexity` |
| interpretability: exact Shapley | `interpret` |
| robustness: sparse record and lost inputs | `framework` |
| uncertainty calibration | `metrics.uncertainty_report` |
| Rashomon set and goal-directed selection | `rashomon` |
| relaxation when infeasible | `autosearch.auto_recommend` |

The inventory is **supplied at run time**, not defined in the library. A
different site hands the framework a different inventory and gets a different
model space out, with no code change. `bfn_inventory()` is one worked instance.

### 15.2 Infeasibility is reported, not hidden

If nothing meets the stated requirement, the accuracy threshold is relaxed to a
tolerance around the best achievable loss, then hard constraints are dropped one
at a time, and every softening is recorded on the result.

Exercised for real on the forecast case, which is genuinely infeasible here:

    ! accuracy_threshold: requested 1.5
        no candidate reached loss <= 1.5; best achievable is 2.1220
        (RMSE 1.457). Reported against a 10% tolerance around that instead.

with the Rashomon ratio collapsing to 0.03 and the framework stating plainly
that "accuracy is binding; there is little freedom to trade it for simplicity".
That is the correct answer: on observed inputs alone the 5-day forecast cannot
meet the acceptance criterion, and the gap has to be closed by architecture --
lead-aware models, bias correction, state initialisation -- rather than by
feature selection.

### 15.3 A bug this exposed, and a guard against it recurring

The first run of the criteria-based selection recommended a model retaining
**14%** of its accuracy under a lost input over one retaining **94%**, on
criteria that weighted exactly that axis at 25%.

Cause: `missing_robustness` was absent from `rashomon.AXES`, and the lookup
defaulted to smaller-is-better, inverting the axis.

Fixed, and `apply_goals` now **raises** on any scored column without a declared
direction rather than guessing. `TARGETED_AXES` was added for quantities scored
by distance from a target rather than by an extreme -- PICP, where both over-
and under-coverage are failures.

### 15.4 Diagnostics the framework surfaced about this dataset

* The recommended forecast model **improves** when trained on 3 months rather
  than the full record (retains 177% of its accuracy). The 2021-22 portion is
  actively unhelpful for predicting 2024 -- consistent with the gage drift in
  section 10 and worth investigating before the record is extended further.
* SVR's specification burden for that model is **42,191 values** (support
  vectors x features). It was still selected because the operational criteria
  did not weight specification burden. Including it changes the answer, which is
  the point of making the axis explicit.

---

## 16. Model repository and data-driven shortlisting

The user should not have to name the model classes. `guntersville.repository`
holds a capability-tagged repository, measures meta-features of the supplied
data, and shortlists a diverse feasible subset for the downstream search.

**Lineage.** This is what `caret::maxDissim` over caret's 238-model tag matrix
does, and it is what the original study used before overriding the result by
hand ("All but SVM performed very poorly in proof-of-concept toy runs"). The
same construction underlies portfolio selection in auto-sklearn, FLAML and
AutoGluon, and it is Rice's (1976) algorithm-selection problem.

### 16.1 Three stages

1. **Filter** on capability (does it emit a distribution? can it serve a
   prediction with an input missing?) and on whether the data can support the
   class at all (`min_rows_per_feature`).
2. **Prune** the flexible classes when a properly-tuned simple model already
   reaches the achievable ceiling -- the Rashomon step, decided on evidence.
3. **Diversify** by maximum dissimilarity over tag sets, seeded with the
   simplest feasible class so a parsimonious reference is always present.

Every exclusion carries a reason, so the user sees what was considered.

### 16.2 The flexibility-ceiling probe, and two ways it can lie

Semenova, Rudin & Parr argue that a large Rashomon set makes a simple
near-optimal model likely -- but that cannot be checked without knowing what
accuracy is achievable. So a deliberately flexible model (gradient boosting) is
fit to estimate the ceiling, and the simple class is judged against it.

**The probe is only as good as its simple reference, and getting that wrong
inverts the conclusion.** Two failures, both found here:

| simple reference | test RMSE | implied verdict |
|---|---|---|
| unregularised OLS | 0.954 | "+79% penalty -- flexible models needed" |
| RidgeCV, unscaled | 0.939 | "+73% penalty -- flexible models needed" |
| RidgeCV, standardised | 0.938 | "+73% penalty -- flexible models needed" |
| **ridge tuned on a temporal holdout** | **0.718** | **"+1.7% -- a simple class suffices"** |

(flexible ceiling: 0.712)

The second failure is the interesting one. `RidgeCV` uses generalised
cross-validation, which assumes exchangeable observations. With lag-1
autocorrelation of **0.9999**, random CV folds are near-duplicates of the
training rows, so shrinkage appears unnecessary and the reference is left badly
under-regularised: CV picks alpha ~ 0.1, while a temporal holdout picks a noise
variance around 10-100.

**Ordinary cross-validation systematically under-regularises autocorrelated
series.** It is worth a sentence in the manuscript: it is the mechanism by which
a study can conclude that flexible models are required when they are not.

### 16.3 The answer differs by problem, which is the point

| feature set | best simple | flexible ceiling | penalty | shortlist outcome |
|---|---|---|---|---|
| `final_temp` (depth sensors, assimilation) | 0.718 | 0.712 | **+1.7%** | trees and MLP dropped on evidence |
| `final_met` (meteorology, forecast path) | 2.824 | 2.478 | **+30.0%** | ExtraTrees and MLP retained |

The assimilation problem is essentially linear; the forecast problem is not.
That is a substantive finding, and it is produced by the framework rather than
assumed by the modeller -- which is the difference between the parsimony claim
being an argument and being a measurement.

### 16.4 What adding flexible classes costs

The linear families admit **exact** Shapley attribution in closed form; trees
and networks need sampling-based approximations that are expensive and sensitive
to the background distribution. Admitting them to the shortlist is therefore a
real entry in the interpretability column, not a free option -- which is exactly
the trade-off the three-category scoring is built to surface.

## 17. Holdout integrity and the leakage audit (2026-09-22)

Prompted by a direct question -- are the statistics behind the three categories
measured on held-out data? The answer for the metrics themselves was yes. The
answer one level up was no, and that is the more consequential finding.

### 17.1 The ten metrics are measured on holdout

Traced through `scoring.score_candidate`:

| metric | category | measured on |
| --- | --- | --- |
| `level_skill` | accuracy | held-out window |
| `shape_skill` | accuracy | held-out window |
| `tail_skill` | accuracy | upper decile of the held-out window |
| `crps_skill` | accuracy | held-out window |
| `drift_robustness` | maintainability | fit on train, scored month-by-month across the held-out window |
| `input_loss_robustness` | maintainability | held-out window |
| `dependency_surface` | maintainability | structural -- a count of feeds |
| `feature_attribution` | interpretability | Shapley *at* held-out points, background distribution from train |
| `structural_transparency` | interpretability | structural -- family and effective DoF from the train fit |
| `reproducibility` | interpretability | structural -- constant per family |

Two things that could have gone wrong and had not:

- The climatology baseline is built from the **training** partition and applied
  to the held-out one. Fitted on the evaluation window it would have made every
  skill score self-referential.
- The centred moving average never touches the target.
  `MA_SOURCE_COLS = ["TA", "TD", "RW", "WHLA1_LS"]`; `TW` is not among them.

### 17.2 The select partition was named and then discarded

`SELECT_START` marked a boundary and was used only as the *train* end -- and
exported under the label `train_end`. Nothing was built from the window it
opened:

    train  < 2023-07-01            :  12005
    GAP    2023-07-01..2024-02-01  :   5147   <- unused
    test   2024-02-01..2024-09-15  :   4501

Seven months, ~5,100 rows, thrown away -- more than the test set itself. All 416
candidates were then ranked on the test set, and the winner chosen by its test
score. Each metric was honest; the winner's headline number was not, because
selection had consumed the holdout. Choosing the best of 416 and reporting that
same maximum is selection bias, and its size was unknown because nothing
measured it.

The ceiling probe compounded this. `flexibility_ceiling(tr, ..., te, ...)`
was computed on the test set and fed `repo.shortlist`, so test data was
deciding which model classes were even considered -- step 5 of Algorithm 2.

### 17.3 Boundary leakage through the centred moving average

Measured rather than assumed, with a step-function marker series: the number of
rows before a partition boundary that carry post-boundary values.

    ma= 72 align=right    0 rows      (causal -- reaches backwards only)
    ma= 72 align=center  36 rows      (= ma/2)
    ma=336 align=right    0 rows
    ma=336 align=center 168 rows      (= ma/2)

So without an embargo the last week of the select partition contained test
observations, and selection would have been reading the data it is held out
from. Note this is *not* an argument against centred windows: for assimilation,
future data genuinely is available, and that is why `align="center"` is offered
for simulation and withheld from forecast. The problem is evaluation
book-keeping, not the transformation.

`embargo_hours()` trims the **trailing** edge of each partition by
`ma/2 + INTERP_MAXGAP`. Only the trailing edge: rows near the *start* of a
partition look backwards into the previous one, which is past data and
legitimate at deployment. `INTERP_MAXGAP` is included because `na_approx`
interpolates inputs across gaps of up to 12 hours and linear interpolation is
bidirectional, so a pre-boundary gap can be filled from a post-boundary reading.

Cost of the embargo, at most 180 rows:

    ma= 72 right   embargo= 12h   train 11993   select 5135   test 4501
    ma= 72 center  embargo= 48h   train 11993   select 5099   test 4501
    ma=336 right   embargo= 12h   train 11729   select 5135   test 4501
    ma=336 center  embargo=180h   train 11729   select 4967   test 4501

### 17.4 Vectors checked and found clean

- **Target interpolation.** `TW` is not in `DEPTH_TEMP_INTERP_COLS`. No
  synthetic target values exist anywhere in the record.
- **Feature sets.** None of the eight contains the target or anything derived
  from it.
- **Scaling.** `StandardScaler` sits inside `make_pipeline`, so it is fit during
  `.fit(train)` and carries training statistics only.
- **Global statistics in preprocessing.** None. Every cleaning threshold is a
  constant (`RW_MAX`, `PP_MAX_MM_RECON`), not a quantile or z-score computed
  over the full series.
- **Effective DoF** is computed on the training partition.
- **The ceiling's own tuning** splits `X_train` 75/25 *temporally* to choose the
  GP variance -- it does not tune on the evaluation window.

### 17.5 What changed

`build_candidates` now builds three ordered, disjoint, embargoed partitions.
Models fit on train; the ceiling, the shortlist and the ranking all run on
select; test is read once, afterwards. Every candidate carries its select
metrics under the original names -- so the dashboard and the parity harness are
unaffected -- and its test metrics under `holdout_*`.

`report_selection_bias()` prints, per use: the winner chosen on select, its
select score against its holdout score (the optimism that ranking on test would
have concealed), and the best holdout score available (the cost of selecting
honestly).

### 17.6 Results of the three-way split

Re-ran `11_export_dashboard_data.py` under the new partitions (2,669 s).
`report_selection_bias`, ranking on `level_skill` alone:

| use | winner chosen on select | select | holdout | optimism |
| --- | --- | --- | --- | --- |
| simulation | Ridge / manual_selection / ma336 / right | 0.9954 | 0.9737 | **+0.0217** |
| forecast | RandomForest / final_res / ma336 / right | 0.5713 | 0.4761 | **+0.0952** |

Best achievable on holdout was 0.9843 (simulation), so selecting honestly cost
0.0106 of level skill -- the price of a number that means what it says. For
forecast, select happened to choose the holdout-best model outright.

Across the whole pool, median select -> holdout:

    simulation             select  holdout   median drop   worst
      level_skill           0.988    0.972        +0.016  +0.241
      shape_skill           0.690    0.479        +0.181  +0.431
      tail_skill            0.998    0.990        +0.005  +0.131
      drift_robustness      0.981    1.000        -0.019  -0.006

Two things stand out.

**Shape skill barely generalises.** Level skill loses 0.016 at the median;
shape skill loses 0.181, and up to 0.431. Peak timing and magnitude -- what
scheduling decisions actually bind on -- transfer far worse across windows than
overall closeness does. A design that reports only level skill would never show
this.

**The top of the ranking is not stable, and not randomly so.** Spearman rho
between the two windows is 0.804, but the top-10 sets share *no* members. The
reason is systematic, not noise:

- top-10 on select: every one `right`-aligned, total spread 0.00073
- top-10 on holdout: every one `center`-aligned, mostly HistGradientBoosting
- the holdout-best model ranks 208 of 416 on select
- the select-best model ranks 157 of 416 on holdout

Select runs Jul 2023 - Feb 2024 and holdout Feb 2024 - Sep 2024, so the two
windows are different thermal regimes. Causal windows win in one, centred
windows in the other. Under the old single-split design the conclusion would
have been whichever the test window happened to favour, stated with no
indication that it was a coin toss.

That 0.00073 spread across the top ten is the Rashomon argument in one number:
several hundred pipelines are indistinguishable on accuracy, so accuracy cannot
be what selects among them. Maintainability and interpretability are not
tie-breakers here -- they are the whole decision.

## 18. Timeseries training methodology, audited (2026-09-23)

### 18.1 What is correct

- **Splits are temporal and embargoed.** `tr`/`se`/`te` are ordered and
  disjoint, with the trailing edge of each trimmed by `ma/2 + INTERP_MAXGAP`
  (section 17.3). Nothing is shuffled anywhere in the pipeline.
- **No hidden i.i.d. cross-validation.** No `RidgeCV`, `LassoCV`,
  `ElasticNetCV`, `GridSearchCV`, `cross_val_*` or `KFold` appears in the
  repository or the model classes. The one mention of `RidgeCV` is the comment
  in `flexibility_ceiling` explaining why it is *not* used.
- **The ceiling's own tuning is temporal**: `X_train` split 75/25 in time order,
  never on the evaluation window.
- **Scaling is inside the pipeline**, so `StandardScaler` sees only training
  rows.
- **Look-ahead is task-gated.** `aligns = ("right",)` for forecast and
  `("right", "center")` for simulation, so a centred (non-causal) moving average
  can never enter a forecast candidate.
- **The climatology baseline is built from `tr`**, not from the window being
  scored.
- **No target leakage**: `TW` is in no feature set, is never interpolated, and
  is not among `MA_SOURCE_COLS`.

### 18.2 Gaps

**Rolling-origin resampling exists but the bench does not use it.**
`rcompat.create_time_slices` reproduces caret's `trainControl(method="timeslice")`
and `tune.py` is built on it, but the only callers are
`scripts/02_check_tuned_parity.py` and `check_model_parity.py` -- parity
harnesses. `11_export_dashboard_data.py` does a single fit on one contiguous
training block with hyperparameters enumerated as separate candidates. That is
temporally valid, but it is a single-origin hold-out, not the resampling
Algorithm 1 in the manuscript describes, and it gives no estimate of how the
choice varies with the origin.

**Forecast candidates are trained and scored on OBSERVED inputs.** There is no
GFS column anywhere in the feature frame -- `final_res`, `final_met` and the
rest come from the observed gage and met record. `FORECAST` restricts *which
inputs could in principle be forecast* (18 of 31 qualify), not what the model is
actually fed. So reported forecast skill assumes the input forecasts are
perfect, and is an upper bound. Closing this needs the GFS archive and training
against forecast inputs at each lead -- which is the bias-correction framing the
project set out to test.

**Feasibility is evaluated at zero lead.** The call is
`is_feasible_set(cols, task, 0.0)`, so every input with any forecast horizon
passes. `final_res` is feasible to 240 h (the Riverware horizon) and infeasible
at 336 h and beyond, but no candidate is ever built at a lead where that binds.

**Serial correlation is ignored when reading the metrics.** Residual lag-1
autocorrelation on the held-out window:

    GLM          acf1 = 0.9488   n = 4501   n_eff ~ 118
    GPR-linear   acf1 = 0.9731   n = 4501   n_eff ~  61

The effective sample size is 40 to 75 times smaller than the row count. This
does not bias the point predictions, but it means every metric's sampling
uncertainty is roughly sqrt(4501/61) ~ 8.6x wider than an i.i.d. reading of
n = 4501 would suggest, and it makes the GP's predictive variance -- and hence
PICP, CRPS and the Winkler score -- over-confident.

### 18.3 What that costs, measured

Moving-block bootstrap on the held-out window, 2000 resamples, block length set
from each series' own decorrelation time:

    #1 GPR-linear final_temp   RMSE 0.744   95% CI [0.621, 0.883]
    #2 GPR-linear final_temp   RMSE 0.738   95% CI [0.632, 0.850]
    #3 GPR-linear final_temp   RMSE 0.732   95% CI [0.610, 0.862]
    #4 GPR-linear final_temp   RMSE 0.728   95% CI [0.621, 0.844]
    #5 GPR-linear final_temp   RMSE 0.730   95% CI [0.609, 0.860]

The intervals are about +/-0.12 wide while the whole top five spans 0.016. The
paired comparison is sharper, because the shared observations cancel:

    #1 vs #2   [-0.0186, +0.0402]   not distinguishable
    #1 vs #3   [+0.0110, +0.0265]   DISTINGUISHABLE
    #1 vs #4   [-0.0069, +0.0567]   not distinguishable
    #1 vs #5   [+0.0133, +0.0316]   DISTINGUISHABLE

Note the direction: the top-ranked candidate has a *higher* RMSE than #3, #4 and
#5, and against #3 and #5 that difference is real rather than noise. The
weighting is buying maintainability and interpretability with a measurable
amount of accuracy. That is the framework working as intended -- but it is only
visible once the serial correlation is accounted for, and it is the kind of
statement the paper should be making explicitly rather than implying through an
unqualified third decimal place.

## 19. Missing inputs at inference, and a miscalibrated predictive interval (2026-09-23)

> **Amended by section 30.** The miscalibration recorded here was measured
> against the LATENT posterior. Against observations the comparable quantity is
> the predictive posterior, which carries the observation noise as well; on the
> forecast panel that distinction moved measured coverage from 0.4% to 98%. The
> simulation panel still draws the latent band deliberately, for a different
> purpose, and keeps its own convention.

### 19.1 GPR really can run without an input it was trained on

Prompted by the question directly. It is true, and on this data the margin is
large. GPR-linear, `final_temp` (10 depth sensors), ma336, right, scored on the
held-out window -- dropping one input at a time:

> The model was picked here as the framework's recommendation at the time. The
> recommendation has since moved (section 8.1): the `interpretable` and
> `data_limited` goals now select the same family, feature set and window with
> a **centred** alignment, and the `assimilation` goal selects
> `GPR-linear | final_temp_met | ma24 | right`. The demonstration below is
> about marginalisation, not about which candidate wins, so it was not re-run.

    intact                          RMSE 0.7374

    dropped              marginalised      mean-imputed
    BFN_04_twenty              0.7431            5.6620
    BFN_14_seventeen           0.7582            2.5234
    BFN_04_fifteen             0.7384            1.8399
    BFN_04_three               0.7297            1.4337
    BFN_04_half                0.7505            0.9332
    ... worst marginalised loss: 0.7582, i.e. 97% of skill retained

Dropping **five of the ten at once** and marginalising still gives RMSE 0.7511.

The mechanism is specific, not general. A dot-product kernel makes the GP
Bayesian linear regression, so a missing dimension integrates out in closed
form (`models.predict_with_missing`). The depth-string sensors are pairwise
correlated 0.995 to 0.9999, so the survivors reconstruct the missing one almost
exactly. Mean imputation instead fabricates a value and leaves the interval
unchanged -- confidently wrong, and up to 7.7x worse here.

This does not generalise to any GP: a non-linear kernel has no closed form and
would need imputation. It is an operational argument for the linear kernel
specifically, and it is what `input_loss_robustness` scores.

### 19.2 The predictive interval is not calibrated

`GaussprLinear.predict_sd(include_noise=True)` adds `self.var` to the scaled
variance. But `var` is the GP's **regularisation** parameter, not the
observation noise variance: at v=10 it is roughly 700x the actual residual
variance, so the returned sd is about `sd(y_train) * sqrt(v)`.

    v=1.0    RMSE 0.7993   noise=True sd  6.32  coverage 100.0%   noise=False sd 0.36  coverage 49.9%
    v=10.0   RMSE 0.7374   noise=True sd 19.94  coverage 100.0%   noise=False sd 0.72  coverage 73.7%
    v=100.0  RMSE 0.7439   noise=True sd 63.00  coverage 100.0%   noise=False sd 1.22  coverage 95.3%

(sd(TW) on the holdout window is 7.31 degC, so the v=10 "predictive" sd of
19.94 is nearly three times the spread of the target itself.)

Neither branch is calibrated in general. Across all 38 probabilistic traces the
measured coverage of the nominal 95% latent band runs from **5.9% to 100%,
median 74.8%**. The v=100 case reaching 95.3% is a coincidence of that
regularisation strength, not calibration.

Consequences:

- `scoring.crps_skill` uses `include_noise=False`, so the probabilistic axis is
  scored on intervals whose true coverage is typically ~75%, not 95%.
- Any PICP or Winkler figure inherits the same problem.
- Part of the under-coverage is not the model's fault: residuals are strongly
  autocorrelated (section 18.2), so they arrive in long excursions rather than
  as independent draws, and no i.i.d. Gaussian interval will cover them
  correctly.

The fix for the noise term is to estimate sigma^2 from the training residuals
rather than reusing `var`. That changes every probabilistic score, so it is
recorded here rather than applied silently.

The dashboard plots the **latent** band, the same quantity CRPS is computed
from, and labels each trace with its measured coverage -- so the band is never
read as a nominal 95%.

### 19.3 Fixed: the amplitude is fitted (2026-12-01)

The diagnosis above was right about the symptom and one level short of the
cause. `var` is not the noise variance; it is the RATIO of noise to prior
amplitude. For `k(x, x') = a <x, x'>` with noise `a*v` the model carries two
scales, and the code carried only `v`, pinning `a = 1` and never fitting it.

That matters because of how the two enter:

    posterior mean      K (K + vI)^-1 ys                 ratio only
    latent variance     a [k** - k*(K + vI)^-1 k*]       scales with a
    predictive variance a [latent_unit + v]              scales with a

**The mean does not depend on `a` at all.** So fitting it changes no
prediction, no RMSE, no skill score and no R parity -- verified bitwise, not
approximately, over amplitudes from 0.001 to "ml" -- and changes every
variance, which was the defect. All 96 parity checks against the saved R
metrics still pass, at a maximum absolute difference of 8.05e-07.

`a` is fitted by maximum marginal likelihood, which has a closed form once the
amplitude is profiled out (`a = ys'(K + vI)^-1 ys / n`), costing O(p) per
evaluation via Woodbury and Sylvester however long the record is. `var="ml"`
fits the ratio too, by a bounded 1-D search on log v.

**The ML amplitude is right about the window it saw and optimistic about any
other.** On `manual_selection` it predicts a noise sd of 0.2755 degC against an
actual training residual sd of 0.2701 and covers 96.2% of a nominal 95% band --
correct to three digits in sample -- and 78.0% on the test window, which is
2.21x harder. So the default is `amplitude="split"`: the mean is fitted on a
leading block, the amplitude matched to squared residuals on a trailing block
it never saw (with `cal_gap` rows dropped between, because centred moving
averages put information on both sides of any cut), and the mean refitted on
everything. Only the variance scale comes from held-out rows.

Scored on the held-out window:

    amplitude      pred sd   coverage     CRPS   log score
    1.0 (was)        3.104     100.0%   0.7730      2.0711
    "ml"             0.284      78.0%   0.3196      2.0051
    "split"          0.324      82.1%   0.3155      1.5985

Note what COVERAGE alone says. The broken band scores 100%, five points from
nominal and apparently the best of the three. A band five times wider than the
errors covers everything. Both proper scoring rules rank it last, and at
`var=10` its CRPS is 2.2892 against 0.3979. **Coverage is not a calibration
metric on its own**; it punishes only the narrow failure.

Split calibration does not make the band correct, and should not be read as
doing so -- 82.1% is still short of 95%. It removes ESTIMATION optimism. It
cannot remove the optimism of a deployment window noisier than anything in the
record, because no block of the training period contains that information.
`tests/test_gp_noise.py` asserts that limit, so the fix is not read as more
than it is.

Consequently `include_noise` now defaults **True** in `crps_skill`,
`interval_calibration` and `measured_coverage`, and script 13 draws the
predictive band. Each had chosen the latent band because the predictive one
was unusable; a latent band is uncertainty about the mean function and never
made a 95% claim about an observation, so scoring its coverage marked honest
models down. On the published noise grid `interval_calibration` now reads
0.87 / 0.66 / 0.37 where it read 0.947 for every candidate.

Pass `amplitude=1.0` for the original R standard deviation. The mean needs no
such escape hatch, because it never moved.

## 20. The gaps in the held-out record (2026-09-23)

Prompted by a question about missing data in the held-out simulation plot, and
whether GPR should still produce an estimate there.

### 20.1 The gaps are the target gage, not the predictors

Over 2024-07-29 to 2024-08-26 (672 hours):

    reservoir     672 / 672 hours present
    met           672 / 672
    depth_temps   672 / 672
    tw (TARGET)   106 / 672

Every predictor is present for the whole stretch. `merge_sources` inner-joins
all four sources, so 566 hours are deleted purely because the validation value
is absent. Across the held-out window this is 36 gaps totalling 947 hours, 21%
of the window, the longest 567 hours.

So the answer to the question is yes, and more strongly than framed: no
marginalisation is needed. The model needs predictors, and they are all there.
The observed target is needed to *score*, not to predict. The current pipeline
discards predictable time because it cannot be scored.

The inner join is faithful to the R (`merge(res, met, by="date")` defaults to
inner there too), so this is a port-parity decision rather than a defect -- but
it is worth changing for the operational story, because an operational model
runs whether or not the gage is reporting. That is exactly the case the
assimilation task exists to cover.

### 20.2 The moving average is taken over rows, not time

`add_ma_columns` is a rolling mean over array positions. With holes in the
inner-joined frame, a window of `ma` ROWS spans more than `ma` HOURS. Verified
on a synthetic frame with a 1400-hour hole: a nominal 24-hour right-aligned
window returned 2.5 where the trailing 24 hours were all 10.0, because it was
still averaging values from before the hole.

On the real record (24,349 rows, 72 holes):

    ma= 72: 3523 of 24349 rows (14.5%) have a window straddling a hole
            real span: median 71 h, 90th pct 73 h, max 3882 h  (nominal 72)
    ma=336: 11351 of 24349 rows (46.6%) straddle a hole
            real span: median 335 h, 90th pct 373 h, max 4147 h (nominal 336)

The median window is honest; a minority are badly stretched. The fix is to roll
on a time index rather than a row index, so a window covers a fixed duration and
returns NaN when it has too few samples. That changes every engineered feature
and therefore every number in the bench, so it is recorded rather than applied.

### 20.3 Plot

The series panel now lifts the pen across any gap wider than twice the sampling
step, shades the gap, and reports the count and total hours. Previously the line
ran straight from the last point before a gap to the first after it, which at
plot width is indistinguishable from real data -- a smooth interpolation across
23 days of nothing. The uncertainty band is emitted as one polygon per
contiguous run for the same reason.

### 20.4 Results after the left join and time-based windows

Both changes applied together and the bench re-run (2,400 s). The scored
partitions are deliberately unchanged -- select 5,135, test 4,501 -- so the
numbers are comparable with section 17.6.

| use | winner on select | select | holdout | optimism | was |
| --- | --- | --- | --- | --- | --- |
| simulation | Ridge / manual_selection / ma336 / right | 0.9955 | 0.9740 | +0.0215 | +0.0217 |
| forecast | SVR-linear / final_res / ma336 / right | 0.5488 | 0.3348 | **+0.2140** | +0.0952 |

Simulation barely moves. Forecast changes substantially: the optimism more than
doubles, and selection no longer happens to pick the holdout-best model (cost of
honest selection 0.0812, previously 0.0000).

That direction is the expected one. The forecast task is the more data-limited
of the two, its feature sets lean on the meteorological inputs, and those are
exactly the series whose moving averages were previously being computed across
outages. Removing that contamination removes skill that was never real -- and it
was concentrated on the side of the problem with least data to spare, which is
the case the paper is about.

Train shrinks slightly (11,993 -> 11,923 at ma=72) because a window with less
than half its span observed now returns NaN instead of an average over whatever
happened to be nearby.

The plot distinguishes the two kinds of hole. On the held-out window:

    3 gage outages (773 h)  -- observations missing, predictors complete,
                               prediction continues straight through
    21 input gaps  (229 h)  -- no row at all, nothing predictable

Before the left join the first kind did not exist as a category: those hours
were deleted by the inner join and appeared as the second.

## 21. Forecast training design, readied ahead of the GFS archive (2026-09-23)

Requirements set before the data exists: rolling forecast origin, an evaluation
horizon equal to the operational product, and four architectures compared --
one model per lead hour, per 6-hour step, per 24-hour step, and autoregressive.

### 21.1 Already present

`forecast.backtest` is genuinely walk-forward. At each origin
``history = frame[valid_time < origin]``, so a model never sees its own future;
``train_window_hours`` switches the expanding window for a sliding one, and
``refit_every`` sets the retraining cadence, because an operational system does
not refit hourly. `operational_origins` advances the origin by the issue
interval rather than by one hour, so the scored origins are the ones that
actually occur (00/06/12/18Z), not 6x as many that never do.

The four requested architectures map onto existing classes:

    per lead hour      PerLeadBand(band_width=1)
    per 6-hour step    PerLeadBand(band_width=6)
    per 24-hour step   PerLeadBand(band_width=24)
    autoregressive     Autoregressive

with `SingleModel` and `LeadAsFeature` as the cheap-to-maintain end of the same
axis.

### 21.2 What was wrong

Every horizon default was 120 hours while the GFS extractor pulls to f384 and
Delft3D is driven from every lead. Scoring to 120 h would have reported a
horizon shorter than the product that ships. Now driven from config:

    FORECAST_HORIZON_HOURS        = 384    (= GFS_MAX_LEAD)
    FORECAST_ISSUE_INTERVAL_HOURS = 6
    FORECAST_WARMUP_HOURS         = 1536   (4 horizons)

The horizon change alters the comparison's meaning, not just its scale. Model
counts at 120 h versus 384 h:

    band width     at 120 h    at 384 h
        1 h         120          384
        6 h          20           64
       24 h           5           16

`comparison_set()` returns the six architectures ordered by maintenance cost, so
the trade-off is explicit: 1 model against 384 at the full horizon. If the
384-model design cannot be shown to beat the 1-model design by more than the
noise -- and section 18.3 shows how wide that noise is -- the Rashomon argument
says take the single model. That is a conclusion about operations, not about
statistics.

### 21.3 Verified now, on synthetic data

The machinery is exercised end to end before the archive lands, on a frame in
exactly the shape GFS will produce (one row per analysis_time x lead_hour, with
forecast forcing whose error grows with lead):

    architecture            models     RMSE   lead1  lead48  lead96
    single                       1    0.907   0.877   0.990   1.007
    lead-as-feature              1    0.907   0.914   0.991   0.975
    per-lead-band-24h            4    0.910   0.891   0.986   1.001
    per-lead-band-6h            16    0.910   0.883   0.981   1.009
    per-lead-band-1h            96    0.913   0.824   1.046   1.090
    autoregressive               1    0.762   0.589   0.793   0.846

    origins whose history reaches at or past the origin: 0

These are NOT results. The data is synthetic and the autoregressive advantage in
particular is an artefact of how the target was generated. What they establish
is that all six architectures fit, predict and score through one interface, that
error grows with lead as it must, and that the walk-forward guard holds.

### 21.4 Still to decide when the data is real

- **Training window length.** `train_window_hours=None` gives an expanding
  window. A sliding window is the operationally realistic alternative and its
  length is a searched dimension, not a constant -- it trades recency against
  sample size, and with 384-model designs the per-band sample size is the
  binding constraint.
- **Retraining cadence.** `refit_every` is currently a free parameter. It should
  be reported alongside accuracy, because a design needing weekly retraining is
  a different operational proposition from one needing annual.
- **Bias correction on forecast inputs.** The models will still be *trained* on
  GFS forecast forcing rather than observations, which is the train/serve skew
  section 18.2 records. That is the point of using the archive, but it means
  the per-lead models are each learning a lead-specific bias correction, and
  that should be stated rather than left implicit.

### 21.5 Training window wired into the search

`forecast.forecast_search` sweeps architecture x training window x retraining
cadence together, and `scripts/14_forecast_search.py` runs it. The three are
searched jointly rather than in sequence because they interact: a 384-model
per-lead design starves each band of data and needs the longest window, while a
single model can afford a short one and track the season instead. Tuning the
window first would fix the wrong end of that trade.

`train_window_ladder` expresses the window in multiples of the forecast horizon
rather than in days --- at 384 h that is 64, 128, 256 and 512 days, plus an
expanding window. The scale is deliberate: a window shorter than a few forecast
lengths cannot hold enough complete forecast/verification pairs to fit a
per-lead model, whatever the calendar says.

Each candidate carries the two operational costs the accuracy figure hides:
`n_models` (fitted objects to keep alive and monitor) and `n_refits`.

Exercised on synthetic data, 96-hour horizon, 60 origins, 48 candidates:

    best RMSE by architecture and window (columns = window in horizons)
                            4       8      16      32   expanding
    autoregressive     0.4494  0.6248  0.6864  0.6846  0.6846
    single             0.4611  0.7265  1.1020  1.1301  1.1301
    lead-as-feature    0.4612  0.7260  1.0966  1.1244  1.1244
    per-lead-band-24h  0.4612  0.7257  1.0965  1.1245  1.1245
    per-lead-band-6h   0.4617  0.7259  1.0964  1.1246  1.1246
    per-lead-band-1h   0.4661  0.7283  1.0974  1.1254  1.1254

NOT a result -- the data is generated. But the shape of it is the argument for
searching jointly:

- The **window dominates**: 0.46 against 1.13, a factor of 2.4, far larger than
  anything architecture does. Had the window been fixed at "expanding" and only
  the architecture searched, every design would have looked equally poor.
- **Architecture barely moves anything** once the window is chosen: 0.4494 to
  0.4661 across designs spanning 1 to 96 models. The 96-model design is the
  *worst* of them.
- **Retraining cadence matters more than architecture too**: refitting every 8
  origins beats every 24 by ~0.05, against a 0.005 spread across architectures.

If that ordering survives on the real archive, the paper's conclusion is not
"which architecture" but "architecture is the least important of the three
choices, and the most expensive to get wrong operationally". (It half
survived. Section 54.6 has the comparison: right about magnitude, wrong about
which window wins, and blind to the recursive-versus-direct gap, which turns
out to be the one architectural choice that does move the number.) That is exactly the
kind of statement the Rashomon framing exists to license -- and it has to be
checked against the block-bootstrap interval (section 18.3) before it is made,
which the script's closing line points at.

## 22. The GFS pull stalled on a file-descriptor leak (2026-09-23)

Seventeen hours of zero progress, and the cause was not what the logs said.

### 22.1 What the logs claimed, and what was true

Every cycle at the frontier logged "Dataset not available", 127 of them in one
pass, with zero written. That reads as "the mirrors do not have this data".

They do. Probing directly:

    2022-03-21 12Z   aws    grib=YES idx=YES (0.2s)
                     google grib=YES idx=YES (0.3s)

A full subset download of that cycle returned 517 KB of valid GRIB in one
second, and the extractor's own FastHerbie call -- 129 leads, the combined
``:(?:TMP|DPT):2 m above ground`` query, ``max_threads=6`` -- completed with
129 steps. Concurrency was not the issue either: a sweep at 1, 3, 6 and 12
threads returned 12 of 12 valid files every time.

The real signal was in the cache. 3,299 files totalling 0.01 GB -- a **median
size of zero bytes**, 39 of 40 sampled not starting with the GRIB magic. And
buried in the log:

    OSError(24, 'Too many open files')     x51

### 22.2 The leak

``_safe_xarray`` returns an xarray Dataset that cfgrib backs with one open OS
file handle per GRIB message -- 129 per cycle. ``process_group`` used it and let
it fall out of scope without closing. Windows allows 512 stdio streams per
process by default, so the ceiling arrives within a few cycles. After that
every byte-range download writes a 0-byte file, eccodes reports "No valid
message found", ``_safe_xarray`` exhausts its retries and returns None, and the
caller logs "Dataset not available".

So a resource leak was being reported as a data-availability fact. The
progression across passes shows it: 223 writes, then 1, then 0, then 2.

Fixed in three places:

- ``process_group`` now closes the Dataset in a ``finally``; the body moved to
  ``_emit_group_outputs`` so the close cannot be skipped by an early return.
- ``_safe_xarray`` closes a Dataset it rejects as empty.
- ``_setmaxstdio(8192)`` raises the CRT ceiling as margin. The closes are the
  fix; this stops one slow release from poisoning a pass.

### 22.3 The ledger had been poisoned

Worse than the lost time: the known-absent ledger records a cycle after three
failures and then skips it for 21 days. It had been recording the leak's false
verdicts. Probing ten parked cycles:

    parked 2021: 4 of 5 present on the mirrors
    parked 2022: 5 of 5 present on the mirrors

Nine of ten were recoverable and had been parked. Only ``2021020412|flux`` was
genuinely missing. The ledger was archived to
``logs/absent_ledger_poisoned_*.jsonl`` and cleared, so it rebuilds from real
failures.

``seed_absent_ledger.py`` now refuses to run without
``--i-know-the-logs-are-clean``, because replaying the pre-fix pass logs would
put every false verdict straight back.

### 22.4 The lesson worth carrying

A failure that is reported as an external fact -- "the mirror does not have
it" -- deserves the same scepticism as a suspicious result. The extractor was
honest about what it observed and wrong about why, and the ledger then turned
that wrong inference into a durable decision. Any mechanism that caches a
negative verdict needs the verdict to be falsifiable; the probe that settled
this took two minutes and should have been the first move, not the last.

## 23. Teacher forcing, and what it does not do (2026-10-01)

> **Superseded in part by section 24.** The code described below was correct in
> design and broken in implementation: the lag it trains on was not a lag at all
> but a copy of the target, so the exposure-bias reasoning here, while sound,
> was not what produced the flat forecasts first blamed on it. The synthetic
> results in 23.4 stand only because synthetic frames carry one row per valid
> time. Read 24 before relying on anything here.

Requested: add teacher forcing alongside the autoregressive architecture,
feeding observed values so errors stop propagating.

### 23.1 It was already there, and the premise needs one correction

`Autoregressive.fit` sets `work["_prev"] = work[target].shift(1)` -- it trains
on the TRUE previous value -- and `predict` feeds the model its own output.
That is teacher forcing, paired with free-running inference, which is the
standard setup and the standard problem. Every `_prev` seen in training is
correct; almost none are at run time. The model is never asked to recover from
its own error, so early mistakes compound. This is exposure bias (Williams and
Zipser 1989 for the method, Bengio et al. 2015 for the correction).

The correction is to the goal, not the idea: **teacher forcing cannot stop
errors propagating at forecast time.** A forecast issued at t0 has observations
up to t0 and none after it, so there is nothing to feed in beyond lead 1.
"Observed values up to the last forecast lead" exists only over a completed
record -- a hindcast, which is the assimilation task. What teacher forcing
changes is what the model learned, not what it can see when it runs.

That splits the request into three implementable things.

### 23.2 What was added

**`AutoregressiveSampled`** -- scheduled sampling. `teacher_forcing` is the
share of training lags kept as truth: 1.0 reproduces the existing
`Autoregressive` exactly, 0.0 trains fully free-running, 0.5 mixes. The base
learners are not differentiable, so the schedule is applied the DAgger way --
fit, unroll on the training window to collect the lags the model actually
produces, resample, refit -- annealing from 1.0 across `rounds`.

**Teacher-forced inference as a diagnostic.** `predict(teacher_forced=True)`
feeds the observed lag where it exists. Only valid over a completed record, so
it is never a forecast; its value is the decomposition. On one synthetic origin:

    free-running    RMSE 1.321
    teacher-forced  RMSE 0.393
    -> accumulation accounts for 0.928 degC, about 70% of the error

That number is the answer to "is the one-step model weak, or is recursion
killing it?", and it cannot be obtained any other way.

**`OriginAnchored`** -- the deployable reading of the request. At every origin
the gage has reported up to t0, so `TW[t0]` is available for EVERY lead, not
just the first. One direct model predicts `TW[t0+h]` from the forcing at the
valid time, the lead, and that anchor. Nothing recurses, so accumulation cannot
occur. What it gives up is explicit thermal inertia: the anchor's influence is
learned per lead rather than carried by construction.

### 23.3 Two failures worth recording

Fully free-running training (`teacher_forcing=0.0`) **diverged**: RMSE 3.8e6,
lead-96 error 2e13 degC. The model trains on its own drifting lags, drifts
further, and the next round trains on worse output. This is why scheduled
sampling anneals rather than jumping to zero.

The first guard was wrong. Clamping the TRAINING unroll changed nothing,
because the divergence is at predict time: a model that has learned an unstable
coefficient on `_prev` runs away over a 96-step rollout regardless of what it
was trained on. The fix is to clamp `predict` to the range the target occupied
in training, widened by half. A water temperature of 2e13 degC is not a
forecast, and no metric should be asked to average one.

### 23.4 Synthetic results

On a frame with genuine AR(1) thermal inertia, 96-hour horizon, 30 origins:

    architecture                RMSE   lead 1  lead 48  lead 96
    single                     1.325    1.312    1.343    1.586
    per-lead-band-1h           1.326    1.249    1.334    1.489
    autoregressive             1.238    0.475    1.223    1.484
    autoregressive-ss0.5       1.079    0.377    1.073    1.278
    autoregressive-ss0         2.648    0.372    2.763    2.443
    origin-anchored            0.497    0.350    0.515    0.607

Scheduled sampling at 0.5 beats both extremes -- better than pure teacher
forcing (1.238) and far better than fully free-running (2.648). That is the
expected shape and is the reason the parameter exists rather than a switch.

NOT a result. The target was generated as an AR(1) process, which hands the
anchored and recursive models exactly the structure they assume; on the real
record the ordering may be entirely different. What these establish is that all
nine architectures fit, predict and score through one interface, and that the
accumulation diagnostic works.

---

## 24. The autoregressive lag was target leakage (2026-10-02)

The recursive family drew a horizontal line. Every architecture in it predicted
a water temperature that varied by 0.026 degC over sixteen days, and scored
within 0.01 degC of a persistence baseline that fits nothing at all.

The first explanation was exposure bias -- the documented failure mode of
teacher forcing, and the reason `AutoregressiveSampled` exists. That was wrong.

### 24.1 A lead-resolved frame is a panel, not a series

`Autoregressive.fit` built its lag the obvious way:

    work = frame.sort_values("valid_time")
    work["_prev"] = work[target].shift(1)

On a frame indexed by valid time that is a lag. On a lead-resolved frame it is
not. The frame holds roughly **63 rows per valid_time** -- one for every analysis
cycle that forecasts that instant -- so sorting by valid time groups those 63
rows together and `shift(1)` steps between them rather than between instants:

    _prev drawn from the SAME valid_time (different origin):  98.4%
    _prev is the true 3-hour lag                           :   1.6%
    corr(_prev, target)                                    :  1.0000

Because the target is the gage observation, identical across all 63 rows, the
"lag" was a copy of the answer.

### 24.2 What the model learned

    fitted TW[t+1] = 0.99987 x TW[t]
    forcing coefficients                [-3.0e-05, 1.1e-04, 0.0]

An identity, with the air temperature, dewpoint and radiation weighted at
roughly 1e-5. Rolled forward on its own output that recursion is a **fixed
point**: it emits the anchor and never moves. The flat line was not a model
failing to track the data, it was a model succeeding at copying its input.

It also trained on 206,045 rows of which only 3,887 were distinct instants -- a
53x duplication that inflates every effective-sample-size estimate.

### 24.3 The fix

The only axis along which the frame IS a time series is within one
`analysis_time`, ordered by `lead_hour`. `lagged_within_origin` groups by origin,
steps along lead, and verifies the realised gap equals the intended step before
keeping a row; `roll_within_origin` rolls the recursion the same way. Training
and inference now see the same input distribution, because prediction already
ran per origin.

    quantity                     before      after
    lag is exactly 3 h             1.6%      98.8%
    corr(_prev, target)          1.0000     0.9998
    _prev coefficient           0.99987    0.99386
    forcing weight, sum|coef|   0.00014   0.004933   (35x)
    prediction sd                 0.026      1.329
    RMSE vs persistence 3.340     ~3.1       1.091

Both classes gained a `step_hours` argument. Pangu-Weather's Hierarchical
Temporal Aggregation is the argument for using it: 384 hours at the native
3-hourly step is 128 recursive steps, and even a well-fitted coefficient of
0.994 decays the anchor to 0.60 over that many. A 24-hour step needs 16.

### 24.4 Why it survived earlier review

The synthetic frames in section 23 carry one row per valid time, so the lag was
correct there and every architecture behaved. The defect only appears on a real
lead-resolved frame, which did not exist when the family was written.

---

## 25. Defensibility audit: the anchor, a duplicate column, and a missing baseline (2026-10-02)

A pass over the comparison set asking of each architecture whether it is
represented in the literature. All eight map cleanly -- classical MOS fits a
separate regression per projection (Glahn and Lowry 1972), which is the
`per-lead-band` family and the Direct strategy of Ben Taieb and Hyndman;
`autoregressive` is the Recursive strategy; scheduled sampling is Bengio et al.
2015 and the non-differentiable analogue of GraphCast's rollout fine-tuning.
Nothing needed dropping. Three things were indefensible **as built**.

### 25.1 The anchor read three hours into the future

`Anchored._add` took the anchor from the row with the minimum `lead_hour`,
intending "the observation at issue time". But `RW` is a deaccumulated flux and
is therefore undefined at lead 0:

    RW non-null at lead 0:   0.0%
    RW non-null at lead 3:  98.9%

So the forcing `dropna` removed every lead-0 row, the minimum surviving lead
became 3, and the anchor was the observation **three hours after the forecast was
issued** -- not available at issue time, and so not a forecast.

The magnitude is small and the consequence is not. Median absolute 3-hour
movement in TW is 0.056 degC, p95 0.278 degC -- the same order as the lead-3
error being measured, which is exactly where it flatters most. The cleanest
evidence is the baseline: persistence scored a lead-3 error of **0.000** before
the fix and **0.145** after. A perfect score was the leak.

The anchor is now attached as `anchor_obs` when the frame is built, resolved
against the whole observation record. It has to happen there: downstream the
frame is sliced to one origin, whose rows span t0+3h to t0+384h and therefore do
not contain t0 itself.

### 25.2 Two architectures were one architecture

`Anchored` added `_lead`; `LeadAsFeature` added `lead^1`. The same column twice,
collinear, with a penalised fit splitting one coefficient between the
duplicates. `single+anchor` and `lead-as-feature+anchor` differed by nothing but
a quadratic term, which is why they scored within 0.001 of each other and did
not read as two distinct designs. `Anchored` now omits `_lead` when the inner
model already supplies it.

### 25.3 Raw persistence is too weak a reference

TW correlates 0.901 with its own value 384 hours earlier, so holding the anomaly
at full amplitude for sixteen days is a low bar. Damped persistence -- the
anomaly decayed toward climatology by the observed lead-wise autocorrelation --
is the standard subseasonal reference and is now a second baseline. A model that
cannot beat it has not demonstrated it learned anything the autocorrelation does
not give for free.

---

## 26. gfs.load() ignored its timezone, and daylight saving hid it (2026-10-10)

With the GFS archive rebuilt to 4,423 cycles, the bench's own selection window
appeared to contain a four-month hole: no scorable origins between 2023-07-01
and 2023-11-05. Neither source explained it. The gage reported 700+ observations
a month throughout; GFS held 118 to 124 cycles a month at 99-100% completeness.

The boundary gave it away. **2023-11-05 is the end of US daylight saving time.**

### 26.1 The mechanism

    cache dtype                 datetime64[ns, America/Chicago]
    load(tz='UTC')              {0: 394, 1: 713, 6: 390, 7: 711, 12: 393, ...}
    load(tz='America/Chicago')  {0: 394, 1: 713, 6: 390, 7: 711, 12: 393, ...}

Identical. `load` passed `tz` to `build` but not to the cached-read path, so it
returned whatever timezone the cache was written in -- `cfg.TZ`, local -- however
the caller asked. Those are Chicago hours: an 18Z run is 12:00 CST in winter but
13:00 CDT in summer.

The forecast bench selects origins with `hour % FORECAST_ISSUE_INTERVAL_HOURS
== 0`, written for UTC cycle hours. Given local times it kept every standard-time
cycle and discarded every daylight-time one:

    frame cycles                       3,020
    scorable origins, before           1,232
    scorable origins, after            2,700

**1,788 of 3,020 cycles -- 59% of the archive -- were being silently dropped**,
the loss falling entirely inside daylight saving, which is why it presented as a
contiguous seasonal hole rather than as a bug.

### 26.2 Why nothing caught it

Every forecast sweep before this one ran on the interim windows, 2023-02-01 to
2023-04-13. That period sits entirely in standard time, so the filter happened
to keep everything and the defect had no visible effect. It became reachable
only when the windows moved into summer.

### 26.3 The fix

`load` now converts the time columns to the requested timezone after reading,
and the bench's origin filter tests `o.tz_convert("UTC").hour` explicitly rather
than trusting the frame's timezone. Cycle hours are a property of the model run;
they should not depend on the caller.

---

## 27. The climatology reference deleted the seasonal cycle (2026-10-11)

`DampedPersistence` -- climatology plus a decayed anomaly, fitting nothing --
scored a selection RMSE of 7.416 against a hold-out of 0.861. A baseline cannot
legitimately be eight times worse on one window than another, and it cannot be
worse than the plain persistence it interpolates toward.

### 27.1 The fallback was the annual mean

`climatology_baseline` keys on `dayofyear * 24 + hour` and resolved any key the
training record never covered with `.fillna(overall)` -- the **annual** mean. For
a quantity with a 17 degC seasonal range that is not a neutral default. It is the
seasonal cycle deleted, and it lands hardest where coverage is thinnest.

The gage starts 2021-08-01 and is out 2022-07 to 2022-10. July day-of-years
therefore had **no coverage at all** before the 2023-07-01 train cut, and the
selection window starts in July:

    annual-mean fallback                           17.46 degC
    select 2023-07..2024-02   16.7% of rows   mean |obs - 17.46| = 11.52 degC
    test   2024-02..2024-09   13.4% of rows   mean |obs - 17.46| = 12.41 degC

In the forecast panel the prediction tracked that straight through: predictions
spanned 17.63 to 29.17 degC against observations of 27.72 to 29.44.

### 27.2 It inflated every skill score in the bench

Skill is `1 - MSE/MSE_ref`. An inflated reference denominator flatters every
candidate measured against it:

    window    ref MSE OLD   ref MSE NEW   ratio
    select          24.34          2.17   11.20x
    test            22.46          1.99   11.28x

A model at 1.0 degC^2 scored 0.959 skill. It now scores 0.540. Re-exporting the
simulation half across 416 candidates:

    metric                  before    after
    level_skill median       0.988    0.829
    holdout_level_skill      0.973    0.694
    shape_skill median       0.694    0.502
    tail_skill median        0.998    0.675
    tail_skill max           1.000    0.952

The ranking is broadly preserved, because the reference is shared. The scale was
not. That is the worse failure: invisible inside a comparison, wrong in a
citation.

`tail_skill` is the clearest warning that was there to be read. A median of 0.998
and a **maximum of exactly 1.000** -- perfect skill on extremes, across hundreds of
candidates -- is not a result, it is a reference failing hardest exactly where the
seasonal cycle is most extreme.

### 27.3 The fix

Reindex the hour-of-year table onto the full grid and interpolate the holes,
which carries the seasonal cycle through a gap -- what a climatology is for.
Three concatenated copies let a gap spanning New Year fill from both sides
rather than flat-filling off one end. The annual mean survives only for keys
outside the observed range entirely.

Applied in both copies: `scoring.climatology_baseline` for the simulation half
and `climatology` in `scripts/15_export_forecast_bench.py` for the forecast half.

---

## 28. Three smaller defects found alongside (2026-10-10 to 2026-10-11)

### 28.1 Origin capping sliced the head

    windows["select"] = [t for t in ok if SELECT_START <= t < TEST_START][:args.origins]

With 545 available origins and a cap of 90, that collapsed a 4.5-month selection
window into **2023-07-01 to 2023-07-23** -- its first three weeks. The scores
described late July while carrying the label of the whole window, and the
seasonal span the window exists to cover was discarded. Capping now strides
across the window instead.

### 28.2 The cost guard could not see the recursive path

The guard projected pair cost as `unit[learner] * n_origins * n_models ** 0.75`,
calibrated on one direct backtest per learner. The autoregressive architectures
report `n_models = 1`, so the guard treated them as cheap -- but they run ~128
single-row `predict` calls per origin, and the scheduled-sampling variants
multiply that by `rounds` unrolls over the whole training window. Measured per
learner on both paths:

    learner                 direct    recursive
    Ridge                     0.01         0.09
    SVR-linear                3.84         0.17
    RandomForest              0.78         3.72
    ExtraTrees                0.35         3.38
    MLP                       9.37         1.44

ExtraTrees costs 9.7x more recursively than directly; MLP and SVR-linear run the
other way. No single probe represents that, and the guard was using the wrong one
for half the architectures -- an ExtraTrees scheduled-sampling pair stalled a
sweep for ten minutes before it was killed. Both paths are now calibrated.

### 28.3 Plain Autoregressive never clamped its rollout

`AutoregressiveSampled` stored `bounds_` and clamped; `Autoregressive` did not,
and the per-origin rewrite made the omission reachable. `MLP/autoregressive`
reported a hold-out RMSE of **74,415,930 degC**. Because the bench scores every
candidate relative to the pool, one such value compresses every honest score in
the comparison. Clamped to the training range widened by half, it scores 1.933.

---

## 29. Results on the bench's own selection window (2026-10-11)

> **Superseded by sections 31 and 32.** The hold-out here is an improvised split at
> 2023-11-15, made because the bench's real test window held no GFS cycles at
> the time. It is two months of winter, when the reservoir is thermally stable,
> and it flatters every candidate: the winner's margin over persistence is 2.7x
> here and 1.33x on the real seven-month window -- and section 32 shows even
> that is not separable from noise. Do not cite these figures.

First forecast numbers using the bench's real `select_start`, a full-span origin
sample, and a climatology that does not collapse in summer.

    select    90 origins   2023-07-01 -> 2023-11-13   (from 545 available)
    holdout   90 origins   2023-11-15 -> 2024-01-17   (from 250 available)

    architecture              best holdout   via      models to maintain
    autoregressive                   0.629   Huber                     1
    single+anchor                    0.812   Huber                     1
    lead-as-feature+anchor           0.817   Huber                     1
    per-lead-band-24h+anchor         0.858   GLM                      16
    per-lead-band-6h+anchor          0.859   GLM                      64
    per-lead-band-1h+anchor          0.871   Ridge                   384
    autoregressive-ss0.5             1.334   Huber                     1
    damped-persistence               1.547   --                        0
    persistence                      1.680   --                        0
    autoregressive-ss0               3.508   Huber                     1

Every conclusion drawn on the interim windows survives the move, which is the
strongest available evidence they were not artefacts of the February slice:

- Recursive wins, 2.7x better than persistence.
- Accuracy degrades **monotonically** with the number of fitted objects: 0.812 at
  one model, 0.858 at 16, 0.859 at 64, 0.871 at 384. Classical per-projection
  MOS is the most expensive design in the pool and the least accurate.
- Linear learners take every top slot -- Huber, GLM, Ridge, GPR-linear. No tree
  or neural model places, against a full 13-learner repository.
- Scheduled sampling loses honestly: 1.334 and 3.508 against 0.629 for plain
  teacher forcing.

### 29.1 Hold-out scores better than selection, and why that is not generalisation

The winner reports 1.472 on select and 0.629 on hold-out. Selection spans July to
November -- summer stratification and autumn turnover -- while the hold-out is
winter, when the reservoir is thermally stable. The two windows are not equally
hard, so movement between them measures seasonality and must not be read as
evidence about overfitting.

### 29.2 What is still not comparable

`TEST_START` here is **not** the bench's own. The real test window begins
2024-02-01 and the GFS archive, at the time of the sweep, ended 2024-01-18, so it
held zero cycles. The split at 2023-11-15 divides the available span instead,
which keeps the fit-rank-holdout discipline intact but leaves the forecast and
simulation halves measured on different periods. No cross-half claim is
supportable until the archive reaches 2024-08-30 -- the last origin with a full
384 hours of verifying truth before the gage drift of section 10.

---

## 30. Predictive envelopes on the forecast panel, and the three that cannot have one (2026-10-02)

Requested: show the uncertainty envelope on the lead-time plot under
Probabilistic. Two things had to be settled before it could be drawn honestly --
which quantity the band represents, and which architectures are entitled to one.

### 30.1 Latent posterior versus predictive posterior

`predict_sd(include_noise=False)` returns the **latent** standard deviation:
uncertainty in the mean function alone. The simulation panel draws that
deliberately, and section 19 records its calibration measured on that basis.

It is the wrong quantity to compare against observations. An observation is the
mean function plus noise, so the comparable band has to carry the noise too.
Drawn from the latent sd on the forecast panel:

    GPR-linear/single+anchor    measured coverage of the nominal 95% band: 0.4%

Switching the forecast architectures to `include_noise=True`:

    GPR-linear/single+anchor             98.3%
    GPR-linear/lead-as-feature+anchor    98.4%
    GPR-linear/per-lead-band-24h         76.5%
    GPR-linear/per-lead-band-6h          77.0%
    GPR-linear/per-lead-band-1h          77.6%

### 30.2 Splitting into bands makes the intervals over-confident

The single-model GPR is near-calibrated at 98%. The per-lead-band versions claim
95% and deliver about 77%. Each band model sees a fraction of the data and
underestimates its own uncertainty accordingly.

That is a second, independent argument against the 384-model design, and a
sharper one than the accuracy ordering of section 29. A design that is slightly
less accurate is a trade. A design whose stated intervals are wrong by eighteen
percentage points is a defect.

### 30.3 The recursive family gets no band, deliberately

A GP posterior describes one prediction given a known input. The direct
architectures make exactly that: `TW[t0+h]` from the forcing at lead h plus the
anchor, so the posterior at lead h IS the forecast uncertainty at lead h.

The recursive family predicts one step and feeds the result back, 128 times to
reach hour 384. From the second step the input is itself uncertain, and the GP
has no way to represent that. Its sd stays roughly constant along the horizon
while the true uncertainty compounds -- a band of near-constant width over a
forecast whose error grows roughly fivefold from lead 3 to lead 384.

`ForecastArchitecture.predict_sd` therefore returns `None` by default, the
direct architectures override it, and the recursive family inherits the default.
The chip reads "no interval (recursive)" rather than drawing something that
means other than what it appears to mean.

The honest consequence: the best forecast model in the bench (`autoregressive`,
hold-out 0.629) is the one without an interval. A real one requires propagating
uncertainty through the recursion -- ensembling, as operational systems do, by
perturbing the initial condition and sampling the one-step posterior at each
step. That is 50 to 200 rollouts per origin against a rollout that is already
the slowest operation in the bench, which is why it is recorded here rather
than done.

### 30.4 A re-export bug found while verifying it

`_score_into` ended with `series.setdefault(str(idx), {}).setdefault(win, tr)`.
`setdefault` does not overwrite, so re-scoring a candidate into an existing
export kept the **stale** traces and silently discarded the new ones. On a fresh
sweep every index is new and it behaves like assignment, so the defect is
unreachable except when patching -- which is exactly what verification does. It
presented as the exporter having failed to write `sd` at all.

---

## 31. The forecast half on the bench's own windows (2026-10-16)

> **Table superseded by section 35.** The windows here are correct and remain
> the bench's own, but candidates were ranked over row sets that differed by
> candidate -- the recursive family kept ~9% more rows, and those were easier.
> On common evidence the leader's margin over damped persistence falls from
> 0.080 to 0.005. Do not cite the figures below; the window discussion stands.

The GFS extraction completed on 2026-10-18: 5,824 of 5,844 cycles across
2021-01-01 to 2024-12-31 carrying all three variables, 99.7%, with the twenty
absentees concentrated in early 2021 where the runs survive only on RDA. The
practical milestone came two days earlier, when the archive passed 2024-08-30
and the bench's own test window became reachable for the first time.

    select   2023-07-01 -> 2024-01-31    860 scorable origins, 240 sampled
    test     2024-02-01 -> 2024-09-14    866 scorable origins, 240 sampled
    interim  False

The test window ends where the bench ends it, at the gage drift of section 10,
not where the data runs out. Both halves of the bench are now measured on the
same partitions, so a cross-half statement is supportable for the first time.

### 31.1 Results

    architecture              best holdout   via          models
    autoregressive                   1.274   Huber             1
    damped-persistence               1.354   --                0
    persistence                      1.694   --                0
    single+anchor                    1.953   Huber             1
    lead-as-feature+anchor           1.956   Huber             1
    per-lead-band-24h+anchor         2.448   ElasticNet       16
    per-lead-band-6h+anchor          2.448   ElasticNet       64
    autoregressive-ss0.5             2.949   Huber             1
    autoregressive-ss0               4.825   PCR               1

Every structural finding from the interim windows survives: recursive wins,
accuracy degrades as the number of fitted objects grows, the linear learners
take every top place, and scheduled sampling loses to plain teacher forcing.
Holding across three different window choices is about as much robustness as
this record can offer.

### 31.2 The margins collapse, and that is the result

On the improvised 2023-11-15 split the winner beat persistence 2.7x. Here it is
**1.33x**, and damped persistence -- which fits nothing -- sits 0.08 RMSE behind
the best fitted model in a pool of 62.

Two causes pulling the same way. The real test window is seven months spanning
spring warming and the whole summer, where the improvised one was two months of
winter when the reservoir is thermally stable; the earlier number was an easy
window flattering every candidate. And a sixth of the new window's verifying
evidence is missing (below).

> **Qualified by section 32.** The six percent below is not distinguishable
> from noise: the paired interval is [-0.307, +0.183] and the effective sample
> size is 18, not 240.

The honest reading of the forecast half is therefore that a single recursive
model beats a zero-parameter baseline by about six percent, and that every
direct architecture loses to that baseline outright -- `single+anchor` at 1.953
is beaten by both persistence and damped persistence. For a thesis arguing that
a simple model suffices under data sparsity this is a stronger result than the
2.7x, and a less comfortable one: it puts the fitted models' case much closer to
the line than the interim numbers implied.

### 31.3 What the 384-model design did NOT show

`per-lead-band-1h+anchor` was skipped for **all twelve learners** by the cost
guard and has no result on these windows. The monotonic degradation reported
above therefore runs 1 -> 16 -> 64 fitted objects, not 1 -> 384. The earlier
sections' 384-model figures stand on the interim windows only, and any claim
about that design on the bench's own partitions is currently unsupported.

### 31.4 Coverage: a sixth of the hold-out is not there

    coverage   select  0.988 .. 0.992
               holdout 0.839 .. 0.915

August 2024 carries 194 gage observations against roughly 744 for a full month.
Forecast origins need a continuous 384-hour verifying trace, so every origin
issued from about mid-July onward lands its tail in that hole. The 240 hold-out
origins are real; roughly a sixth of the evidence behind them is not. The
aggregate RMSEs above do not weight for that, and the figure travels in the
export and on the chips so it cannot be lost.

### 31.5 The defect that killed the first attempt

`backtest` drops issued rows missing a predictor and counts them, deliberately,
because imputing the forcing would invent the signal the model is being asked to
use. The anchor was not covered by that rule although it is a predictor by the
same argument.

An origin with no gage reading at its own issue time produced an all-NaN
`_anchor`. The fallback, `fillna(work["_anchor"].mean())`, takes the mean of an
all-NaN slice -- which is NaN -- so it filled nothing and the whole trajectory
came back NaN. One such origin is enough to turn an aggregate RMSE into `nan`.

**260 origins in this archive are like that**, 64 of them in 2024-08 and 37 in
2024-07, plus the older 2022-11 and 2023-01 gage holes. It had never surfaced
because every earlier window sat clear of them; moving to the real test window
walked into the worst concentration in the record.

Architectures now declare `needs_columns()` and `backtest` honours it, so those
origins are dropped and counted rather than poisoning the mean. A twelve-origin
reproduction passed cleanly and concealed the fault; it took the full 240-origin
set to expose it, which is worth remembering when sizing a check.

The run also died inside a `print`: a `TypeError` formatting a `None` score
discarded five hours of work over a progress line. Scores that cannot be
computed are now rendered `n/a`.

### 31.6 A dead block that had gone stale

`13_export_series.py` emitted a forecast block into `series.json`. Nothing read
it -- `renderSeries` is never reached for the forecast use, which routes to
`renderLeadPlot` and `forecast_series.json` -- and it was keyed by position, so
when this sweep changed the skipped set the indices shifted under it: position
13 held `Ridge/per-lead-band-1h+anchor` while the bench held
`Ridge/autoregressive`. Six of fourteen entries disagreed.

Nothing broke, because nothing read it. That is what made it a trap rather than
a bug, and it is the second time in this project that position-keyed data has
silently desynchronised from its labels; the first was the trace lookup of
section 26's neighbourhood. The block is gone.

---

## 32. The leading forecast model cannot be shown to beat a zero-parameter baseline (2026-10-19)

Section 31 reports `Huber/autoregressive` at 1.274 hold-out RMSE against damped
persistence at 1.354 -- an edge of 0.080, about six percent, over a reference
that fits nothing. Whether that edge is real is the question the whole forecast
half turns on, and ranking cannot answer it.

### 32.1 The resampling unit is the finding

`block_bootstrap` in `13_export_series.py` resamples contiguous rows of a
calendar-time series. That is correct for the simulation half and wrong here,
because a forecast record carries two nested correlations rather than one:

    within an origin    128 leads of a single issued forecast, almost perfectly
                        correlated -- one poor initial condition spoils the
                        whole trajectory
    between origins     sampled origins are ~26 h apart but each verifies over
                        384 h, so neighbouring forecasts are scored against
                        very nearly the same observations

Resampling rows would ignore both. Resampling individual origins would respect
the first and ignore the second. The comparison below therefore resamples
**moving blocks of origins**, with the block length taken from the origin-level
decorrelation time, and is paired throughout: both models see the same origins
in every draw, so the shared weather cancels.

    origin-level lag-1 autocorrelation   0.839
    block length                         11 origins
    origins scored by all models         193 of 240
    EFFECTIVE SAMPLE SIZE                ~18

Two hundred and forty issued forecasts spanning seven months carry about as
much independent evidence as eighteen. That single number explains the result
that follows, and it is a property of the record rather than of the method.

### 32.2 Result

Paired moving-block bootstrap, 4,000 draws:

    comparison                                   dRMSE            95% CI   verdict
    Huber/autoregressive vs DampedPersistence  -0.0437  [-0.307, +0.183]   NOT distinguishable
    Huber/autoregressive vs Persistence        -0.3840  [-0.708, -0.058]   distinguishable
    DampedPersistence    vs Persistence        -0.3404  [-0.555, -0.146]   distinguishable

`P(autoregressive better than damped persistence) = 0.703` -- better than a coin
flip, nowhere near decisive.

Note that the paired delta (-0.0437) is not the difference of the two headline
RMSEs (-0.080). The comparison is restricted to the 193 origins both models
scored; damped persistence needs an anchor, and the August 2024 gage hole
denies it one on 47 of the 240. Comparing aggregates computed over different
origin sets would have overstated the gap by nearly a factor of two.

### 32.3 What this means

The record supports two claims and refuses a third.

Supported: the anomaly decays, and modelling that decay matters. Both the
recursive model and damped persistence beat flat persistence, with intervals
clear of zero.

Supported: the direct architectures do not work here. Every one of them --
the whole MOS family the study is framed against -- loses outright to damped
persistence, `single+anchor` at 1.953 against 1.354.

Refused: that a fitted model beats the decay law. A single recursive model, the
best of 62 candidates spanning twelve learners and eight architectures, cannot
be distinguished from a baseline with no parameters, no training, no retraining
and no inputs beyond the observation at issue time.

That is a sharper Rashomon result than "a simple model suffices", and a less
comfortable one. The Rashomon set at this level of data sparsity does not
merely contain cheap models; it contains a model with no parameters at all, and
seven months of hold-out cannot separate it from the best thing in the pool.

### 32.4 On the figure this replaces

Section 29 reported the winner beating persistence by 2.7x and treated that as
the finding. That hold-out was two months of winter. The margin was a property
of the window, and it did not survive either the move to the bench's own
partitions (section 31, 1.33x) or this test of whether it is separable from
noise at all.

The sequence is worth recording as a methodological point rather than only a
correction: an easy evaluation window and a large nominal sample size produced
a confident wrong answer twice over, and only the effective sample size -- 18,
against a nominal 240 -- revealed it.

---

## 33. Skill against lead time, and what the aggregate was hiding (2026-10-19)

Both halves of the bench are now scored on the same hold-out window and against
the same hour-of-year climatology, so their skill numbers sit on one scale for
the first time:

    simulation   best hold-out level_skill  0.803
    forecast     best hold-out level_skill  0.375

### 33.1 This is not a model comparison

They are different tasks on different information:

    simulation   reconstruct TW from 10 contemporaneous in-situ depth sensors
    forecast     predict TW to 384 h from GFS forcing plus one observation at
                 issue time

The simulation model reads nine other depths in the same reservoir at the same
instant. The forecast model has no water sensors after issue time at all.
"0.803 beats 0.375" is not a statement about model quality; it is a statement
about what each information set is worth. The simulation figure is a ceiling
from a different problem, not an asymptote the forecast could approach.

### 33.2 The aggregate hid the shape

`figures/skill_vs_lead.png`, from `scripts/17_skill_vs_lead.py`. Skill is
computed per lead against the climatology on exactly that lead's verifying
rows, because the verifying set differs by lead.

                            skill @ 3 h   @ 384 h
    Huber/autoregressive         +0.970    -0.226
    damped persistence           +0.976    +0.013
    persistence                  +0.979    -1.356
    simulation ceiling           +0.803     flat

Five things the single 0.375 concealed.

**Forecast skill starts above the simulation ceiling.** All three exceed 0.80
out to roughly 48 hours. The observation at issue time is worth more over the
first two days than ten contemporaneous depth sensors are.

**The crossover is near 48 h.** That is where in-situ sensing begins to beat a
forecast -- an operational number, and precisely what an aggregate erases.

**The fitted model and the decay law are inseparable at every lead**, not merely
on average. Section 32 showed the aggregate difference is not significant; this
shows it is not an averaging artefact either. There is no lead range in which
the autoregressive model pulls away from damped persistence.

**Damped persistence wins at long lead.** Past about 336 h it crosses above,
ending +0.013 against -0.226. The fitted model becomes WORSE THAN CLIMATOLOGY at
two weeks while the decay law does not -- error accumulation over 128 recursive
steps, the failure mode section 24 predicted and section 31's aggregate could
not show.

**Flat persistence collapses to -1.356**, more than twice climatology's error.
So the record separates "the anomaly decays" from "it does not" very sharply,
while refusing to separate the fitted model from the decay law.

### 33.3 The figure

Palette: slots 1-3 of the reference categorical theme, validated with the
dataviz checker rather than chosen by eye -- all six checks pass on a light
surface, worst adjacent CVD dE 9.2 (deutan) against 27.6 normal-vision. Three
series, so each is direct-labelled as well as present in the legend; identity
never rests on colour alone. The simulation ceiling is drawn in ink rather than
a fourth hue, because it is a reference line and not a candidate.

Exported as PNG, PDF and CSV so the numbers behind the figure travel with it.

---

## 34. Methodology audit (2026-10-19)

Conducted against the REFORMS model info sheet (Kapoor and Narayanan), which is
a leakage-prevention instrument rather than a general checklist, extended to
cover two concerns it does not reach: whether the forecast and simulation halves
are intercomparable, and whether metrics are aggregated honestly. The completed
sheet is `docs/model_info_sheet.docx`, regenerated by
`scripts/18_model_info_sheet.py`.

### 34.1 What held up

**Leakage.** The embargo is the strongest part of the pipeline. It is sized per
transformation -- ma/2 for a centred window, plus INTERP_MAXGAP because gap
interpolation is bidirectional and can fill a pre-boundary gap from a
post-boundary reading -- and it embargoes TRAILING edges only, on the correct
argument that a leading edge looks into the previous partition, which is past
data and legitimate at deployment. The ma/2 figure was measured with a
step-function marker series, not assumed.

`flexibility_ceiling`, `meta_features` and `shortlist` all read the training
partition only. The test partition is touched at exactly two points.

**Forecast temporal integrity**, verified mechanically rather than by reading:
over 40 consecutive origins, 0 training frames contained data at or after their
origin, every issued row carried the correct analysis_time, and `anchor_obs`
equalled the observation at exactly t0.

**Feature legitimacy.** GFS forcing is a forecast made before issue and carries
its own error; the anchor is the gage reading at t0. The simulation half's ten
in-situ sensors are legitimate for reconstruction and would not be legitimate
for forecasting -- which is why they appear in one half and not the other.

### 34.2 The defect that mattered: candidates ranked on different evidence

Both halves scored candidates over row sets that differed BY CANDIDATE.

Forecast: each architecture dropped only what it personally could not use, so
anchored models lost every origin with no gage reading at issue time while
recursive ones kept them. A clean structural split, 36 candidates at coverage
0.839 against 26 at 0.915.

Simulation: partitions are cut from the post-MA frame, so the window decided
which rows survived -- 4,169 test rows at ma=336 right against 4,480 at ma=72
centre, a 7.5% spread concentrated where the record is patchy and prediction
hardest.

Candidates ranked against each other on different evidence are not ranked at
all. The size of the effect, measured:

    Huber/autoregressive, 80 strided hold-out origins
      own row set      8,558 rows   coverage 0.963   RMSE 1.555
      common row set   7,913 rows   coverage 0.890   RMSE 1.594
    every anchored model: unchanged, already on 7,913

The recursive family's extra rows were EASIER, not harder as first supposed.
Part of its lead was the evaluation set rather than the model. On the full
hold-out the same reconciliation moved the leader's margin over damped
persistence from 0.080 to 0.044 -- which is the margin section 32 then found
indistinguishable from noise.

Fixed in both halves: `backtest` takes `score_columns` and the forecast exporter
passes the union of every architecture's `needs_columns()`; the simulation
exporter intersects evaluable dates across all four transformations before
splitting, landing every configuration on 4,169 test rows exactly.

### 34.3 Reproducibility, which was the weakest area

There was no dependency manifest and no provenance of any kind in the exports --
`bench.json` carried a timestamp and nothing else. A figure in a paper that
cannot be tied to a commit is not reproducible in any useful sense.

`guntersville.provenance` now stamps commit, DIRTY FLAG, python, platform,
library versions and seed into both exports. The dirty flag matters as much as
the hash: a commit identifies the code only if the working tree matched it, and
a stamp reading `abc1234` beside four modified files looks precise and is not.

`requirements.txt` is written from installed package metadata, not `pip freeze`.
In this conda environment pip freeze emits

    numpy @ file:///C:/b/abs_c1ywpu18ar/croot/numpy_and_numpy_base_.../work

which is a build path on the packager's machine and installs nowhere.

### 34.4 One finding that was overstated, and is withdrawn

The audit initially recorded that shipping `holdout_*` for all 478 candidates
let a reader select on the test set by eye. Checking rather than assuming: the
ranking module contains NO reference to any holdout field, and holdout appears
only in the confirmation block for the single selected candidate. The discipline
was already correct.

One real exposure remained and is fixed: the plot panel opened on the hold-out
window, putting per-forecast hold-out error on the chips before anything was
clicked, so a reader could re-weight while watching it. It now opens on the
selection window. The hold-out is one click away -- deliberate rather than
default.

### 34.5 Smaller items

- A size check required >= 500 TEST rows before a configuration was built,
  letting the test partition decide which candidates existed. Only a count
  crossed, but the test set should have no say in what is built. Gating is now
  on train and select; a thin test set is reported instead.
- A single pooled forecast RMSE weights hour 3 and hour 384 alike while the
  error grows roughly fivefold between them. `rmse_by_band` now reports
  0-24 / 24-72 / 72-168 / 168-384 h alongside it.
- Coverage is not uniform along the horizon: an origin issued in mid-July has
  its short leads land in July and survive while its long leads fall in the
  August hole. `coverage_by_lead` exports the shape, and the lead plot draws it
  as a ribbon under the axis.

### 34.6 Intercomparability: a framing risk, not a code defect

The two halves should NOT be made comparable, and no change was made to try.
Simulation reconstructs from ten contemporaneous in-situ sensors; forecast
predicts ahead from NWP forcing plus one observation. Their skill figures
(0.803 and 0.375) sit on one scale and answer different questions. Section 33
frames this as a value-of-information contrast, which is the only defensible
reading; the risk is a reader seeing two numbers on one axis and taking it for
a model comparison.

---

## 35. The forecast half on common evidence (2026-10-20)

Section 31's table is superseded. It ranked candidates on row sets that differed
by candidate (section 34.2); this is the same sweep with every candidate held to
identical rows.

    select   2023-07-01 -> 2024-01-31   240 origins
    test     2024-02-01 -> 2024-09-14   240 origins
    coverage 0.839 for ALL 64 candidates -- a single value, which is the point

    architecture              best holdout   via          models
    autoregressive                   1.349   Huber             1
    damped-persistence               1.354   --                0
    persistence                      1.694   --                0
    single+anchor                    1.953   Huber             1
    lead-as-feature+anchor           1.956   Huber             1
    per-lead-band-24h+anchor         2.448   ElasticNet       16
    per-lead-band-6h+anchor          2.448   ElasticNet       64
    per-lead-band-1h+anchor          2.473   GPR-linear      384
    autoregressive-ss0.5             3.095   Huber             1
    autoregressive-ss0               5.048   PCR               1

### 35.1 The fitted advantage was mostly the evaluation set

The leader's margin over a zero-parameter baseline:

    section 31, own row sets      1.274 vs 1.354   =  0.080
    here, common rows             1.349 vs 1.354   =  0.005

A sixteenfold reduction. Section 32 had already shown the 0.080 was not
separable from noise; equalising the evidence shows most of it was not there at
all. The recursive family had been scored on ~9% more rows -- the origins with
no gage reading at issue time, which anchored models must drop -- and those rows
were easier.

Paired moving-block bootstrap over origins on the common set, 4,000 draws:

    DampedPersistence          +0.028  [-0.220, +0.275]   INDISTINGUISHABLE
    GLM/autoregressive         +0.050  [-0.110, +0.205]   INDISTINGUISHABLE
    Ridge/autoregressive       +0.054  [-0.110, +0.211]   INDISTINGUISHABLE
    GPR-linear/autoregressive  +0.051  [-0.116, +0.210]   INDISTINGUISHABLE
    ------------------------------------------------------------------
    SVR-linear/autoregressive  +0.282  [+0.058, +0.543]   worse
    Persistence                +0.390  [+0.017, +0.661]   worse
    Huber/single+anchor        +0.617  [+0.201, +1.035]   worse

Effective sample size 17.5 against a nominal 240. Four of nineteen compared
candidates are indistinguishable from the leader, and one of them has no
parameters.

### 35.2 The 384-model result that section 31 could not report

Section 31.3 recorded that `per-lead-band-1h` was skipped for all twelve
learners by the cost guard, leaving the 1 -> 384 monotonicity claim unsupported
on the bench's own windows. It now has a result, and the claim holds across the
full range:

    models to maintain      1      16      64     384
    best hold-out RMSE   1.953   2.448   2.448   2.473

Classical per-projection MOS is the most expensive design in the pool and the
least accurate, by a margin that grows with the number of fitted objects.

### 35.3 What this does to the paper's claim

Every structural finding survives, and one is sharpened to the point of being
uncomfortable.

Survives: recursive beats direct; more fitted objects is monotonically worse;
linear learners sweep the top; scheduled sampling loses to plain teacher forcing
(3.095 and 5.048 against 1.349).

Sharpened: the best model in a 64-candidate pool spanning twelve learners and
nine architectures beats a zero-parameter damped-persistence baseline by 0.005
degC RMSE, with a paired interval of [-0.220, +0.275]. Flat persistence IS
separable (+0.390, interval clear of zero), so the record distinguishes "the
anomaly decays" from "it does not" while refusing to distinguish "a fitted
model" from "the decay law".

The defensible claim is therefore not "a simple model suffices" but something
stronger and less comfortable: at this level of data sparsity the Rashomon set
contains a model with no parameters, and seven months of hold-out cannot
separate it from the best thing in the pool.

### 35.4 Record of what moved, and why

Three successive corrections moved this number, each in the same direction:

    section 29   interim 2023-11-15 split, two winter months   margin 2.7x
    section 31   bench's own windows, own row sets             margin 1.33x
    section 32   paired bootstrap on that                      not separable
    section 35   bench's own windows, common rows              margin 0.005

An easy evaluation window, an uneven evaluation set, and a nominal sample size
forty times the effective one each flattered the fitted models, and all three
had to be removed before the number stopped moving. None of the three was
visible in the ranking itself.

## 36. The forecast half was never split, and its reference leaked (2026-12-14)

Review finding C3, in two parts. Both were measured before they were fixed, and
the second is the larger of the two.

### 36.1 Every forecast candidate was ranked on the whole record

The manifest runner scored each forecast candidate on all 2,839 origins -- the
training span, the selection window and the hold-out, pooled -- and then
reported the best of them. Scripts 15, 16 and 17 did the same on their own
origin list.

The defence for this, held here and in the Guntersville scripts, was that a
rolling-origin backtest is already out of sample: at every origin the model is
refitted on data strictly before issue time and never sees what it is scored
against. That is true and it is not the point. Being out of sample protects one
candidate's number. It does nothing about taking the maximum of fifty-five noisy
draws and quoting it as a measurement. Section 17 made exactly this argument for
the simulation half in September and the forecast half never inherited it.

`forecasting.split_origins` now partitions origins, and both of its halves carry
weight:

    start <= origin   AND   origin + horizon < end

The first clause separates the ranked window from the reported one. The second
stops them sharing observations. At a 384 h horizon an origin issued on the last
day of the selection window verifies sixteen days into the hold-out, so without
it the truth that chose the winner and the truth that reports it are partly the
same hours. Requiring the whole horizon to land inside the window costs the last
`horizon` of origins in each -- about 7% of a seven-month window -- and buys the
only thing the split is for.

It also gives the hold-out an upper bound, which it had never had. The bench
ends at 2024-09-15 because the Taildeck gage steps -2.2 degC there; origins were
being scored to 2024-09-27, verifying into October, against a reference this
project's own documentation calls unusable.

The split is the framework's, shared with the manifest runner, so the scripts
and the runner cannot drift apart on it.

### 36.2 The climatology reference was fitted on the window it scored

Larger, and invisible from the ranking. The learned reference was built from

    frame.analysis_time < SELECT_START

A row's `analysis_time` is when the forecast was issued; its `valid_time` is the
hour it verifies against, up to 384 h later. Filtering on the first keeps every
observation a pre-boundary origin verified against, so the table was fitted on
the first fortnight of the window it then scored.

On a thick record that is a rounding error. On this one it is the answer. The
archive starts 2021-07-15 and the gage is out 2022-07 to 2022-10, so an
early-July hour-of-year key had exactly ONE contributing year -- and it was the
leaked one. Measured on the real archive:

    reference vs observation, first 384 h of the selection window
      filtered on analysis_time    RMSE 0.0138 degC
      filtered on valid_time       RMSE 0.4754 degC

Two things read that table, not one. Skill is `1 - MSE/MSE_ref`, so a reference
with no error on some rows deflates skill there for every candidate alike --
wrong, but even-handed. `DampedPersistence` is BUILT from the same callable, so
on those rows one of the bench's two baselines was being handed the observation.
A leak in the scale is a bias; a leak in a candidate is a result.

### 36.3 The forecast half, re-measured

Supersedes sections 31 and 35. Same pinned 55-candidate pool, now ranked on
select and reported on hold-out, with the reference filtered on valid time.

    select    120 origins  2023-07-01 -> 2024-01-14   rows_verified 0.9922
    holdout   120 origins  2024-02-01 -> 2024-08-28   rows_verified 0.8330
    reference  hour-of-year climatology from 259,030 rows verifying before
               2023-07-01

A single `rows_verified` for all 55, which is section 34.2's requirement still
holding: no candidate buys an easier evaluation set by needing less.

    architecture              best select   via                 its holdout  models
    autoregressive                  1.181   Huber                     0.917       1
    damped-persistence              1.315   --                        1.191       0
    persistence                     1.519   --                        1.562       0
    single+anchor                   1.609   GLM                       1.897       1
    lead-as-feature+anchor          1.609   GLM                       1.897       1
    per-lead-band-24h+anchor        1.874   Ridge                     2.044      16
    per-lead-band-6h+anchor         1.875   Ridge                     2.045      64
    autoregressive-ss0.5            2.692   Huber                     3.351       1
    autoregressive-ss0              4.787   PCR                       6.112       1

The leader is chosen on select and reported on hold-out, for the first time on
this half: `Huber/autoregressive`, select 1.1811, hold-out 0.9168. It also
happens to be first on hold-out, which is a fact about this bench and not a
property of the method -- section 17's simulation leader ranks 96th there.

### 36.4 The zero-parameter baseline still cannot be separated

Section 35.1 put the leader's margin over damped persistence at 0.005 degC on
common rows. Honest windows and an unleaked reference move it a long way in the
other direction:

    section 35   common rows, leaked reference, no split    0.005
    here         select window                              0.134
    here         hold-out window                            0.274

That looks like the finding reversing. It does not. Script 16's paired
moving-block bootstrap, run on its own 195-origin hold-out set, still cannot
separate them:

    GLM/autoregressive         -0.067  [-0.202,  0.047]   INDISTINGUISHABLE
    Ridge/autoregressive       -0.063  [-0.198,  0.051]   INDISTINGUISHABLE
    GPR-linear/autoregressive  -0.063  [-0.198,  0.051]   INDISTINGUISHABLE
    DampedPersistence          +0.111  [-0.072,  0.301]   INDISTINGUISHABLE
    ------------------------------------------------------------------
    Persistence                +0.500  [ 0.297,  0.658]   worse than leader

    16 of 19 compared candidates are indistinguishable from the leader

So the claim from section 35.3 survives the correction that was most likely to
destroy it: at this level of data sparsity the Rashomon set contains a model
with no parameters, and seven months of hold-out cannot separate it from the
best thing in a fifty-five candidate pool. Flat persistence IS separable, so the
record still distinguishes "the anomaly decays" from "it does not" while
refusing to distinguish "a fitted model" from "the decay law".

The point estimate moved by a factor of fifty and the verdict did not, which is
the argument for reporting the interval rather than the margin.

### 36.5 One claim loses its evidence again

Section 35.2 recorded the 1 -> 384 monotonicity result as finally supported.
This run cannot repeat it. The candidate pool is now pinned to the file measured
on 2026-12-02 (section 34's wall-clock fix), and `per-lead-band-1h+anchor` is
over budget for every learner in it, so the 384-model column is absent:

    models to maintain      1      16      64     384
    best select RMSE     1.609   1.874   1.875     --
    best holdout RMSE    1.897   2.044   2.045     --

What the run does support is weaker than section 35.2 claimed and worth stating
exactly: one fitted object beats sixteen, and sixteen is indistinguishable from
sixty-four to three decimals. "Monotonically worse" is not shown; "no better,
and sixteen times the maintenance" is.

Section 31.3 recorded the same gap for the same reason. It is a cost guard
working as designed, not a defect, and the honest form of the claim is the one
above until somebody pays for the sweep.

### 36.6 What a reader should take from sections 29, 31, 32, 35 and 36

Five measurements of one number, each removing something that flattered the
fitted models, and one -- this one -- removing something that flattered the
baseline instead:

    section 29   interim split, two winter months          margin 2.7x
    section 31   bench's own windows, own row sets         margin 1.33x
    section 32   paired bootstrap on that                  not separable
    section 35   bench's own windows, common rows          margin 0.005
    section 36   split origins, unleaked reference         margin 0.274, still
                                                           not separable

Four of the five corrections moved the point estimate. None moved the verdict.

## 37. "Not measured" and "measured at nothing" were the same value (2026-12-14)

Review finding H1. A maintainability metric that could not divide returned NaN,
and NaN is an abstention everywhere downstream: the axis average renormalises
over the metrics a candidate actually carries, so the candidate's score is
redistributed onto whatever is left. A model that failed completely was handed
that redistribution as a reward.

Both ratio metrics had the shape:

    drift_robustness      = skill(last month) / skill(first month)
    input_loss_robustness = skill(worst feed dropped) / skill(all feeds)

and both returned NaN when the denominator was not positive. "The model had no
skill to begin with, so we cannot express what it retained as a fraction" is
arithmetically true and operationally backwards. The honest answer is 0.0 --
*it retained none of it* -- and that is a measurement, not a gap.

    NaN  =  we did not look
    0.0  =  we looked, and the answer is none

### 37.1 The threshold is not zero

`scores[0] <= 0` alone was not enough. The appliances bench's entire top eight
survived it: every one had a first-month skill fractionally above zero and a
drift score fractionally below one. A denominator of 0.004 does not make the
ratio meaningful, it makes it loud.

`MIN_INITIAL_SKILL = 0.05` is the floor instead. It is not tuned to that bench:
it is a tenth of the level the paper treats as the boundary of a usable model,
and it is the same conclusion the declared acceptance threshold reaches
independently -- no appliances candidate comes within 70% of the manifest's
4,900 Wh^2. Two gates agreeing is the reason to believe the number; being
convenient is not.

The sign guard stays separate from the magnitude guard and is not reachable by a
caller: `max(0.0, ...)`. They are not the same check. The magnitude floor is a
judgement about information; the sign guard is what keeps the denominator
finite, and passing `min_initial_skill=-1.0` used to raise ZeroDivisionError on
a model scoring exactly 0.000.

### 37.2 A third path the finding did not name

`drift_robustness` built its own hour-of-year climatology and scored against
that, while every accuracy metric on the same candidate scored against the
reference the manifest declares. Two axes, two baselines, and no mention of it
anywhere -- so a published `drift_robustness` of 1.000 could mean "stable
against a baseline this project never chose".

On the appliances bench, whose declared reference is a weekday-hour profile, the
top candidate held `level_skill` 0.001 against that profile and
`drift_robustness` exactly 1.000 against the climatology built inside the
metric. The dataset is four and a half months long, so an hour-of-year
climatology has almost no year to key on; beating it is easy, retaining that is
easy, and the maintainability axis paid for both.

The metric now takes `ref_fn` and uses the bench's own reference when the caller
has one. Script 11 was not passing it and was silently relying on the fallback,
which is how the reservoir bench acquired the same defect without anyone
choosing it.

### 37.3 Measured on the published reservoir bench

Regenerating `bench.json` from the fixed code, against the payload it replaced:

    simulation half, 416 candidates

                              NaN before   NaN after   newly measured
    drift_robustness             193           0            193
    input_loss_robustness        161           0            161

    every one of the 193 new values is exactly 0.0000
    every one of the 161 new values is exactly 0.0000

Not approximately. The distribution of newly-measured values has min, median and
max all 0.0 on both metrics. Forty-six per cent of the field was abstaining from
a maintainability metric whose honest answer was the worst score available.

Accuracy was untouched -- `level_skill`, `shape_skill`, `tail_skill`,
`dependency_surface`, `feature_attribution`, `structural_transparency` and
`reproducibility` are identical for all 416 candidates, to the stored precision,
which is the control this comparison needed.

### 37.4 What it did to the reservoir ranking, and why that is the finding

Replicating the dashboard's own `scoreAll` at default weights:

    ranked candidates        255 before, 255 after
    top ten                  identical, same order, same scores to 4 dp
    of 255 commonly ranked   220 unmoved, 35 moved
    largest move             RandomForest . final_temp_res_met . ma336 . right
                             238 -> 251

Every mover sits below rank 216. The explanation is that the two gates overlap
almost completely:

    newly measured on drift_robustness          193
      already excluded by the accuracy floor    161
      reaching the ranking                       32

    newly measured on input_loss_robustness     161
      reaching the ranking                        0

On this bench the accuracy floor was already catching the models the abstention
bug rewarded. That is luck, not design -- the floor asks "is it better than the
reference?" and the metric asks "does it stay that way?", and nothing guarantees
the answers coincide. On the appliances bench, where the floor is much lower
relative to the field, they do not, and that is where the finding bites.

The useful form of this result is not "H1 did not matter". It is that a defect
can be real, large and measurable in the payload while leaving the headline
unchanged, and the only way to know which you have is to regenerate and diff.

## 38. The sensor-burden axis was counting columns (2026-12-14)

Review finding H2: `dependency_surface` charges every moving-average variant
double, so `with_badge+ma24r` is billed ten sensors for five. The finding names
two causes. There were three, and fixing either of the named two alone would
have changed nothing.

### 38.1 The registry was describing a protocol the plugin does not satisfy

`distinct_sensors` was declared `kind: "model"`, which in this package means
`f(model, X, y, ref, **params)`. It has never seen a model -- it takes a list of
column names. Nothing could call it generically, and nothing did: the runner's
`_custom_metrics` skips every `builtin:` plugin, and `score_candidate`
substituted `len(cols)` instead.

All three shipped manifests declare `builtin:distinct_sensors`. None of them
ever ran it. A calling convention that nothing honours is a comment.

The fix is a fifth kind, `features`, taking `f(feature_names, **params)`, and a
resolver that finds and calls them. Third-party plugins get the same door.

### 38.2 The fold was aimed at a name nothing carries

`distinct_sensors` stripped a bare `_ma`, `_sin` or `_cos` suffix.
`transforms.add_moving_averages` has written `_ma{window}{align[0]}` --
`_ma24r`, `_ma168r` -- for as long as it has existed. Wired up exactly as it
was, the metric would still have folded nothing on any bench in this repository.

Two pieces of code formatted that tag separately, a few lines apart, and agreed
by inspection. `transforms.ma_tag` is now the one definition and
`strip_engineered` is its declared inverse.

### 38.3 There was no record of what came from where

`expand` knows precisely which column it computed from which sensor, and threw
it away. It now records `feature_origins` on the frame it returns, and the
runner passes that map to any `features` metric that asks for it by name.

Inspecting the signature beats catching `TypeError`, which cannot tell a wrong
call from a plugin raising one of its own.

### 38.4 A record and a naming convention are not the same kind of evidence

Passing `origins` -- *even an empty map* -- switches the name rule off entirely.
`origins=None` means no record exists, and only then is the convention inverted.

This is the one decision in the fix that is not forced. A site may genuinely own
a sensor called `pump_ma12r`; folding it into a `pump` that does not exist
invents a saving on the axis an operator reads as money. Where a record exists
it is authoritative, because it is a fact about what this code did. Where none
exists the naming rule is a guess, clearly labelled as one, and it is the path
every feature list predating `expand` takes -- the reservoir pipeline included.

An earlier draft fell back to the name rule for any column absent from the map,
which made the map advisory rather than authoritative and made the two paths
indistinguishable in a test. That is the bug this subsection exists to prevent
recurring.

### 38.5 Measured

    building, with_badge+ma24r      10 -> 5     (the reviewer's example)
    building, all+ma*               14 -> 7
    building, weather_only+ma*       6 -> 3
    building, weather_schedule+ma*   8 -> 4
    appliances, indoor_decoys+ma*   52 -> 26
    appliances, indoor_only+ma*     36 -> 18
    appliances, indoor_weather+ma*  48 -> 24
    appliances, weather_only+ma*    12 -> 6

Eight of twelve feature sets change on each example bench; the four unsmoothed
sets are unaffected, as they should be.

The reservoir and forecast halves do not move at all: 0 of 416 simulation
candidates and 0 of 55 forecast candidates change, because no reservoir column
name matches the fold. That is what made it safe to land this fix while a
regeneration of the reservoir half was running.

`dependency_surface` is the only metric in this project normalised against the
pool rather than against a native [0,1] scale, so halving it does not halve a
score -- it rescales every candidate's burden. The ranking consequences are
therefore not proportional to the change in the count, and are recorded with the
example benches rather than here.

### 38.6 The whitelist that lived in three places

Adding `features` broke `tests/test_manifests.py` and
`framework/verify_examples.py`, which each carried their own copy of the valid-
kind tuple. The resolver had the third. A list of valid values kept in three
places is a list of valid values in none; it is now `registry.METRIC_KINDS` and
all three read it.

This was not in the review. It is the kind of defect a review finds only by
accident, and the kind a fix finds immediately.
## 39. The runner never built a Rashomon set (2026-12-14)

Review finding C1, and the most embarrassing of the set: the object this
project is named after was not being constructed.

`cli.py` did not import `rashomon.sets`. The runner fitted every candidate,
ranked every candidate, and shipped `evaluation.acceptance` straight to the
export payload and the page header, where it rendered as a requirement that had
been applied. It had not been applied to anything.

On the shipped appliances manifest no candidate came within reach of the
declared 4,900 Wh^2 -- the best was about 8,300 -- and all 132 were ranked
anyway, beneath a header announcing the threshold every one of them missed. A
number displayed beside a leaderboard it does not filter is worse than an absent
one, because the reader has no way to tell which it is.

### 39.1 Two Rashomon sets, and this project uses the second

    rashomon_set     R = { f : L(f) <= L(f_hat) + eps }     anchored to the pool
    acceptance_set   R = { f : L(f) <= acceptance }         anchored to the domain

The first is the statistical object from Semenova, Rudin and Parr, and it is
what `sets.rashomon_set` has always computed. The second is the operational one
this project's own module docstring argues for -- *every model that meets the
requirement* -- and it is the form a manifest actually declares. The runner had
neither.

The distinction matters most when the pool is bad. A tolerance anchored to the
best model always returns a non-empty set, however poor the best model is; a
tolerance anchored to the domain can return nothing, and *nothing* is the
correct and useful answer on the appliances bench.

### 39.2 An empty set is reported, not enforced

Three cases, and the third carries the design decision:

* nothing declared -- no gate, the report says so, the full field is ranked.
* some candidates meet it -- they are the Rashomon set, and `|R(F)|/|F|` goes
  in the report. That ratio is the quantity the entire selection argument turns
  on and the general runner had never once computed it.
* NONE meets it -- reported as an empty set, loudly, and *nothing is marked
  ineligible*. Excluding all 132 rows would leave the caller an empty table,
  which reads as a broken page rather than as the finding it is. The honest
  answer is "no model here meets the stated requirement, so the selection
  question does not arise -- and here is the field anyway, clearly labelled".

A candidate whose loss was never measured stays in. A measurement not taken is
not evidence of failure; the accuracy floor follows the same rule for the same
reason.

### 39.3 The gate exists twice, deliberately

The page re-ranks on every slider move and computes its own eligibility. A gate
applied only in Python is undone by the first drag of a weight, and Guntersville's
`bench.json` carries no `overall_score` for the page to fall back on. So
`20-ranking.js` applies the same threshold, and honours the exporter's
`applied` flag rather than re-deciding the empty case -- two places making the
same call from one recorded decision, rather than two places deciding.

### 39.4 Lowering the building example's bar was a judgement

The building manifest declared `acceptance: 64.0` -- an 8 kW RMSE -- set when
the synthetic load was fully explained by weather and a fixed weekly schedule.
It is not any more: actual headcount now departs from the published schedule day
by day, and nothing but the door badge measures that departure.

Measured over the bench's 132 candidates, 64.0 admits six, and all six carry
`badge_count`. Switching the gate on at that level would hand the bench to the
trap model by arithmetic alone and leave the three axes nothing to decide --
the precise opposite of what the example exists to demonstrate.

It is now 100.0: a 10 kW RMSE, about 9% of the 111 kW mean load, and the
smallest round value the best badge-free candidate clears
(`weather_schedule / HistGradientBoosting`, 78.3 kW^2 = 8.85 kW RMSE). It still
rejects 112 of 132 and still rejects the whole `weather_only` family outright,
whose best is 501 kW^2 -- a 22 kW RMSE. The bar does work rather than waving
everything through.

This is the one change in the review response that moves a number because of
what it would otherwise have shown, and it is worth being explicit about the
reasoning. The threshold is an operating tolerance and the right way to set one
is from the domain, not the leaderboard. What changed in the domain is real and
stated in the generator: the schedule stopped being the whole story. A tolerance
that no honest answer can clear is not a tolerance, it is a filter for one
sensor -- and on a bench built to show that the cheapest adequate model wins,
that filter would have been the finding.

## 40. What the R originals assume about the machine they run on (2026-12-15)

Two properties of `R_original/` that a reader reproducing the study will hit
immediately, and that the port silently fixed without ever writing down.

**Three mutually incompatible working directories.** Each script begins by
`setwd`-ing somewhere under the author's home:

| script | `setwd` |
|---|---|
| `GuntersvilleReconstruction.R` | `~/Thesis/GuntersvilleReconstruction/inputs` |
| `GuntersvillePrediction.R` | `~/GuntersvillePrediction/inputs` |
| `ReconstructionValidation.R` | `~/GuntersvilleReconstruction/Validation/inputs` |

These cannot all be satisfied by one checkout. `GuntersvilleReconstruction`
appears both under `~/Thesis/` and directly under `~/`, so the reconstruction
and its own validation script expect the same directory name in two different
parents. Whatever layout the work was actually done in, it is not the one the
three scripts describe between them, and nothing in the repository records
which was real.

The port takes its root from `RASHOMON_DATA_ROOT` in the environment, read
once in `guntersville.config`, with the data kept outside the repository
entirely. That is not a better path; it is a path the reader can set.

**A constant tuned to one dataset, with the tuning admitted in the comment.**
`GuntersvilleReconstruction.R:216`:

```r
num_var <- ncol(train_sim)-3 # maximum value without errors in any resamples
```

`num_var` caps the number of predictors offered to the search. The value is
`ncol - 3`, and the comment says plainly what it is: the largest number that
did not error on *these* resamples. It is not a modelling choice derived from
the problem -- it is the point at which a particular dataset stopped throwing,
recorded as though it were a parameter.

On data with a different column count or different collinearity it is either
too permissive (the errors return) or too strict (predictors are withheld for
no reason), and in both cases silently.

The port has no counterpart, because it does not sweep `nvmax` at all. Where
the original asked `leaps` for the best subset of each size up to a number
that happened not to crash, the port enumerates NAMED feature sets -- declared
in the manifest, or produced by `guntersville.autosearch.greedy_feature_search`
with an explicit `max_features` -- and fits one model per (feature set,
family). The subset is a thing with a name that appears on the bench rather
than an index into a sweep, which is what lets a candidate's inputs be
reported at all. `greedy_feature_search` is explicitly "deliberately greedy
and cheap... not to solve subset selection optimally", so this is a change of
method and not merely of bookkeeping.

Neither of these is a defect in the original's *results*. They are defects in
its reproducibility, which is a different property and the one a port exists
to supply.

## 41. The manifest's forecast half had nobody to answer it (2026-12-15)

Review finding M7. `framework/examples/guntersville.yaml` has declared

    forecast:
      inputs:
        source: adapter

since the first commit that carried a forecast block. That line tells
`cli.run_forecast` to call `forecast_frame()` on the datasource. No adapter
had such a method. The runner printed a line saying so and returned, and the
forecast half of the shipped reservoir manifest scored **0 of 24 candidates**
-- twelve learner cards against two architectures -- for the life of the file.

Nothing failed, and that is the part worth keeping. The manifest parsed. The
schema validated it. `verify_examples.py` reported that all three examples
held together. The forecast block ran no candidates and said so in one line
among many. A check that passes tells you only about what it checks, and
nothing here checked that a declared branch had anyone to answer it.

### 41.1 The method was absent from the contract, not just the adapter

`forecast_frame` was read by the runner and declared nowhere. It was not in
`rashomon.protocols.DataSource`, so an adapter author reading the protocol to
find out what they had to implement would not have learned that this method
exists, and a conforming adapter was one the runner could not use for the
forecast half.

That is why this survived: it was not an adapter forgetting a method, it was
a method with no contract. The protocol now declares it, marked OPTIONAL --
only a record with a forecast archive can answer it -- with the column
specification the runner relies on.

### 41.2 What makes it a forecast frame rather than the record reindexed

The frame is one row per `(analysis_time, lead_hour)`, and the distinction
that matters is in the features:

    TA, TD, RW     the GFS FORECAST at that lead, carrying the forecast's
                   own error, which grows with lead
    TW             the gage observation that verifies the row
    anchor_obs     the gage reading at the ORIGIN -- known at issue time

Training on this is bias-correcting real issued forecasts. Substituting the
observation record reindexed onto the same `(origin, lead)` grid would be
easy to do, would run without complaint, and would measure a different and
much easier problem. That is the whole reason `inputs.source` is a manifest
decision rather than an implementation detail.

### 41.3 Three further defects found on the way to making it run

None of these was the review's finding. Each was in the path between the
manifest and the first scored row, and each is probed in
`tests/test_adapter_forecast_contract.py` rather than merely described.

**`describe()` returned the literal `synthetic: False`.** That is a claim
about the CONTENTS of four configured paths, and the adapter never looks at
them. A plausible stand-in written to the same filenames loads identically,
and every run on it would have been published as the TVA gage record. The
value is now whatever the caller declared -- `None` when nobody did -- and
`describe()` publishes a SHA-256 per file beside it. A digest cannot prove a
record is genuine; nothing can. It makes two runs comparable and makes a
substitution visible afterwards, which is the difference between a claim and
a checkable claim. Four files, 27 MB, 0.03 s.

**`adapter_params: {root: data/}` was passed, stored and ignored.** The
comment beside the parameter promised that a caller passing a root the
adapter could not honour would be told so, because "being told so is
better than being quietly ignored". Nothing told anyone. The value was assigned to `self.root` and never read
again -- `describe()` did not even report it, so it was not recorded for
provenance either. There is no per-instance root to honour: every path comes
from `guntersville.config`, which reads `RASHOMON_DATA_ROOT` once at import.
An unhonourable root is now fatal, with a message naming both paths. A root
that silently does nothing is how an analysis ends up reading a record
nobody chose.

**`cli.run_forecast` never passed `score_columns` to `backtest`.** Each
architecture was therefore scored on the rows it personally could use, so a
candidate requiring less of the record bought an easier evaluation set.
`backtest`'s own docstring records what that costs: on the reservoir bench
the recursive family scored 9% more rows than the anchored one, those rows
were easier, and restricting it to the common set moved its RMSE from 1.555
to 1.594 while every anchored model stayed where it was. Scripts 15 and 16
pass the argument. The runner every manifest goes through did not -- so the
framework's own path carried the defect its own docstring exists to warn
about.

It moves no shipped number. In both example manifests every architecture
already declares the same `needs_columns`, so the union equals each. It
decides what happens to the next manifest that mixes two that do not, which
is the only moment the defect was ever visible and the moment nobody would
have been watching.

### 41.4 What the reversion control showed

Ten mechanisms, each undoing one part of the fix, each run against the full
suite. All ten failed a distinct and non-empty set of probes, and the tree
restored clean. Two are worth recording.

Removing `forecast_frame` from the adapter and removing it from the protocol
fail different tests, which is the point: the first is a missing
implementation and the second a missing contract, and before this work both
were true at once.

The manifest mechanism -- putting `root: data/` back -- is blunter than the
others. It trips its own dedicated probe, but it also fails two parametrised
manifest tests, because an unhonourable root is now fatal and the manifest
no longer constructs at all. The probe is real; it is simply less precise
about what it proves than the other nine.

## 42. A recursive forecast that started three hours after it was issued (2026-12-15)

Review finding C2. `roll_within_origin` seeded each trajectory from the first
issued row's OBSERVED target. `RW` is a deaccumulated flux and undefined at
lead 0, so every lead-0 row is dropped by the forcing `dropna`, and the
smallest surviving lead on the real archive is 3. The seed was therefore the
truth three hours AFTER the forecast was issued. No forecaster holds it, so a
score built on it is not a forecast score.

The review measured it directly: adding +5 degC to the lead-3 observation
alone moved autoregressive forecasts by up to 3.3 degC, while persistence did
not move at all. Lead-3 RMSE was 0.078 with the leak and 0.282 seeded
correctly.

The seed now prefers `anchor_obs`, the observation at the origin's own
`analysis_time`. That column already existed, was already built by both frame
builders, and was already what `Anchored`, `OriginAnchored`,
`DampedPersistence` and `Persistence` took their anchor from. The two
recursive architectures were the only ones that never asked for it, and the
only ones needing a seed at all. The lead-0 fallback is kept but restricted to
lead 0, where the target genuinely IS the observation at the origin.
Elsewhere the recursion now refuses rather than guessing, and `backtest` drops
and COUNTS that origin exactly as it does for any other architecture needing
an anchor.

Fixed at the root rather than by passing `initial=` from `backtest`. The bias
corrector also predicts recursively, over a window spanning many origins,
where one scalar seed cannot serve.

### 42.1 What the correction cost

Sixty origins, identical settings on both sides: 25 of 55 candidates move at
lead 3, and every one of them is recursive. Nothing else shifts, which is the
shape the change should have. `rows_verified` is unchanged at 0.9922, so
declaring the anchor cost no coverage.

The full re-score agrees. 23 of 55 candidates move; across all 25 scored
fields not a single non-recursive candidate changes by any amount. Neither
leader changes: Huber/autoregressive still leads selection, 0.39140 ->
0.39244, and `DampedPersistence` still leads the hold-out at 0.33280,
unmoved. The honest seed costs the leader a little at lead 3 -- RMSE 0.1304
-> 0.1477 -- and buys it back beyond lead 24.

### 42.2 Why the leakage probe could not see it

The permutation probe shuffles the target, which destroys the ordering that
makes a look-ahead leak a leak. `test_leakage.py` already carried a test
named `test_the_probe_is_blind_to_lookahead_and_that_is_expected`, naming
this exact blind spot. The four regression tests go directly beneath it, and
were verified to fail against the old code: the anchor says 10 and the old
trace came back `[99, 99, 99]`.

A probe that documents what it cannot see is worth more than one that does
not, but only if something else eventually looks there.

### 42.3 The candidate pool is pinned, not timed

Found while re-scoring. The same script on the same data returned 43
candidates one morning and 55 another, because the pool depended on which
optional learners imported. Axis scores are min-max normalised against the
pool in contention, so a pool that varies silently rescales every candidate
it keeps -- the published numbers were partly a property of the machine that
produced them.

With the pool pinned, the re-run matches the earlier full-configuration run
on every one of 55 candidates x 4 scored fields, bit for bit, on a different
day under a different load: 5 h 26 m against 5 h 13 m.

## 43. Verdicts that were over-confident, and a leader crowned on its own evidence (2026-12-15)

Review finding C5, in four parts.

**The leader was chosen on the window the verdicts are measured on.** `cli.py`,
script 16 and script 19 all picked the leader by hold-out score and then
tested every candidate against it on those same hold-out rows. That is
selection and inference on one sample: the winner of a noisy maximum is
biased upward by construction, so every gap to it is overstated and genuine
ties get called apart. On a null of thirty equally good candidates it ran at
**36% false "distinguishable" against a nominal 5%**; pre-specifying the
leader gives **7%**. It also contradicted the manifest's own declared
protocol, `ranked_on: select, reported_on: test`, and the README's promise
that the test partition is "reported from, never selected on". Script 16
screened its top N on the hold-out too, which is the same peek one step
earlier. Script 19 now refuses rather than falling back when no select trace
exists; a silent fallback would restore exactly this bug.

**By RMSE, not by clipped skill.** `level_skill` is clipped at zero, so a
bench beaten outright by its own reference had every candidate at 0 and
`idxmax` returned row one -- a leader chosen by table order. A raw error has
no floor to collapse onto.

**The block length, and a departure from the prescribed fix.** The review
proposed giving the forecast half the hourly half's floor of 10. Swept
against the null that floor is inert -- 10.0% at floors 1, 2, 3 and 5, and
10.6% at 10 -- so it is not what was broken. The defect was the LAG-1 block
estimator, `-1/log|a1|`, which is right only if the series decays like an
AR(1); the difference of two error series has a slower tail, so the block
came out SHORTER than the correlation it had to span and the resampling
destroyed the dependence a block bootstrap exists to preserve. The forecast
half ran at a block of 2.5 against a correlation time of 5.1. Replacing
lag-1 with Geyer's integrated autocorrelation time takes it from **48% to
10%** on its own.

The floor is not harmless either, which is why it was not simply added for
safety. Applied to ROW-level resampling it spans ten consecutive leads of one
issue and quietly repairs the naive row-wise framing that
`leader_verdicts_by_origin` exists to be contrasted against.

### 43.1 What is still not right

These intervals do not hit 5%. They run at about **10% on 4,000 paired
hours**, against 10-13% and 42-48% before. The residual is a small-sample
property of the block bootstrap rather than a second defect, and it is
recorded here rather than rounded away: a 95% interval that behaves like a
90% one is still over-confident, and anyone reading a "tied" verdict off
this bench should know by how much.

## 44. Three reservoir paths that ranked on the block they reported (2026-12-15)

Review finding C6. `framework.evaluate_candidates` wrote the TEST MSE into the
`loss` column -- the one `rashomon_set`, `pareto_front`, `rashomon_curve` and
`apply_goals` all read. Rashomon membership, the moving-average window, the
feature set and the final ranking were every one of them decided on the block
the winner was then reported on. The sparsity curve, the missing-input
robustness ratio, the uncertainty report and the Shapley attribution were
measured there too, and three of those are ranking weights.

Script 03 did the same in its own code; 04, 06 and 07 read its table and
labelled select numbers as test; script 10 had no select block at all, fitting
on everything before `TEST_START` and ranking all 400-odd candidates on the
test rows. None of them embargoed the centred moving average, so the end of
each partition was built partly from the far side of its boundary. Meanwhile
`autosearch.py` printed "test block never used for any choice".

`loss` is now the select loss everywhere, characterisation is measured on
select, and the test block enters exactly once as `holdout_mse`. Each
partition's trailing edge is embargoed, sized per transformation by
`transforms.embargo_hours` -- the width measured with a step function, plus
`INTERP_MAXGAP`, because `na_approx` interpolates bidirectionally. Leading
edges are untouched: looking back into the previous partition is what a
deployed model does. Gates are on the partitions that BUILD a candidate,
never on the one that reports it.

### 44.1 What honest selection cost

On the 256-candidate assimilation sweep the Rashomon set goes from 160 to 166
of 256, the recommended model from `GPR-linear|final_temp|ma72|center` to
`SVR-linear|final_temp_met|ma72|right`, and the reported test RMSE from
**0.7251 to 0.7803 degC**.

That 0.055 degC is the price, and it is exactly what ranking on the test
block was concealing -- the best candidate on test scores 0.7259. The
winner's whole select-to-test rise is +0.393, but the median rise across the
field is +0.292, so only **+0.101 is the winner's curse**; reporting the
whole rise as bias would overstate it nearly fourfold, the error script 11
already documents for the forecast bench. Both the framework and script 03
now print that decomposition after the choice, where it cannot influence it.

The three standard goals used to pick the same model and now pick three
different ones. `loss` carries 25-70% of the weight in every goal, and the
test-set argmin was far enough ahead on that axis to dominate the others:
goal-directed selection could not function while the accuracy axis was
measured on the block that chose the winner.

### 44.2 The probe had to be a different shape

Permutation cannot see this. Shuffling the target leaves the leak in place,
because the leak is not in the data but in WHICH NUMBER the code ranked on.
So `test_leakage.py` asks directly: run the same search twice against two
DIFFERENT test blocks and require every column that decides anything to come
out bit-identical. Reinstating the old code fails both new probes, and a
control asserts the two reported columns DO move -- without which the probe
would pass on an empty frame.

### 44.3 Two results of section 11 did not survive re-measurement

The parsimony headline -- ten depth temperatures beating the 23-variable
expert selection, 0.725 to 0.765 -- was an artefact of ranking on test. On
select the expert set wins by 0.096, and on the hold-out they tie to three
decimals. GPR is no longer the Pareto sweet spot either: PCR is simpler AND
better on select on both feature sets, and GPR won only where it was not
judged.

What survives: the depth string is necessary, and the reservoir variables buy
nothing. One result strengthened -- specification burden used to leave the
ranking unchanged and now separates a 29,518-value SVR from a 15-value GP,
which is a better argument for the axis than one that never moves.

### 44.4 Two bugs found on the way

`rashomon_curve` raised `KeyError: nan` the first time the sweep ranked on
select: SVR has no hat matrix, so `effective_dof` is NaN, and at epsilon zero
the admitted set was that model alone -- `idxmin` on an all-NA column returns
NaN. It stayed hidden while the best candidate happened to be a Gaussian
process. `tests/test_sets.py` is new: `sets.py`, the namesake of the project,
had no tests at all.

Script 07 died on import against `availability` functions that had moved onto
`DataInventory` (finding M3), and was fixed because it blocked verifying this
change in that file.

## 45. The building example's trap model won the bench built to reject it (2026-12-15)

Review finding C4, and the most embarrassing kind of defect in a teaching
example: the thing it exists to demonstrate did not happen, and its prose
asserted that it did.

The example ships `badge_count`, a door-badge reader that is genuinely
informative and then stops meaning what it meant. The point is to show what a
leaderboard cannot: that the most accurate model is sometimes the wrong one.
Two things have to hold for that to be worth anything, and neither did.

**The sensor has to add something.** It was `180 * occupied + noise` -- a
noisy copy of a column sitting in the same feature set. The two sets the
example means to separate were separated by nothing, and the measured
accuracy gap, 0.318 against 0.315, was noise read as a result.

**The break has to fall where the ranking looks.** `drift_robustness` is
measured on the window the ranking reads, which is `select`. The break was at
2023-10-01, inside the HELD-OUT window, so every ranked row saw an intact
sensor. Ranked drift came out identical to five decimals -- 0.99655 for both
`with_badge` and `weather_schedule` -- and `ExtraTrees - with_badge` won 132
candidates outright, its error doubling on hold-out (5.61 against 2.87 kW
RMSE for the second-ranked `ExtraTrees - weather_schedule`).

Neither defect is visible from reading the example's prose, which asserted
both properties confidently. Both are visible from measuring, so
`tests/test_building_example.py` measures them.

The docstring table in `framework/examples/building/sources.py` matched the
run only as hold-out family means, while the ranking reads selection -- so
its overall scores and its winner did not reproduce. It is restated from an
actual run, and section 39.4 records the one threshold that moved as a
judgement call rather than a correction.

## 46. Settings the manifest declared and nothing read (2026-12-15)

Review finding H3. Eight manifest controls were parsed, carried, sometimes
reported, and never acted on:

    metric `weight:`        parsed onto MetricSpec, read by nothing
    builtin `params:`       never reached a call
    `common_rows`           reported in the payload, enforced nowhere
    `valid_range`           parsed onto the Manifest, passed nowhere
    `gap_policy`            two values offered, one implemented
    `bootstrap.unit`        three values offered, one implemented
    top-level `reference:`  a `builtin:` prefix silently became climatology
    window order            compared as STRINGS

Inert configuration is worse than absent configuration, because it looks like
a control that has been used. A reader who sets `weight: 2.0` on
`peak_window_skill` and sees the run finish has every reason to believe the
weight applied; nothing in the output says otherwise, and the number it would
have changed is not printed either.

One of these is sharper than the rest. `builtin` metric `params:` did not
merely go unread -- they had never matched a signature, so routing them
through unchanged would have raised a `TypeError` on all three shipped
examples. The configuration was not just ignored; it had never been capable
of working, which is only possible if nobody had ever tried it.

`shape_skill window_hours: 24` ran as 168 rows. `gap_policy` and
`bootstrap.unit` each advertised choices that resolved to one implementation.
And window order compared ISO date strings, which happens to sort correctly
and happens to be the reason nobody noticed.

Every mechanism is probed separately in `tests/test_inert_settings.py`,
because they share a finding and nothing else.

## 47. Three scores for quantities nobody had measured (2026-12-15)

Review findings H4, H5 and H7. One disease: a value that could not be
measured was given one anyway, and the axis normalisation then treated the
invention as evidence. This is finding H1 in different clothes, and it is
worth recording that it recurred three more times after H1 was fixed.

### 47.1 Interval calibration saturated, and rewarded the useless band

`interval_calibration` scored coverage at a SINGLE nominal level, and
coverage at one level cannot see past the point where a band covers
everything. A band twice too wide and a band a thousand times too wide both
cover 100% of the window, so both scored **0.947** -- because the entire
over-wide failure mode had to fit in the 0.05 of coverage lying above a
nominal of 0.95. Every over-wide band, however absurd, landed in the top 5%
of the scale, and one 1000x too wide beat a band 20% too narrow at 0.929.
The band that is useless outranked the band that is merely wrong.

A band honest at 95% is also honest at 50% and at 10%, and an over-wide one
fails those at once: a band twice too wide covers 20% of the window at a
nominal 10%. The score is now the mean absolute distance between the coverage
curve and the diagonal over nineteen levels. The question did not change; it
is asked where the answer is still informative.

`include_noise` now defaults True for the same reason. A 95% band is a claim
about where the next OBSERVATION falls, and only the predictive band makes
it; the latent band describes the mean function, is narrow by construction
with a few thousand training rows, and was never meant to contain
observations.

### 47.2 Not knowing outranked knowing

`structural_transparency` substituted a thrift of 0.5 when effective degrees
of freedom were unavailable. The substitution was worth more than any thrift
a real model could earn, so **every SVR-linear scored 0.80 against an OLS
fit's 0.60** -- the model that could not report its complexity beat the model
that could, on an axis measuring how legible a model is.

Two smaller errors sat beside it. The linear GP's effective dof omitted the
intercept, crediting it with spending one parameter fewer than the OLS it
converges to. And it read the DECLARED `var`, which may be the string `"ml"`,
instead of the fitted `var_`, so a maximum-likelihood GP crashed the card
outright.

### 47.3 The uncertainty that was the whole argument

`predict_with_missing` integrates a missing input out of a dot-product GP in
closed form, and the interval it returns IS the operational argument for the
linear kernel: the model is supposed to say it knows less. Measured against
Monte Carlo over `p(x_m | x_o)`, the reported sd was out by up to **80%** --
too narrow by a factor of five marginalising over the prior, too wide by half
marginalising conditionally.

Three errors, all in the variance; the mean was always right.

  1. the input-loss term was multiplied by `amplitude_`. The GP's latent
     variance and noise are expressed per unit of prior amplitude;
     `w' Cov[x_m|x_o] w` is not, because `w` already maps standardised x to
     standardised y. Harmless while amplitude was pinned at 1, a silent
     shrinkage once it was fitted.
  2. the conditional branch corrected the MEAN to `E[x_m|x_o]` and then
     computed the variance with the missing columns still at zero -- one
     call reporting a prediction at one point and its uncertainty at another.
  3. `E[v(x)]` was taken as `v(E[x])`. The latent variance is a quadratic
     form, so marginalising owes a `trace(M_mm Cov)` term that evaluating at
     any single point cannot produce. It was absent.

No published score moves, because `input_loss_robustness` takes the mean and
discards the sd. That is exactly why it survived: the only consumer looked at
the one part that was right.

## 48. Two R-parity defects, both in the compatibility layer (2026-12-15)

Review findings H6 and H8. Both sit in the modules whose entire purpose is to
not diverge from R, which is the only place a parity defect can hide
indefinitely -- nothing downstream is watching a layer that exists to be
invisible.

### 48.1 `na_approx` refilled the gaps `maxgap` exists to keep

zoo builds the FULLY filled series -- interpolated and rule-extrapolated --
and then masks back to NA every run of the ORIGINAL longer than `maxgap`.
The port did it the other way round: it applied the maxgap mask and then ran
`ffill().bfill()`, beneath a comment asserting that `rule=2` "only extends
the ends". It does not; it fills every remaining NA, so it refilled the long
interior runs the mask had just protected, holding the last observed value
flat.

On this project's own record that combination is `load_depth_temps`, which
NaNs the hand-identified bad-sensor windows and then calls exactly it.
Measured: every depth column came back with **ZERO NaN and flat runs up to
600 rows**. A three-week sensor outage was delivered as a constant
temperature that no downstream coverage check could distinguish from a
reading.

Expectations are verbatim from zoo 1.8.15, and
`test_the_baked_table_still_matches_real_zoo` regenerates them wherever
Rscript is installed, so the table cannot drift from the library it claims
to copy.

### 48.2 kernlab stops scaling EVERYTHING when one column is constant

The port read kernlab's rule as "skip the column you cannot scale", which is
the reasonable reading. The library does something else:

    if (any(co <- !sapply(x[, scaled, drop = FALSE], var))) {
        warning(... "constant. Cannot scale data.")
        scale <- rep(FALSE, ncol(x))
    }

`rep(FALSE, ncol(x))` is every column -- and y with them. So the GP loses its
intercept and the SVR's epsilon and C act on raw degC rather than standard
deviations.

On the synthetic data the spill columns are all zero within the training
window, so **5 of 8 feature sets differed from R**: GP test RMSE off by up to
0.25 degC, SVM by up to 1.0 degC, partly through a different effective C.

This is pinned twice on purpose. `test_constant_columns.py` holds the
BEHAVIOUR the rule implies; `test_kernlab_parity.py` holds the NUMBERS
kernlab 0.9.33 actually produced under R 4.6.2, so the rule cannot be
re-read later without the arithmetic noticing. kernlab is not a test
dependency, so the fitted values are baked in from a generated design.

## 49. A fresh clone, a documented date format, and six broken scripts (2026-12-15)

Review findings M1, M2 and M3. Nothing here changes a result. All three are
defects in whether anyone else can run this at all, which is the property a
port exists to supply.

### 49.1 `SystemExit` is not an `Exception`, and two guards depended on it being one

The adapters announce absent data by raising `SystemExit`, deliberately, so
the CLI stops with a sentence a reader can act on rather than a traceback
ending in a CSV filename they have never heard of. But `SystemExit` derives
from `BaseException` precisely so that `except Exception` cannot swallow a
process exit.

So `conftest.has_data`, written to make the data-gated tests skip, let the
exit sail through and a fresh clone opened with three red tests. And
`verify_examples.py`, whose SKIP branch names `guntersville-taildeck` as
optional, died on the FIRST example and never reached the two that do run --
while printing a message recommending that they be run.

The third part of M1 was a test that could not fail:
`test_apply_embargo_takes_from_the_earlier_side` compared an expression with
itself. Rather than fix the line,
`test_no_assertion_compares_an_expression_with_itself` now checks the whole
suite for the shape.

### 49.2 A CSV built to the documentation loaded zero rows

`docs/DATA.md` gave the format as `M/D/YYYY H:MM`. `rcompat.mdy_hm` parsed
`%m/%d/%y %H:%M` -- a two-digit year -- with `errors="coerce"`. A file built
to the page therefore coerced EVERY row to `NaT`, the loaders dropped every
unparseable row as designed, and the result was **0 of 7,907 rows, with no
error and no warning**. The code was right about the record, which does carry
a two-digit year. The page was wrong, and the silence made it expensive.

The underlying problem is that `errors="coerce"` flattens two different
things into one `NaT`: a format mismatch, which is always a mistake and is
now reported, and a nonexistent local time -- the 02:00 hour on the
spring-forward date -- which is deliberate, documented and relied on by the R
scripts, and stays silent. Separating them is what makes the first reportable
without breaking the second. On the four real files: 338,278 rows, 0 format
failures, and 13 + 13 + 13 + 1 nonexistent local times.

### 49.3 Six scripts, three classes of breakage

Three of the review's six were already fixed when this was written (07's
moved functions, `run_gfs_pass.ps1`'s renamed target, script 00's output
path). The other three:

  * `tune.py` imported `guntersville.models`, which has not existed since the
    estimators moved into the framework package. Only a stale `.pyc` was left
    behind, so it read as a live module; script 02 died at its first PCR fit.
  * script 02 then reached its last line and exited 1 anyway, because nothing
    creates `OUTPUT_DIR` on a checkout that has never run.
  * `check_preprocess_parity.py` printed MISMATCH and exited 0, so nothing
    calling it could tell parity from failure.
  * script 18's template is a `.docx`, and `.gitignore` swallows `*.docx`, so
    it was never committed and the script could not run for anyone. The
    blanket rule now carries an exception for that one filename -- but the
    template is someone else's document and is still not in the repository,
    so the script also had to stop requiring it. It fills the sheet when the
    template is there and emits the same answers as a plain document when it
    is not. Un-ignoring a file nobody has does not make a script runnable.

These are pinned by the CLASS of defect rather than the instance: every
script's imports must resolve, every relative import in the package must
point at a module that exists, and every script writing to `OUTPUT_DIR` must
create it. That is what would have caught all three.

## 50. Forecast mechanics: an uneven grid, skipped refits, and a design chosen from one month (2026-12-15)

Review finding M4. Three defects of one shape -- a quantity the caller ASKED
for that the code quietly delivered something else for, while still reporting
the asked-for value back.

`operational_origins` spaced origins by `t.hour % interval == 0`, a rule that
restarts at every midnight. It is an even grid only when the interval divides
24. A 7-hour cadence ran 0, 7, 14, 21, 0 -- a 3-hour gap once a day -- and
every interval above 24 h collapsed to daily, so a 72-hour cadence was scored
at 24.

`backtest` chose refit origins by POSITION in the origins list, so a refit due
at an origin that then dropped out did not happen at the next origin either;
it happened at the next multiple. Where dropouts are periodic -- a forecast
archive missing one cycle a day -- the refits stop entirely. Measured: **one
fit covering all 164 remaining origins**, while the result still reported a
four-origin cadence.

Script 14 took `origins[:cap]` -- the EARLIEST cap origins -- so the design
was chosen from the front of the record: **120 of 943 eligible, 29 days of
one season against 235 days and eight months available.** This is the defect whose
consequences section 54 measures: re-run on origins that span the record, the
search reverses its own answer about the training window.

And one found on the way: `--synthetic`, the mode the script's own docstring
offers for "checking the wiring", crashed for every anchored architecture,
because the generated frame carried no `anchor_obs` column.

## 51. What the two clock changes did to the record (2026-12-15)

Review finding M5. Three defects, all around daylight saving, all silent.

**The repeated autumn hour went the wrong way.** `rcompat.mdy_hm` is the port
of `lubridate::mdy_hm` and exists so the parity scripts mean something. It
passed `ambiguous=True` -- pandas for "take the DST reading", the FIRST pass
through the repeated hour -- and its docstring asserted that was lubridate's
choice. Measured against lubridate 1.9.5 under R 4.6.2, it is the second:

    mdy_hm("11/6/2022 1:00", tz="America/Chicago")
      lubridate -> 2022-11-06 01:00:00 CST, epoch 1667718000
      this code -> 2022-11-06 01:00:00 CDT, epoch 1667714400

One hour, one row per autumn, inside the one module whose whole job is to not
diverge.

**A repeated hour multiplies through the joins, and nothing said so.** Both
passes carry the same wall-clock label, so both resolve to one instant -- in
lubridate too. The loggers write the label twice, so the key is duplicated in
every source at once, and `merge_sources` performs three inner joins on it:
2 -> 4 -> 8 -> 16 rows at a single timestamp, none of which `na.omit`
removes. Verified in R: 4 rows in, 18 out, 16 at the repeated instant. That
is what the original analysis did, so it is kept and REPORTED rather than
quietly fixed.

**The spring-forward hour was stacked, not dropped.** The appliances file's
naive labels run straight through 2016-03-27, including six -- 02:00 to 02:50
-- that do not exist in Europe/Brussels. `nonexistent="shift_forward"` mapped
all six onto 03:00, where a real row already sat: seven rows on one instant,
19,735 rows across 19,729 timestamps, and a ten-minute step the module
docstring still called unbroken.

The zone is right, which was worth checking, because labels running through a
transition is exactly what a DST-ignoring logger produces. Fitting a 24-hour
harmonic to outdoor temperature over the fourteen days either side puts the
daily peak at 15.18 h UTC before and 14.86 h after under Europe/Brussels,
against +0.69 h of movement under a fixed UTC+1. The sun does not move an
hour in a day.

## 52. Two acceptance thresholds, so two Rashomon sets (2026-12-15)

Review finding M8. `guntersville.config.MSE_ACCEPTANCE` is 1.5 degC^2 -- the
study's own criterion, and the one the R original filters on
(`GuntersvilleReconstruction.R:248`, which filters `MSE-Test <= 1.5`). Six
scripts read it: 03, 04, 06, 07, 08, 09, and 11 as a fallback.

`framework/examples/guntersville.yaml` said `acceptance: 1.0`, and had since
the first commit. So the scripts and the manifest runner built two different
Rashomon sets from one record, and the dashboard published the narrower one
--  **166 of 256 candidates against 160** -- without either number being
wrong anywhere it was read. That is the characteristic cost of writing a
constant twice: both sites are internally consistent and the disagreement is
only visible from outside both.

A manifest is YAML and cannot read a Python constant, so the two cannot be
collapsed into one declaration.
`tests/test_acceptance_is_one_number.py` holds them together instead, and
also checks that no script re-types the value as a literal.

### 52.1 A coincidence worth naming, because it nearly corroborated the wrong thing

The figures `160` and `166` of 256 appear TWICE in this response, for
unrelated reasons, and they are not the same measurement.

  * section 44.1 (finding C6): the Rashomon set grows 160 -> 166 when the
    sweep stops ranking on the test block. Both figures are at threshold 1.5.
  * here (finding M8): the Rashomon set is 160 at threshold 1.0 and 166 at
    1.5, on one ranking.

An earlier draft of this section cited the table in section 11 as
corroboration for the M8 measurement. It is not: that table is a
before-and-after of the C6 fix with the threshold held at 1.5 throughout.
The agreement is arithmetic coincidence on a 256-candidate field, and
treating it as confirmation would have been a false check of exactly the
kind this response keeps finding elsewhere.

`docs/AUDIT.md` section 5's dependent counts -- "40 inside, 11 outside, 1
straddles" -- were measured at 1.0 and were marked pending rather than
rescaled, for the same reason. Section 56 measures them: 44 / 0 / 3 of 47 at
1.5, on a population the threshold change itself moved. Rescaling would have
produced neither the numbers nor the reason they differ.

## 53. One model, filed eleven times (2026-12-15)

Review finding M6. The runner crosses every architecture with every learner.
Some architectures have no learner: persistence holds the issue-time
observation flat and has nothing to fit, and the framework's own building
example ships one. Crossed with the eleven cards of
`linear_family + kernel_family + tree_family` it produced ELEVEN ROWS FOR ONE
MODEL -- all scoring an identical 44.879 RMSE on the building example,
separated only by the name and complexity class of a card none of them read.

What that cost, measured rather than argued:

  * eleven rows in a pool of twenty-two, so every count of how many
    candidates were considered is wrong by ten;
  * eleven members of any Rashomon set the floor clears, for one model --
    and the size of that set is the quantity this whole method turns on;
  * eleven complexity classes between 1 and 5 for a rule with no parameters,
    because the class came off whichever card it was paired with: the same
    flat line filed as a linear model and as gradient boosting;
  * eleven identical backtests.

`scripts/15_export_forecast_bench.py` already emitted its two baselines
"first, and exactly once", for this reason and in those words. The
framework's own runner did not, which is why the shipped example carried the
duplicates -- the Guntersville-specific path had the lesson and the general
path never received it, the same asymmetry as findings M7 and H1.

### 53.1 The trigger is measured, not declared

`n_models == 0` is an architecture's PROMISE that it fits nothing. Whether it
actually called the factory it was handed is what the run observes, and the
two are not the same claim. An architecture that fits something of its own
making -- no card involved -- produces identical duplicates while honestly
declaring `n_models = 1`, so a declaration-based trigger would not catch it.
The measurement does, and where the two disagree the run says so.

That distinction is the general lesson of this whole review response in one
line: what a component says about itself is a hypothesis, and the run is the
only thing that can confirm it.

## 54. What the spread-out search actually said (2026-12-15)

Section 50 closed by saying the consequences of the M4 origin-selection defect
were "still being re-measured". This is the measurement. `scripts/14` now
spreads its origins, so the forecast design search was re-run properly: **120
cells, 237 origins spread 2021-10-04 to 2024-09-24, 28,598 to 28,725 scored
rows per cell, 9 h 04 m**. The artifact is
`cfg.OUTPUT_DIR/forecast_search.csv`.

The design the repository had been shipping came from the 2026-10-02 run: at
most 24 origins, taken from the front of the archive, with `refit_every`
holding one value in all 70 rows. Six days of early spring, chosen before the
archive had much history behind it.

### 54.1 The window answer inverts

`scripts/15` carried this comment: "1536 h (4 horizons) was best for every
architecture, by a wide margin."

It was the **worst** of the five windows tried, for every architecture. At
`refit_every` 12, RMSE in degC:

    train window        4 hzn    8 hzn   16 hzn   32 hzn   no cap
    autoregressive      2.1879   1.2734   1.0609   1.0439   1.0403
    single+anchor       2.1060   1.9986   1.8511   1.6544   1.6180
    lead-as-feature+a   2.1169   1.9994   1.8510   1.6544   1.6179
    per-lead-band-24h   2.3357   2.1391   2.0285   1.6957   1.6677
    per-lead-band-6h    2.3399   2.1397   2.0297   1.6961   1.6680
    per-lead-band-1h    2.3408   2.1395   2.0290   1.6952   1.6672

Monotone, every row, in the same direction. `TRAIN_WINDOW_HOURS` moves from
1536 to `None`.

Why the first search got it backwards is not a mystery once the origin set is
named. Those 24 origins sat at the FRONT of a record starting 2021-07-15, so
there was barely any history for a long window to use: at an origin in early
spring 2022 a 1536-hour cap and an uncapped window are nearly the same
training set, and the cap only looks good because it never had to compete
with the thing it excludes. A defect in which origins were chosen produced a
wrong answer about something else entirely, which is the general hazard with
a search: the sampling defect does not announce itself as a sampling defect,
it announces itself as a result.

The move is close to free. `single+anchor` over 240 origins takes 3.9 s capped
and 4.8 s uncapped; `per-lead-band-1h+anchor` 26.6 s and 31.1 s;
`autoregressive` 18.4 s and 20.7 s. A few tens of thousands of rows either
way.

### 54.2 The cadence answer survives

`refit_every` had never been compared against anything. Now it has, against 36
and 108, and 12 wins for seven of the eight architectures (minimum over
windows, RMSE degC):

    refit_every              12       36      108
    autoregressive       1.0403   3.3432   5.0030
    single+anchor        1.6180   1.7951   2.3232
    lead-as-feature+a    1.6179   1.7951   2.3229
    per-lead-band-1h     1.6672   2.2018   3.4976
    per-lead-band-24h    1.6677   2.2076   3.5107
    per-lead-band-6h     1.6680   2.2089   3.5139
    autoregressive-ss0.5 6.3483   6.6887   8.0491
    autoregressive-ss0   7.6740   6.8420   8.3402

The exception is `autoregressive-ss0`, the worst member of the set by 5 degC;
a preference expressed by a design that scores 6.8 is not a reason to change
the cadence for designs that score 1.0. The constant does not move. What
changes is its status: it was assumed, and it is now measured.

Worth saying plainly, because it is the less interesting half of this section
and the half more likely to be true of other studies. Re-running a search does
not mean overturning it. One of the two numbers held.

### 54.3 Scheduled sampling: a retraction, not a correction

`AutoregressiveSampled` presented scheduled sampling as THE correction for
exposure bias, citing Williams and Zipser (1989) for the method and Bengio et
al. (2015) for the fix. On this archive the correction makes things worse, and
the degradation is monotone in the schedule. At each variant's own best cell:

    teacher_forcing 1.0   (plain Autoregressive)   RMSE 1.040
    teacher_forcing 0.5   (autoregressive-ss0.5)   RMSE 6.348
    teacher_forcing 0.0   (autoregressive-ss0)     RMSE 6.842

Every true lag the training gives up makes the forecast worse. That ordering
is what distinguishes a method that is mis-tuned from one that is wrong here:
a mis-tuned schedule would have an interior optimum somewhere, and there isn't
one.

The lead profile says what is actually happening. At no window cap,
`refit_every` 12, RMSE degC:

    lead          24h     96h    192h    384h   ratio 384/24
    tf 1.0      0.496   0.728   0.952   1.510        3.0
    tf 0.5      2.192   5.810   6.744   7.188        3.3
    tf 0.0      4.905   7.664   7.877   8.016        1.6

The plain model's error triples across sixteen days. That is error
accumulating, exactly as the exposure-bias story predicts, and it is the
behaviour scheduled sampling is supposed to damp. What the sampled models do
instead is start four to ten times worse at 24 hours and then go nearly flat,
with a standing bias of +1.17 degC at tf 0.5 and +1.51 at tf 0.0. A flat,
biased error curve is not a model that has learned to recover from its own
mistakes; it is a model that has stopped using the lag.

The mechanism is visible in the DAgger loop. Each round unrolls the fit across
the WHOLE training window to collect the lags it produces, and an unroll that
long has already drifted far from the observed series. Resampling `_prev` from
that drift teaches a coefficient appropriate to a distribution the forecast
never visits at short leads -- and on a series with 0.998 lag correlation at
24 hours, short leads are where nearly all the skill is. The training is
solving a problem the deployment does not have, and paying for it in the
regime the deployment lives in.

So the premise fails before the method does. Teacher forcing is not the
liability on a smooth, strongly autocorrelated series: the lag-1 observation
is nearly perfect information, and training on it is training on what the
first forecast step really does see.

Both variants stay in `comparison_set`. They are now labelled as the measured
counter-example rather than the recommended design, which is a better reason
to keep a 40x-more-expensive member than "the literature recommends it".

None of this generalises off this archive, and the docstring says so. A
rougher series with a weaker lag would plausibly put it back the other way.
The claim here is narrow: on sixteen-day reservoir water temperature, the
textbook correction for exposure bias costs five to six degC and the textbook
diagnosis does not apply.

### 54.4 The anchor, re-sourced; and an identity actually established

Two claims in `comparison_set`'s docstring rested on the thin search. Both
were re-run with `include_unanchored=True` on the 237 origins, no window cap,
`refit_every` 12 (`cfg.OUTPUT_DIR/anchor_worth_240.csv`):

    blind                     anchored                  RMSE degC
    single            4.594   single+anchor                 1.618
    lead-as-feature   4.591   lead-as-feature+anchor        1.618
    per-lead-band-24h 4.599   per-lead-band-24h+anchor      1.668
    per-lead-band-6h  4.599   per-lead-band-6h+anchor       1.668
    per-lead-band-1h  4.596   per-lead-band-1h+anchor       1.667

"2.60 -> 0.71 degC" becomes **4.59 -> 1.62, worth 2.98 degC** like for like.
The conclusion is unchanged and stronger: the anchor is worth more than every
other design choice put together, against a 0.05 degC spread across designs
differing by a factor of 384 in model count. Blind, every architecture scores
worse than holding today's temperature flat, which on these origins is 1.687 --
the docstring claimed that from 24 origins and it holds at 4.59 against 1.69.

The second claim was that `OriginAnchored` IS `single+anchor` by another
route, evidenced by "both scored 0.706". That is a coincidence of rounding,
not evidence of an identity -- two models agreeing to three digits on 24
origins is unremarkable. Scored side by side on the 237:

    RMSE   1.6179551238  vs  1.6179551238   diff 0.000e+00
    MAE    1.2383840597  vs  1.2383840597   diff 0.000e+00
    bias  -0.3474176174  vs -0.3474176174   diff 0.000e+00

Over 28,725 rows. That is what a structural identity looks like, and it is
what two merely similar models never do. The claim was right; the evidence
offered for it was not, and the distinction matters because the same sentence
was being used to justify not running one of them.

### 54.5 The result the bench exists for

Read the anchored column of 54.4 again, with persistence beside it:

    persistence                 1.687      0 models
    single+anchor               1.618      1 model
    lead-as-feature+anchor      1.618      1 model
    per-lead-band-1h+anchor     1.667    384 models
    per-lead-band-6h+anchor     1.668     64 models
    per-lead-band-24h+anchor    1.668     16 models
    autoregressive              1.040      1 model

Five direct designs spanning a factor of 384 in model count land inside 0.05
degC of each other, and all five are within 0.07 degC of holding the gage
reading flat for sixteen days. The 384-model design buys 0.02 degC over
persistence. One member separates -- `autoregressive`, by 0.58 degC over the
best direct design and 0.65 over persistence -- and what distinguishes it is
recursion, not lead resolution.

This is the Rashomon argument arriving on its own evidence rather than being
asserted: among the designs that are genuinely near-equivalent, take the
cheapest, because the accuracy axis cannot tell them apart and the operations
axis can. It also sharpens what the choice is ABOUT. Lead resolution -- the
axis this bench was built to sweep -- turns out to be the one that does not
matter. Whether the model carries the issue-time observation matters (2.98
degC), whether it recurses matters (0.58 degC), how often it is retrained
matters (0.71 degC from `refit_every` 12 to 108 for the direct designs, 3.96
for the recursive one), and how many models it keeps alive does not (0.05
degC).

Script 16 has since settled this, and settled more than was asked of it.

Re-scored on the hold-out and block-bootstrapped against the leader
(`Huber/autoregressive`, chosen on select), of nineteen compared candidates
three are ahead of the leader, fifteen are behind it, and exactly one cannot
be separated from it: `DampedPersistence`, which fits nothing. The direct
designs sit 0.31 to 0.40 behind with intervals clear of zero, so the gap
between recursion and direct prediction is real. Their intervals overlap each
other heavily -- `per-lead-band-24h+anchor` at 0.338 [0.247, 0.421] against
`single+anchor` at 0.381 [0.302, 0.450] -- so the spread WITHIN the direct
family is not separated. The expectation above holds in both directions.

Two cautions attach to reading this off the bench rather than the search.

The bench's candidate pool is pinned by `scripts/forecast_pool.json` to
timings measured 2026-12-02 at a four-minute budget, under the 1536-hour
window this very section retires -- and `per-lead-band-1h+anchor`, the
384-model design the table above is about, is among the 43 excluded. The pin
is deliberate; C2 froze it so the pool cannot drift between runs. But it is
why the figures above are sourced from the search and the anchor probe, which
scored every architecture, rather than from the bench, which did not.

That exclusion has since been RE-MEASURED under the current constants and
stands: see section 57. The cheapest learner's 384-model design projects to
about 804 s against a 240 s budget, so no re-pin at this budget admits the
design, and the provenance worry -- exclusions justified by a configuration
the repository no longer has -- is answered by the measurement rather than
by changing the pool.

And a zero-parameter baseline tying the leader is not a lesser version of the
Rashomon result. It is the same result arriving from the other side: the
spread among the fitted designs is inside the interval, and so is the
distance from the best of them to a model that fits nothing at all.

### 54.6 What section 21.5 predicted, and what the archive said

Section 21.5 ran the joint search on synthetic data and set out three
predictions, explicitly flagged as "NOT a result". Checking them against the
real archive is the point of having written them down.

**"The window dominates"** -- half right. The window moves every architecture
by about a factor of 2 (2.19 -> 1.04 for `autoregressive`), as predicted, but
the synthetic put the OPTIMUM at 4 horizons and the archive puts it at the
other end of the ladder. A synthetic series with a short memory will prefer a
short window; the inference to draw is about the magnitude of the effect, not
its direction.

**"Architecture barely moves anything"** -- right within a family, wrong
across families. Across the five direct designs the spread is 0.05 degC,
tighter even than the synthetic's 0.017-on-a-smaller-scale suggested. Across
families it is 0.58 degC, larger than anything the window or the cadence buys
a direct design. The synthetic contained no recursive-versus-direct contrast
worth the name, so it could not have caught this.

**"Retraining cadence matters more than architecture"** -- right, and by a
wider margin than predicted. Going from `refit_every` 12 to 108 costs the
direct designs 0.71 to 1.83 degC and the recursive one 3.96, against the 0.05
degC spread across direct architectures.

So the paper's conclusion survives in an amended form. It is not "architecture
is the least important of the three choices". It is: **lead resolution is the
least important of the three choices, and it is the one the literature spends
its time on.** What to feed the model and how often to refit it both matter
more than how finely it is sliced by lead.

### 54.7 A diagnosis that did not survive its own fix

`DampedPersistence.__init__` blamed the baseline's failure on
`TRAIN_WINDOW_HOURS` = 1536 -- 64 days, "roughly one sample per day-of-year",
with verifying days outside the window falling back to the window mean.

The cap is now gone, so the internal estimate sees every day-of-year in the
archive several times over. On the 237 origins it scores **5.764 against plain
persistence's 1.687**. Thin day-of-year coverage was never the whole cause.

What supplying an external climatology does is bound the damage by how much
archive sits in front of the window. Fitted on everything before those origins
-- only the 81 days from 2021-07-15, because that set starts at the front of
the record -- it gives 2.194: much better, still worse than persistence. The
bench fits the same reference before its own SELECTION window, with years
rather than months behind it, and the regeneration shows what that is worth.
Given a climatology built from the 258,965 rows verifying before 2023-07-01,
`DampedPersistence` scores

    select 1.264   hold-out 1.091      against persistence 1.519 / 1.611

and script 16 then cannot separate it from the leader at all. The 2.194 is
the floor a starved reference sinks to, not the bench's number, and 5.764 is
what the baseline scores when it is left to build its own.

So the old explanation is not merely incomplete, it points at the wrong
quantity. The window cap was never what decided this; what decides it is how
much archive the climatology is fitted on, and the spread between 5.764,
2.194 and 1.264 is that one input moving. A reference whose score ranges over
a factor of four with its own training data should be read as a statement
about its climatology before it is read as a statement about its decay.

Which makes the damped baseline the strongest member of section 54.5's
argument rather than its embarrassment: handed a real climatology it beats
plain persistence on both windows, and the hold-out cannot tell it from the
best fitted model in the bench. The docstring now says that, in place of the
explanation the measurement contradicts.

## 55. A verdict that could only point one way (2026-12-17)

Found in the regeneration's own output, not by looking for it.

Script 16 re-scores the top candidates on the hold-out and block-bootstraps
each against the leader. This is what it printed:

    leader: Huber/autoregressive                  hold-out RMSE 1.0919

    candidate                      delta              95% CI  verdict
    Ridge/autoregressive          -0.199  [-0.266, -0.164]  worse than leader
    GPR-linear/autoregressive     -0.199  [-0.266, -0.164]  worse than leader
    GLM/autoregressive            -0.200  [-0.266, -0.164]  worse than leader
    DampedPersistence              0.019  [-0.182,  0.330]  INDISTINGUISHABLE

Those three score 0.8924 against the leader's 1.0919. They are better by two
tenths of a degree, with an interval nowhere near zero, and the line says
they are worse.

### 55.1 The label was true until C5 and C6 were fixed

`delta_vs_leader` is CANDIDATE minus LEADER in both halves -- the hourly one
differences squared error, the forecast one differences pooled RMSE -- so a
negative delta has always meant a candidate that scored lower. Nothing read
the sign:

    f"{'worse than leader' if v['distinguishable'] else 'INDISTINGUISHABLE'}"

and that was not careless when it was written. The leader used to be crowned
on the block it was then measured on. Nothing can beat the model that was
chosen for being best on exactly these rows, so `distinguishable` implied
`worse` by construction, and a one-directional caption was a correct
description of everything the function could return.

Findings C5 and C6 moved selection onto the select window and the verdicts
onto the hold-out. The implication died with that change and the caption
outlived it.

Section 44.3 records the same shape one level up: the parsimony headline
was sound until honest ranking made it false. There it was a published
result, here it is the caption on the table that reports one. Both are the
argument for re-reading what a fix leaves standing, not only the code it
touches.

The data was never wrong. `uncertainty.py` has tested `lo > 0 or hi < 0`
since it was written, with a comment explaining why the two-sided form is
the one that handles an interval touching zero. Only the two renderings
assumed a direction.

### 55.2 The page's copy was the worse of the two

The script at least printed the delta next to the caption, so the sign was
on screen for anyone who looked. `dashboard/src/js/10-util.js` returned no
badge at all:

    return v.distinguishable
      ? null                        // clearly behind; the RMSE says so
      : { kind: "tied", ... }

The RMSE column does not say so. It is ordered on the SELECT window, and
this verdict is measured on the HOLD-OUT -- that separation is the whole
point of C5. A reader got the leader on top, three models beneath it that
actually beat it on the evidence being reported, and nothing marking any of
them.

So the badge now exists, in `--good` rather than the amber a tie carries,
because a candidate ahead of the leader is a finding and not a caveat. The
lead plot's legend was hard-coded to the string `"tied with leader"`, which
is why a second kind of verdict could not have reached it even once the
helper produced one; it prints what it is handed now.

### 55.3 What it changes, and what it does not

No stored number moves. `vs_leader` in `bench.json` already carried the
right delta, interval and flag, so script 16 did not need re-running and the
bench was not re-scored; `dashboard/build.py` re-renders the page from the
payload that was already there.

What it changes is the reading. On the regenerated forecast half, of the
nineteen candidates compared with the leader:

    3   ahead of the leader, interval clear of zero
    1   indistinguishable from it -- DampedPersistence, which fits nothing
    15  behind it

The simulation half carries it too, which the printed table never showed
because script 19 does not caption its verdicts. Reading `vs_leader` back out
of the regenerated payload, of its thirty-six compared candidates:

     2   ahead of the leader -- `GPR-linear | final_temp | ma72 | right` at
         v=10.0 and v=100.0, by 0.097 and 0.100 against
         `SVR-linear | final_temp_met | ma72 | right | C=0.01`
    22   indistinguishable from it
    11   behind it

So the page has been publishing five candidates that beat the model it ranks
first, with no mark on any of them, across both halves. That it surfaced in
the forecast half first is an accident of script 16 being the only producer
that prints a caption at all.

The leader is chosen honestly and the hold-out contradicts it. That is not a
defect in the selection rule; it is the rule working, on a record whose
effective sample size is a small fraction of its row count, and it is a
sharper statement of this thesis's own argument than the one section 54.5
was drafted to make. A zero-parameter baseline sitting inside the leader's
interval says the same thing from the other side.

Pinned by `tests/test_leader_verdict_labels.py`: the label in both
directions, the two ends taken to 1e-9 so a fix cannot hard-code one of
them, the bootstrap end-to-end on a candidate built to be better and one
built to be worse, and the page -- that `10-util.js` consults the sign at
all, that the sentence claiming the RMSE column says so is gone, and that
the legend prints the verdict it was given.

## 56. The third bootstrap, and the threshold nobody tested against (2026-12-17)

AUDIT section 5 had carried three counts since it was written -- candidates
inside the acceptance boundary, outside it, straddling it -- under a note
saying they would be recomputed by the next dashboard export. Two exports
later they had not been. Section 55's commit corrected the note to say that
nothing in the pipeline read an interval against the boundary; this is the
thing the note was corrected into.

### 56.1 A Rashomon set is defined by a threshold

Which is the whole argument for measuring this. The set is every candidate
whose loss is within the acceptance criterion, so a page that reports point
estimates against that criterion is reporting a decision it has not shown
the evidence can make. The ranking had an interval for every traced
candidate -- script 13 has written `select_ci` and `holdout_ci` into
`series.json` all along -- and no code anywhere compared one to the number
that defines the set.

`uncertainty.acceptance_verdict` is that comparison, and
`scripts/20_acceptance_intervals.py` applies it on the SELECT window, not
the hold-out. Membership is a selection-time question: it is the set you
are choosing from, and reading it off the hold-out would decide what to
consider using by looking at the window reserved for reporting. C5 and C6
in the form they take for this field.

The boundary is asymmetric and the asymmetry is in the criterion, not the
arithmetic. `MSE <= acceptance` means an interval ending exactly on the
boundary is entirely inside the set, while one STARTING exactly on it
contains a point that satisfies the criterion and therefore straddles.

### 56.2 The interval it reads was wrong

`_act`'s docstring says "both bootstraps below used to take it from the
LAG-1 correlation alone" and names the two it fixed. There were three.
`block_bootstrap` -- the one that writes every interval in `series.json` --
kept `-1/log|a1|`, and script 13 held a SECOND COPY of the same function, so
a correction applied in the library reached neither.

The series whose correlation matters is the squared error, because the mean
of that is what the RMSE is the root of; on this record it decorrelates
considerably slower than the signed residual does. Measured on the 47
reservoir traces:

    block length     median  93  ->  180        (max ratio 2.66x)
    interval width   median 0.1463 -> 0.1616    (about 10% wider)

**The counts do not move.** 44 inside, 0 outside, 3 straddling, before and
after. That is the honest outcome and it is worth writing down in that
direction: the defect was real, the intervals really were too narrow, and
on this record it did not reach this answer. A fix that changes nothing
visible is still a fix; reporting it as though it rescued a number would be
the same inflation this review keeps finding.

### 56.3 Measuring 47 of 416 was measuring the wrong thing

The first version of this answered the question for the candidates that
carried an exported trace -- 47 of 416, the top-5 union across the simplex.
It reported 44 inside, 0 outside, 3 straddling, and the zero should have
been the tell. A set whose membership is only measured over its strongest
members is not a measurement of the set; the 47 were selected for reaching a
top 5 somewhere, so of course none of them fell outside an acceptance
boundary.

What made that restriction look natural is that the interval lived inside
the trace record, and the trace is expensive -- about 30 KB a candidate, so
416 of them is a 12 MB page. But the acceptance criterion never needed the
trace. It needs `select_ci`, which is about 150 bytes. Separating the two is
the whole fix: script 13 now fits every candidate, writes the trace for the
drawable 47 into `series`, and the interval for all 416 into a new
`intervals` block. `series.json` grew from 1,429 KB to 1,541 KB, the export
from 47 s to 457 s, and nothing that reads `series` changed at all.

Over the whole field, at acceptance 1.5 on the select window:

    inside     232
    outside    161
    straddles   23      decided for 393 of 416, 94.5%

### 56.4 What the interval adds, stated precisely

Ranking on the point estimate alone puts 247 candidates inside. The interval
confirms 232, leaves 15 undecided, and refutes none:

    point says inside   ->  232 inside,   0 outside,  15 straddling
    point says outside  ->    0 inside, 161 outside,   8 straddling

The empty off-diagonal is the result worth having. The point estimate never
puts a candidate on the WRONG side of the boundary -- what it does is claim
certainty it has not got, for 15 candidates whose interval crosses the line.
The nearest of those has an RMSE of 1.008 against a boundary at 1.225. On
the point estimate that is an 18% margin and looks safe; read as an interval
it is undecided.

So the honest summary of what intervals bought here is narrow and worth
stating in that form: they did not move any candidate across the boundary,
they identified 23 whose position the evidence does not establish. For a
paper whose argument is that a Rashomon set is large and that choosing
within it needs a goal rather than a loss, the number that matters is 23 --
the candidates where even the membership question is open.

### 56.5 The old counts, and why they do not reconcile

The 40 / 11 / 1 in AUDIT section 5 was 51 candidates at acceptance 1.0. It
does not reconcile with 232 / 161 / 23 and should not be made to. Three
things differ: the threshold (M8 moved it to 1.5), the population (47
drawable candidates then, 416 now), and the method (point estimates against
a line, versus intervals against it). The section says so rather than
presenting a series of numbers that look like a trend.

The 160 / 166 of 256 counts elsewhere in section 5 are a different sweep
again, and are point estimates. Also not comparable, also said so.

Pinned by `tests/test_acceptance_intervals.py`: the classifier in all three
directions and on both sides of the boundary, the MSE/RMSE conversion (an
RMSE of 1.22 passes at 1.5 and fails at 1.0, and comparing against the raw
acceptance number would get both wrong), that the block comes from the ACT
of the squared error and differs from what the lag-1 rule gives, that a more
correlated series gets a longer block and a wider interval, that exactly one
definition of `block_bootstrap` exists in the tree, and that every candidate
carries an interval while only the drawable ones carry a trace.

## 57. Re-timing the pool, and deciding not to re-pin it (2026-12-17)

Section 54.5 left an open worry: the bench's candidate pool was pinned to
timings taken on 2026-12-02 at a four-minute budget, under a 1536-hour
training window that the same section retires. Exclusions justified by a
configuration the repository no longer has are a provenance defect whatever
the exclusions turn out to be, so the question was worth settling.

It is settled by MEASURING, not by re-pinning. The conclusion is that the
pool should stay exactly as it is.

### 57.1 What a re-pin would actually do

Every learner was re-probed under the current constants (window uncapped,
`refit_every` 12), and script 15's own projection applied to the result:

                      pinned 2026-12-02   re-timed 2026-12-17
    kept                     53                  43
    dropped                  43                  53

It REMOVES eleven pairs and admits one:

    - SVR-linear/autoregressive            ~14400 s   (a lower bound)
    - ExtraTrees/single+anchor              ~1852 s
    - ExtraTrees/lead-as-feature+anchor     ~1852 s
    - Huber/per-lead-band-6h+anchor         ~1377 s
    - Huber/autoregressive-ss0               ~672 s
    - Huber/autoregressive-ss0.5             ~672 s
    - Huber/per-lead-band-24h+anchor         ~487 s
    - Lasso/per-lead-band-6h+anchor          ~340 s
    - ElasticNet/per-lead-band-6h+anchor     ~325 s
    - GPR-linear/per-lead-band-6h+anchor     ~288 s
    - Ridge/per-lead-band-6h+anchor          ~256 s
    + GLM/per-lead-band-24h+anchor           ~136 s

Several of those eleven are in the published bench and are cited in this
document: SVR-linear/autoregressive at 4.747 / 2.279, Huber's two per-lead
band variants at 1.364 / 1.422 and 1.365 / 1.418. Re-pinning would delete
analysed, reported candidates from the payload.

### 57.2 Why that is the wrong move, in C2's own terms

C2 pinned the pool because a regeneration on 2026-12-11 returned 43
candidates where the committed bench had 55 -- same code, same data, same
arguments, a busier machine -- and `taxonomy.py` min-max normalises each axis
against the pool in contention, so losing candidates silently rescales the
normalised score of every candidate that survives.

A re-pin here gives 43 again. The number arrives by a different route -- a
changed training window rather than a changed machine load -- but it is the
same failure C2 names: the scope of the experiment moving underneath a
normalisation that depends on it. Doing it deliberately rather than by
accident does not make the rescaling any less silent for a reader comparing
this bench against the one in the paper.

And it buys nothing. The design section 54.5's argument is about,
`per-lead-band-1h+anchor`, stays excluded for EVERY learner. The cheapest is
PCR at ~804 s, then Ridge at ~981 s and GPR-linear at ~1106 s, against a
240 s budget. Not one is close. The hoped-for outcome -- that the retired
window had made the 384-model design affordable -- is simply false.

### 57.3 What was actually stale was the budget

The 240 s figure was chosen when a fit cost what it cost under a 1536-hour
window. Uncapping the window did not make the designs 20% dearer, as section
54.5 estimated from the anchor probe; on the expensive learners it is
orders of magnitude. SVR-linear and MLP did not finish a TWO-ORIGIN probe
inside a 60-second ceiling, having been affordable enough on 2026-12-02 to
sit inside the bench. RandomForest went to 18.3 s per origin direct,
ExtraTrees to 7.7 s.

So applying the old budget to the new timings is a category error: it holds
fixed the number that should have moved and lets the pool absorb the whole
change. Either the budget is re-derived from what the experiment is now
willing to spend -- a judgement nobody has made -- or the pool stays pinned
and the timings are recorded as evidence. This takes the second.

### 57.4 What this leaves

`scripts/forecast_pool.json` is UNCHANGED. The 55-candidate bench that was
analysed and published is intact, and `taxonomy.py`'s normalisation is
undisturbed.

What the provenance worry asked for was never a different pool; it was a
reason to believe the exclusions. That now exists: the 384-model design is
re-confirmed over budget under the current constants by a factor of three on
the cheapest learner, and section 54.5 says so with a pointer here instead
of flagging an unresolved caveat.

Two honest limits on the measurement. SVR-linear and MLP hit the 60-second
probe ceiling, so their projections are lower bounds -- the true cost is
worse, which affects no verdict since both are already far over. And the
ceiling itself is a departure from `_measure_pool`, which has no timeout and
therefore measures an over-budget learner precisely; at a 240 s budget over
240 origins, a recursive probe on two origins is already over budget past
about 2 s, so measuring one for nineteen minutes, as the first attempt did,
buys decimal places on a comparison that resolved in the third second.

## 58. Did the thesis's own numbers come from the unscaled model? (2026-12-17)

H8 established what kernlab does: when any training column has zero
variance it stops scaling EVERY column and `y`. The review left one
question attached to it, correctly marked as not a code defect:

> if the original R run warned `constant. Cannot scale data.`, the thesis
> numbers came from the unscaled model

and judged it unanswerable here, because the original R logs are not in the
repository. They are not. The question is still answerable, because it
decomposes into three things that are.

### 58.1 Does a spill column reach the models?

`GuntersvillePrediction.R:483` and `:490` fit `svmLinear` and
`gaussprLinear` as `TW ~ .` -- every column but the target and the date. So
the FULL predictor set carries both `GVDA1_QS` and `WHLA1_QS`. Expert
selection (`MANUAL_SELECTION_DROP`) drops `WHLA1_QS` and keeps `GVDA1_QS`,
so neither feature set is immune; they are exposed to different degrees.

### 58.2 What training slices did they see?

`:480` is `trainControl(method = "timeslice", initialWindow = 360,
fixedWindow = hyper_params_best_window)`, and the port records what that
search settled on: `PRED_BEST_FIXED_WINDOW = True`.

That is the load-bearing detail. A ROLLING 360-row window re-enters the
constant condition every dry spell. An EXPANDING window from row 0 would
pick up a non-zero spill within days and never go constant again -- under
`fixedWindow = FALSE` this question would be nearly moot. It was TRUE.

### 58.3 Is spill actually constant over such a slice?

Measured, on the rolling 360-row windows the configuration implies:

    reservoir record, 2009-12 -> 2022-06   (109,875 rows; the thesis era)
      GVDA1_QS   constant in 44.9% of windows   longest flat run 314 days
      WHLA1_QS   constant in 72.1% of windows   longest flat run 419 days

    modelling frame, 2021-08 -> 2025-01    (25,974 rows; today's bench)
      GVDA1_QS   constant in  5.6% of windows   longest flat run  43 days
      WHLA1_QS   constant in 75.9% of windows   longest flat run 269 days

Every link holds, so the conclusion follows: **the rule fired during the
original run.** On the full predictor set it fired for the majority of
resamples -- roughly seven in ten -- and those were fitted with no scaling
on X or on y. On the expert-selection set, which drops `WHLA1_QS`, it still
fired for about 45% of them in the thesis era.

### 58.4 Two things to be careful about

**The two models are not equally exposed.** Line 483 passes
`preProcess = "scale"`, so caret scales X before kernlab sees it; line 490,
`gaussprLinear`, passes nothing and relies entirely on kernlab's internal
scaling -- the one that switches off. `gaussprLinear` is the clean case and
the one H8's measured divergence was largest on. Claiming both were hit
identically would overstate what this shows.

**The review's framing of the data was slightly off, and it does not change
the conclusion.** The H8 slide says spill "is 0 during the whole training
period", and the same slide notes its Guntersville inputs were SYNTHETIC.
On the real record spill is episodic, not permanently zero: it is flat for
long stretches and then runs. That is why the answer here is a large
fraction rather than "always". It is also why the answer is not "never" --
the flat stretches run to 314 and 419 days, which is many times the
360-row window.

Pinned by `tests/test_h8_thesis_exposure.py`, which skips when the
reservoir data is absent: the predictors, the window configuration, the
measured constancy, that the flat spells exceed one window, and the
conjunction those three support.

### 58.5 What it means for the paper

The thesis's published GP and SVM figures were, for a large share of their
resamples, produced by a model fitted on uncentred `y` -- which for a
dot-product GP means no intercept, and for `ksvm` means `epsilon = 0.1`
acting on raw degrees rather than standard deviations. Reproducing those
numbers requires reproducing that condition, which is what
`constant_columns="kernlab"` does and why it is the DEFAULT in
`src/rashomon/models.py` rather than an option.

`constant_columns="drop"` is the better model and the worse reproduction.
The choice between them is not a tuning knob; it is a choice between
agreeing with the thesis and improving on it, and it should be made
deliberately and stated wherever those figures are quoted.
