"""Forecast architectures and operationally-faithful evaluation.

Two things here that the original study did not do.

**1. The resampling stride matches how the product is used.**

``trainControl(method="timeslice", horizon=48, skip=0)`` advances the origin one
hour at a time and scores 48 hours ahead.  That is not how the forecast is
consumed: it is issued on the model cycle (every 6 h) and every lead out to the
full horizon is used to drive Delft3D.  Scoring on a 1-hour stride
over-represents origins that never occur operationally and reports a horizon
shorter than the product.

:func:`operational_origins` advances the origin by the issue interval, and
:func:`backtest` scores every lead of every issued forecast, so the reported
error is the error a user would actually have experienced, resolved by lead.

**2. Architecture is a dimension of the model space, not a fixed choice.**

The paper's Section 3.2 settles on per-leadtime models trained on GFS data.
That is one point in a space that also contains a single model with bias
correction, coarser lead bands, a single model that takes lead as an input, and
autoregressive recursion.  They differ enormously in operational complexity --
1 model versus 20 versus 120 -- which is exactly the kind of trade-off the
Rashomon framing exists to expose.  All of them are implemented here behind one
interface so they can be scored identically and placed side by side.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from . import config as cfg
from rashomon import metrics as gm
#: Re-exported, not reimplemented: the scripts here reach for it through this
#: module and there is exactly one copy of the rule. See review finding M4.
from rashomon.forecasting import thin_evenly              # noqa: F401


# --------------------------------------------------------------------------- #
# Operational cadence
# --------------------------------------------------------------------------- #

def operational_origins(
    index: pd.Series | pd.DatetimeIndex,
    issue_interval_hours: int = cfg.FORECAST_ISSUE_INTERVAL_HOURS,
    warmup: int = cfg.FORECAST_WARMUP_HOURS,
    horizon_hours: int = cfg.FORECAST_HORIZON_HOURS,
) -> list[pd.Timestamp]:
    """Forecast issue times, spaced at the model's own cycle.

    Only origins with ``warmup`` hours of history behind them and a full horizon
    of truth ahead of them are returned, so every scored forecast is complete.

    DELEGATES to :func:`rashomon.forecasting.operational_origins`, for the same
    reason :func:`backtest` does: this was a second copy of the grid rule, and
    the two drifted. Both carried `t.hour % interval == 0`, which only spaces
    origins evenly when the interval divides 24 (review finding M4); the
    framework copy has been fixed and this one had not. Keeping the rule in one
    place is what stops that happening again. This wrapper exists only to hold
    the project's defaults, which the framework has no business knowing.
    """
    from rashomon.forecasting import operational_origins as _origins
    return _origins(index, issue_interval_hours, warmup, horizon_hours)


def lead_bands(max_lead: int, width: int) -> list[tuple[int, int]]:
    """Contiguous lead bands ``[(lo, hi), ...]`` covering 1..max_lead."""
    edges = list(range(0, max_lead + width, width))
    return [(lo + 1, min(lo + width, max_lead)) for lo in edges[:-1]
            if lo + 1 <= max_lead]


# --------------------------------------------------------------------------- #
# Architectures
# --------------------------------------------------------------------------- #

@dataclass
class ForecastArchitecture:
    """Common interface for the forecast strategies being compared.

    ``n_models`` is the count that must be trained, monitored and retrained in
    production -- the operational-complexity axis.
    """
    name: str
    n_models: int = 1
    description: str = ""
    models_: dict = field(default_factory=dict, repr=False)

    def fit(self, frame: pd.DataFrame, features: list[str], target: str = cfg.TARGET):
        raise NotImplementedError

    def predict(self, frame: pd.DataFrame, features: list[str]) -> np.ndarray:
        raise NotImplementedError

    def needs_columns(self) -> list[str]:
        """Frame columns this architecture cannot forecast without.

        `backtest` already drops issued rows missing a predictor and counts
        them, on the grounds that imputing the forcing would invent the signal
        the model is being asked to use. The anchor is a predictor by the same
        argument, and it was not covered: an origin with no gage reading at its
        own issue time produced an all-NaN `_anchor`, whose mean is NaN, so the
        `fillna(mean)` fallback filled nothing and the whole trajectory came
        back NaN. 260 origins in this archive are like that -- 64 in 2024-08
        alone -- and a single one is enough to turn an aggregate RMSE into nan.
        """
        return []

    def predict_sd(self, frame: pd.DataFrame, features: list[str]):
        """Posterior sd at each row, or None where the architecture has none.

        Returning None is the common case and a deliberate one. A band is only
        drawn where the number behind it is a genuine lead-h predictive
        distribution; everywhere else the plot shows a line and says nothing
        about spread, which is better than showing a band that means something
        other than what the reader will take it for.

        Where a posterior does exist it is the PREDICTIVE one, ``include_noise
        =True`` -- the latent sd describes uncertainty in the mean function
        alone, and a band drawn from it caught 0.4% of observations against a
        nominal 95%. Against observations the comparable quantity has to carry
        the observation noise as well. The simulation panel uses the latent
        band for a different purpose and keeps its own convention.
        """
        return None


class SingleModel(ForecastArchitecture):
    """One model for every lead time.

    The most parsimonious option: a single set of coefficients, one artefact to
    maintain, and lead time is not represented at all.  Any systematic drift with
    lead has to be handled afterwards, which is what :class:`BiasCorrector` does.
    """

    def __init__(self, factory, name: str = "single"):
        super().__init__(name=name, n_models=1,
                         description="one model, all leads, optional post-hoc bias correction")
        self.factory = factory

    def fit(self, frame, features, target=cfg.TARGET):
        self.models_["all"] = self.factory().fit(frame[features], frame[target])
        return self

    def predict(self, frame, features):
        return self.models_["all"].predict(frame[features])

    def predict_sd(self, frame, features):
        m = self.models_.get("all")
        if not hasattr(m, "predict_sd"):
            return None
        return np.asarray(m.predict_sd(frame[features], include_noise=True),
                          dtype="float64")


class LeadAsFeature(ForecastArchitecture):
    """One model, with lead time supplied as an input.

    Keeps the single-artefact simplicity of :class:`SingleModel` but lets the fit
    represent systematic lead-dependent error directly.  In a linear model this
    costs one extra coefficient, so it is a strictly cheaper way to buy
    lead-awareness than training a model per lead -- the kind of candidate a
    Rashomon search is meant to surface.
    """

    def __init__(self, factory, degree: int = 2, name: str = "lead-as-feature"):
        super().__init__(name=name, n_models=1,
                         description="one model; lead time entered as a polynomial term")
        self.factory = factory
        self.degree = degree

    def _augment(self, frame, features):
        X = frame[features].copy()
        lead = frame["lead_hour"].to_numpy(dtype="float64")
        for d in range(1, self.degree + 1):
            X[f"lead^{d}"] = lead ** d
        return X

    def fit(self, frame, features, target=cfg.TARGET):
        self.models_["all"] = self.factory().fit(self._augment(frame, features),
                                                 frame[target])
        return self

    def predict(self, frame, features):
        return self.models_["all"].predict(self._augment(frame, features))

    def predict_sd(self, frame, features):
        m = self.models_.get("all")
        if not hasattr(m, "predict_sd"):
            return None
        return np.asarray(
            m.predict_sd(self._augment(frame, features), include_noise=True),
            dtype="float64")


class PerLeadBand(ForecastArchitecture):
    """One model per band of lead times.

    ``band_width=6`` reproduces the manuscript's design at the GFS cycle;
    ``band_width=1`` is one model per lead hour; ``band_width=24`` is a daily
    compromise.  Making the width a parameter turns a judgement call into a
    measurable trade-off -- and at the full 384 h horizon the maintenance cost
    is stark: 384 models, 64 models, or 16.
    """

    def __init__(self, factory, band_width: int = 6,
                 max_lead: int = cfg.FORECAST_HORIZON_HOURS,
                 name: str = None):
        bands = lead_bands(max_lead, band_width)
        super().__init__(
            name=name or f"per-lead-band-{band_width}h",
            n_models=len(bands),
            description=f"{len(bands)} models, one per {band_width}-hour lead band",
        )
        self.factory = factory
        self.band_width = band_width
        self.max_lead = max_lead
        self.bands = bands

    def _band_of(self, lead: np.ndarray) -> np.ndarray:
        idx = np.clip(((lead - 1) // self.band_width).astype(int), 0, len(self.bands) - 1)
        return idx

    def fit(self, frame, features, target=cfg.TARGET):
        band_idx = self._band_of(frame["lead_hour"].to_numpy())
        for i in range(len(self.bands)):
            sub = frame[band_idx == i]
            if len(sub) < 30:
                continue
            self.models_[i] = self.factory().fit(sub[features], sub[target])
        return self

    def predict(self, frame, features):
        band_idx = self._band_of(frame["lead_hour"].to_numpy())
        out = np.full(len(frame), np.nan)
        for i, model in self.models_.items():
            mask = band_idx == i
            if mask.any():
                out[mask] = model.predict(frame.loc[mask, features])
        # Leads whose own band never trained fall back to the nearest that did.
        if np.isnan(out).any() and self.models_:
            keys = np.array(sorted(self.models_))
            for pos in np.flatnonzero(np.isnan(out)):
                nearest = keys[np.argmin(np.abs(keys - band_idx[pos]))]
                out[pos] = self.models_[nearest].predict(
                    frame.iloc[[pos]][features])[0]
        return out


    def predict_sd(self, frame, features):
        """Band-wise posterior sd; None unless every band model supplies one."""
        if not self.models_ or not all(hasattr(m, "predict_sd")
                                       for m in self.models_.values()):
            return None
        band_idx = self._band_of(frame["lead_hour"].to_numpy())
        X = frame[features]
        out = np.full(len(frame), np.nan)
        for i, model in self.models_.items():
            mask = band_idx == i
            if mask.any():
                out[mask] = model.predict_sd(X[mask], include_noise=True)
        return out if np.isfinite(out).any() else None

def lagged_within_origin(frame, target=cfg.TARGET, step_hours=None):
    """Attach ``_prev`` -- the target one step earlier ALONG THE SAME FORECAST.

    This exists because the obvious implementation is wrong on a lead-resolved
    frame. ``frame.sort_values("valid_time").shift(1)`` looks like a lag, but the
    frame holds roughly 63 rows per valid time -- one for every origin that
    forecasts it -- so 98.4% of the "lags" it produces come from the SAME valid
    time under a different origin. Since the target is the observation, which is
    identical across those rows, ``_prev`` became a copy of the answer
    (corr 1.0000). The fitted model duly learned ``TW[t+1] = 0.99987 x TW[t]``
    with ~1e-5 weight on the forcing, and rolling that identity forward is a
    fixed point: it emits a horizontal line. It also trained on 206,045 rows of
    which only 3,887 were distinct instants, a 53x duplication.

    Grouping by ``analysis_time`` and stepping along ``lead_hour`` fixes both.
    The lag is a real one, and the forcing is the forcing at that lead -- which
    is also exactly the situation at prediction time, so training and inference
    now see the same input distribution.

    ``step_hours`` sets the recursion granularity. Pangu-Weather's Hierarchical
    Temporal Aggregation makes the case for keeping it large: a 384-hour horizon
    at the native 3-hourly step is 128 recursive steps, and even a well-fitted
    coefficient of 0.996 decays the anchor to 0.60 over that many. A 24-hour
    step needs 16.

    Returns ``(work, step, native)``.
    """
    work = frame.sort_values(["analysis_time", "lead_hour"]).copy()
    grp = work.groupby("analysis_time", sort=False)
    diffs = grp["lead_hour"].diff().dropna()
    native = int(diffs.mode().iloc[0]) if len(diffs) else 3
    step = int(step_hours or native)
    k = max(1, round(step / native))
    step = k * native
    work["_prev"] = grp[target].shift(k)
    # Only keep rows whose lag is genuinely `step` hours back -- an origin with a
    # missing cycle would otherwise contribute a lag of the wrong length.
    work["_gap"] = grp["lead_hour"].diff(k)
    work = work[(work["_gap"] == step) & work["_prev"].notna()].drop(columns="_gap")
    return work, step, native


def roll_within_origin(model, frame, features, cols, step, native,
                       initial=None, teacher_forced=False, bounds=None):
    """Roll a one-step model forward along each origin's own trajectory.

    Mirrors :func:`lagged_within_origin`: the recursion advances by the same
    ``step`` the model was fitted on, inside one forecast, which is the only
    sequence in a lead-resolved frame that is actually a time series. Rolling
    over the frame as a whole would run one trajectory through 63 interleaved
    forecasts.

    When ``step`` exceeds the native spacing the recursion visits every k-th
    lead and the leads between are filled by interpolation. Pangu-Weather's
    Hierarchical Temporal Aggregation instead trains a separate model per
    offset and combines them greedily; that is a larger change than this, but
    it is the direction to go if the coarse step proves worth it.

    ``bounds`` clamps each step. A recursive model that learned an unstable
    coefficient on ``_prev`` runs away over a long rollout -- an unclamped
    runaway reported a lead-96 error of 2e13 degC, which is not a forecast and
    not a number any metric should be asked to average.

    ``teacher_forced=True`` substitutes the observation at each step. That needs
    a completed record, so it is a hindcast and a DIAGNOSTIC: the gap between it
    and the free-running trace is the share of error due to accumulation rather
    than to the one-step model itself. It is not a deployable mode.
    """
    k = max(1, round(step / native))
    lo, hi = bounds if bounds is not None else (-np.inf, np.inf)
    out = pd.Series(np.nan, index=frame.index, dtype="float64")

    for _, grp in frame.groupby("analysis_time", sort=False):
        grp = grp.sort_values("lead_hour")
        base = grp[list(features)].to_numpy(dtype="float64")
        tgt = (grp[cfg.TARGET].to_numpy(dtype="float64")
               if cfg.TARGET in grp.columns else None)
        n = len(grp)
        if n == 0:
            continue

        # Where the recursion starts, in order of preference:
        #
        #   1. an explicit `initial`, when the caller has one;
        #   2. `anchor_obs` -- the observation at THIS origin's own
        #      analysis_time, which is what the forecaster actually held when
        #      the forecast went out;
        #   3. the target at lead 0, and only at lead 0.
        #
        # (3) was the old behaviour and it was unconditional. RW is a
        # deaccumulated flux and undefined at lead 0, so every lead-0 row is
        # dropped by the forcing dropna and the smallest surviving lead on the
        # real archive is 3 -- which made the seed the truth three hours AFTER
        # issue. The median 3-hour movement is 0.056 degC, the same order as
        # the lead-3 error being measured, and it lands exactly where it
        # flatters the scores most. `Anchored` and `DampedPersistence` have
        # always taken the anchor this way; the recursive pair had not.
        #
        # Synthetic frames carrying their own lead-0 rows are unaffected:
        # there tgt[0] IS the observation at the origin. Restricting the
        # fallback to lead 0 keeps those honest and refuses to guess anywhere
        # else, which is why this skips rather than reaching for tgt[0].
        leads = grp["lead_hour"].to_numpy(dtype="float64")
        anchor = (grp["anchor_obs"].to_numpy(dtype="float64")[0]
                  if "anchor_obs" in grp.columns and len(grp) else np.nan)
        if initial is not None:
            prev = float(initial)
        elif np.isfinite(anchor):
            prev = float(anchor)
        elif (tgt is not None and len(leads) and leads[0] == 0.0
              and np.isfinite(tgt[0])):
            prev = float(tgt[0])
        else:
            continue

        vals = np.full(n, np.nan)
        for i in range(0, n, k):
            row = np.append(base[i], prev)
            if not np.all(np.isfinite(row)):
                continue
            pred = float(model.predict(pd.DataFrame([row], columns=cols))[0])
            if not np.isfinite(pred):
                pred = prev
            pred = min(max(pred, lo), hi)
            vals[i] = pred
            prev = (float(tgt[i]) if (teacher_forced and tgt is not None
                                      and np.isfinite(tgt[i])) else pred)

        filled = (pd.Series(vals, index=grp["lead_hour"].to_numpy())
                  .interpolate(method="index", limit_area="inside"))
        out.loc[grp.index] = filled.to_numpy()

    return out.reindex(frame.index).to_numpy()


class Autoregressive(ForecastArchitecture):
    """Recursive one-step model, fed its own output.

    Trained to predict ``TW[t+1]`` from ``TW[t]`` plus exogenous forcing, then
    rolled forward.  One artefact, and it represents thermal inertia explicitly,
    but errors compound with lead and the model is no longer a direct function of
    the inputs at the valid time -- which weakens the attribution argument the
    interpretability case rests on.
    """

    def __init__(self, factory, name: str = "autoregressive",
                 step_hours: int = None):
        super().__init__(name=name, n_models=1,
                         description="one-step model rolled forward recursively")
        self.factory = factory
        self.step_hours = step_hours
        self.step_ = self.native_ = None

    def fit(self, frame, features, target=cfg.TARGET):
        work, self.step_, self.native_ = lagged_within_origin(
            frame, target, self.step_hours)
        self.features_ = list(features) + ["_prev"]
        work = work.dropna(subset=self.features_ + [target])
        self.models_["step"] = self.factory().fit(work[self.features_], work[target])
        # The range the target actually occupied, widened by half. Without this
        # a learner that fits an unstable coefficient on `_prev` runs away over
        # a 128-step rollout: MLP reported a holdout RMSE of 7.4e7 degC, which is
        # not a forecast, and -- because the bench scores every candidate
        # relative to the pool -- one such value compresses every honest score
        # in the comparison. AutoregressiveSampled has always clamped; this class
        # did not, and the per-origin rollout made the omission visible.
        lo, hi = float(work[target].min()), float(work[target].max())
        pad = 0.5 * (hi - lo) if hi > lo else 1.0
        self.bounds_ = (lo - pad, hi + pad)
        return self

    def predict(self, frame, features, initial: float = None):
        return roll_within_origin(self.models_["step"], frame, features,
                                  self.features_, self.step_, self.native_,
                                  initial=initial,
                                  bounds=getattr(self, "bounds_", None))

    def needs_columns(self):
        """The recursion has to start somewhere, and that seed is a predictor.

        Left without one, `roll_within_origin` falls back to the first issued
        row's OBSERVED target. RW is a deaccumulated flux and undefined at
        lead 0, so the smallest surviving lead is 3 -- making that fallback the
        truth three hours AFTER the forecast was issued, which no forecaster
        holds at issue time. `Anchored` and `DampedPersistence` have always
        declared `anchor_obs` for exactly this reason; the recursive pair never
        did, and so were scored from a seed they could not have had.

        Declaring it puts them on the same footing as everything else in the
        pool: `backtest` drops the origins with no reading at their own issue
        time and COUNTS them, rather than quietly scoring them off the future.
        """
        return ["anchor_obs"]


class AutoregressiveSampled(ForecastArchitecture):
    """Recursive model trained on a mixture of true and self-generated lags.

    The plain :class:`Autoregressive` fits ``TW[t+1]`` on the TRUE ``TW[t]`` and
    then, at run time, feeds itself. That is textbook **teacher forcing**, and
    its failure mode is equally textbook: every ``_prev`` the model saw in
    training was correct, and almost none of them are at run time. The model has
    never been asked to recover from its own error, so early mistakes compound
    rather than damp -- *exposure bias* (Williams and Zipser 1989 for the
    method; Bengio et al. 2015 for the correction).

    The textbook correction is **scheduled sampling**: during training, replace
    the true lag with the model's own prediction some of the time, so the fit
    sees the input distribution it will actually face. ON THIS ARCHIVE IT DOES
    NOT WORK -- see WHAT IT BUYS below, which is the reason both variants are
    kept: as the measured counter-example, not as the recommended design.
    ``teacher_forcing`` is the share of true lags retained:

        1.0  every lag is the truth        == the existing Autoregressive
        0.0  every lag is self-generated   == fully free-running
        0.5  half and half

    The base learners here are not differentiable, so the schedule is applied
    the DAgger way: fit, unroll on the training window to collect the lags the
    model actually produces, resample the training lags from that mixture,
    refit. ``rounds`` sets how many times, and the ratio anneals linearly from
    1.0 to the requested value across them -- starting free-running would train
    on the output of a model that has not learned anything yet.

    Note what this does NOT do. It does not stop errors propagating at forecast
    time; nothing can, because a forecast issued at t0 has no observation after
    t0 to fall back on. The method is meant to make the model better at
    absorbing its own error, which is a different and more achievable thing.

    WHAT IT BUYS, MEASURED
    ----------------------
    Nothing. It costs, at every lead. The 240-origin design search
    (2026-12-15, `cfg.OUTPUT_DIR/forecast_search.csv`, 237 origins spread
    2021-10-04 to 2024-09-24) scored all three recursive variants on the same
    grid. At each one's own best cell:

        teacher_forcing 1.0  (plain Autoregressive)   RMSE 1.040
        teacher_forcing 0.5  (autoregressive-ss0.5)   RMSE 6.348
        teacher_forcing 0.0  (autoregressive-ss0)     RMSE 6.842

    Monotone in the schedule: every true lag the training gives up makes the
    forecast worse. Worse than the plain model at EVERY lead, not just on
    average -- at a common cell (no window cap, `refit_every` 12), RMSE in degC
    by lead hour:

        lead          24h     96h    192h    384h
        tf 1.0      0.496   0.728   0.952   1.510
        tf 0.5      2.192   5.810   6.744   7.188
        tf 0.0      4.905   7.664   7.877   8.016

    Read the shape, not just the level. The plain model's error triples across
    sixteen days (0.496 -> 1.510), which is error accumulating, exactly as the
    exposure-bias story predicts. The sampled models start four to ten times
    worse at 24 hours and then go nearly FLAT (4.905 -> 8.016, a factor of
    1.6), with a +1.2 to +1.5 degC standing bias. A flat, biased error curve is
    not a model that has learned to absorb its own error; it is a model that
    has stopped using the lag at all. Resampling `_prev` from an unroll across
    the whole training window hands the fit a `_prev` that has already drifted
    far from the truth, so the coefficient it learns is the right one for a
    distribution the forecast never actually visits at short leads -- where
    almost all of the skill is, on a series this autocorrelated.

    So the exposure-bias premise does not hold here, and neither does the
    correction. Teacher forcing is not the liability on a smooth, strongly
    autocorrelated series: the lag-1 observation is nearly perfect information,
    and training on it is training on what the first forecast step really does
    see. The honest conclusion for this archive is that plain `Autoregressive`
    wins -- it beat every direct architecture in the search too, by 0.58 degC
    (1.040 against 1.618 for the best anchored direct design) -- and that the
    recursive family's errors compound LESS with lead than the direct family's
    do (a factor of 3.0 against 3.6 over the same sixteen days), which is the
    opposite of the folklore. None of this generalises off this archive; a
    rougher series could easily put it back the other way.

    WHAT IT COSTS, MEASURED
    -----------------------
    Backtested over 40 origins at a 1536-hour window on the reservoir archive,
    every architecture in `comparison_set`:

        single+anchor              1 model      0.7 s
        lead-as-feature+anchor     1 model      0.6 s
        per-lead-band-24h+anchor  16 models     1.1 s
        per-lead-band-6h+anchor   64 models     2.6 s
        per-lead-band-1h+anchor  384 models     4.9 s
        autoregressive             1 model      2.8 s
        autoregressive-ss0.5       1 model    108.2 s
        autoregressive-ss0         1 model    102.4 s

    The two scheduled-sampling variants are 94% of the cost of scoring the
    whole set, and they carry ONE model each. Model count -- the number this
    bench reports as the maintenance burden -- predicts the compute almost
    exactly backwards here: the 384-model design is 20x cheaper than the
    1-model design beside it.

    The reason is `rounds`: each refit unrolls the model across the whole
    training window three times to collect its own lags. That is training
    cost, not prediction cost, so it scales with how OFTEN the design is
    retrained and not with how many origins are scored -- the opposite of
    every other member. A `refit_every` of 4 on a 240-origin search was
    estimated at 45 hours on that basis, against 2.5 hours at 12.

    Worth stating plainly because this bench exists to compare what designs
    cost to OPERATE, and "number of fitted objects to keep alive" is one cost
    among several. An operator retraining nightly would find these two the
    most expensive things here by a wide margin, and nothing on the
    maintainability axis currently says so.
    """

    def __init__(self, factory, teacher_forcing: float = 0.5, rounds: int = 3,
                 seed: int = 0, name: str = None, step_hours: int = None):
        super().__init__(
            name=name or "autoregressive-ss%g" % teacher_forcing,
            n_models=1,
            description=("recursive, trained with %.0f%% true lags and %.0f%% "
                         "self-generated" % (100 * teacher_forcing,
                                             100 * (1 - teacher_forcing))),
        )
        self.factory = factory
        self.teacher_forcing = float(teacher_forcing)
        self.rounds = max(1, int(rounds))
        self.seed = seed
        self.step_hours = step_hours
        self.step_ = self.native_ = None

    def fit(self, frame, features, target=cfg.TARGET):
        work, self.step_, self.native_ = lagged_within_origin(
            frame, target, self.step_hours)
        self.features_ = list(features) + ["_prev"]
        work = work.dropna(subset=self.features_ + [target])

        truth = work["_prev"].to_numpy(dtype="float64")
        lags = truth.copy()
        rng = np.random.default_rng(self.seed)
        model = None

        for r in range(self.rounds):
            w = work.copy()
            w["_prev"] = lags
            model = self.factory().fit(w[self.features_], w[target])
            if r == self.rounds - 1:
                break

            # What lags does this model actually generate? Unroll it over the
            # training window, then mix those in at the scheduled rate.
            own = self._unroll(model, work, features, target)
            denom = max(self.rounds - 1, 1)
            frac = 1.0 - (1.0 - self.teacher_forcing) * (r + 1) / denom
            keep = rng.random(len(truth)) < frac
            lags = np.where(keep, truth, own)

        self.models_["step"] = model
        # The range the target actually occupied in training, widened by half.
        # predict() clamps to this: a recursive model that learned an unstable
        # coefficient on _prev runs away over a 96-step rollout, and an
        # unclamped runaway reports a lead-96 error of 2e13 degC, which is not a
        # forecast and not a number any metric should be asked to average.
        lo, hi = float(work[target].min()), float(work[target].max())
        pad = 0.5 * (hi - lo) if hi > lo else 1.0
        self.bounds_ = (lo - pad, hi + pad)
        return self

    def _unroll(self, model, work, features, target=None):
        """The lag sequence this model produces when fed its own output.

        Clamped to the observed range, widened by half its own width. Without
        that, a single round of fully free-running training diverges: the model
        trains on its own drifting lags, drifts further, and the next round
        trains on the worse output. Measured on a synthetic AR(1) target,
        teacher_forcing=0.0 reached an RMSE of 3.8e6 and a lead-96 error of
        2e13 before the clamp was added. Clamping keeps the training signal
        inside the range the target actually occupies; a model that wants to
        leave it is not producing a lag worth learning from.
        """
        series = work[target if target is not None else cfg.TARGET]
        lo, hi = float(series.min()), float(series.max())
        pad = 0.5 * (hi - lo) if hi > lo else 1.0
        lo, hi = lo - pad, hi + pad

        # Unrolled per origin, exactly as the real recursion runs.
        pred = roll_within_origin(model, work, features, self.features_,
                                  self.step_, self.native_, bounds=(lo, hi))
        k = max(1, round(self.step_ / self.native_))
        own = (pd.Series(pred, index=work.index)
               .groupby(work["analysis_time"].to_numpy(), sort=False).shift(k))
        # At the head of each trajectory the model has produced nothing yet, so
        # the true lag is the only one available.
        return own.fillna(work["_prev"]).to_numpy(dtype="float64")

    def predict(self, frame, features, initial: float = None,
                teacher_forced: bool = False):
        """Roll forward. ``teacher_forced`` is a DIAGNOSTIC, not a deployable mode.

        With ``teacher_forced=True`` each step is fed the OBSERVED previous
        value instead of the model's own. That is only possible over a completed
        record, so it is a hindcast rather than a forecast -- but it is worth
        measuring: the gap between the two traces is the share of error that
        comes from accumulation rather than from the one-step model itself.
        Reporting a teacher-forced trace as forecast skill would be wrong.
        """
        if teacher_forced and cfg.TARGET not in frame.columns:
            raise ValueError("teacher_forced needs the observed target in `frame`")
        return roll_within_origin(
            self.models_["step"], frame, features, self.features_,
            self.step_, self.native_, initial=initial,
            teacher_forced=teacher_forced,
            bounds=getattr(self, "bounds_", None))

    def needs_columns(self):
        """The recursion has to start somewhere, and that seed is a predictor.

        Left without one, `roll_within_origin` falls back to the first issued
        row's OBSERVED target. RW is a deaccumulated flux and undefined at
        lead 0, so the smallest surviving lead is 3 -- making that fallback the
        truth three hours AFTER the forecast was issued, which no forecaster
        holds at issue time. `Anchored` and `DampedPersistence` have always
        declared `anchor_obs` for exactly this reason; the recursive pair never
        did, and so were scored from a seed they could not have had.

        Declaring it puts them on the same footing as everything else in the
        pool: `backtest` drops the origins with no reading at their own issue
        time and COUNTS them, rather than quietly scoring them off the future.
        """
        return ["anchor_obs"]


class OriginAnchored(ForecastArchitecture):
    """Direct per-lead model anchored on the last observation at issue time.

    This is the deployable way to "feed in observed values". At every origin the
    gage has reported up to t0, so ``TW[t0]`` is available for EVERY lead, not
    only the first. The model predicts ``TW[t0 + h]`` directly from the forcing
    at the valid time, the lead ``h``, and that one anchor.

    Nothing recurses, so there is no error to accumulate -- the failure mode the
    autoregressive family is being compared against cannot occur here. What it
    gives up is the explicit thermal-inertia structure: the anchor's influence
    has to be learned per lead rather than carried by construction, and it
    decays however the fit decides rather than however the physics does.

    One model, like the autoregressive ones, so the comparison is about
    structure rather than maintenance cost.
    """

    def __init__(self, factory, name: str = "origin-anchored"):
        super().__init__(
            name=name, n_models=1,
            description="direct, with the issue-time observation as an anchor")
        self.factory = factory

    @staticmethod
    def _anchor(frame, target):
        """``TW`` at each row's own analysis_time -- the last value known at issue.

        Matched on timestamp rather than on minimum lead; see
        :meth:`Anchored._add` for why that matters.
        """
        if "anchor_obs" in frame.columns:
            return frame["anchor_obs"]
        at_origin = (frame.drop_duplicates("valid_time")
                     .set_index("valid_time")[target])
        return frame["analysis_time"].map(at_origin)

    def needs_columns(self):
        return ["anchor_obs"]

    def fit(self, frame, features, target=cfg.TARGET):
        work = frame.copy()
        work["_anchor"] = self._anchor(work, target)
        work["_lead"] = work["lead_hour"].astype("float64")
        work = work.dropna(subset=["_anchor"])
        self.features_ = list(features) + ["_anchor", "_lead"]
        self.models_["direct"] = self.factory().fit(work[self.features_], work[target])
        return self

    def predict(self, frame, features):
        work = frame.copy()
        work["_anchor"] = self._anchor(work, cfg.TARGET)
        work["_lead"] = work["lead_hour"].astype("float64")
        # An origin with no observation at its own issue time cannot be
        # anchored; fall back to the mean rather than dropping the forecast.
        work["_anchor"] = work["_anchor"].fillna(work["_anchor"].mean())
        return self.models_["direct"].predict(work[self.features_])


class Anchored(ForecastArchitecture):
    """Wrap any architecture so it also sees the water temperature at issue time.

    ``TW[t0]`` is available at every origin -- the gage has reported up to the
    moment the forecast is issued -- and it stays informative far longer than
    intuition suggests. Measured on the archive: correlation with the verifying
    observation is 0.998 at 24 hours and still **0.901 at 384 hours**, and
    simply holding it flat for sixteen days beats the climatological spread by
    56%.

    Withholding it is therefore not a neutral choice. Without the anchor the
    direct architectures predict water temperature from air temperature,
    dewpoint and radiation alone, and on the first real run every one of them
    was *worse than persistence*: 2.3 degC at 24 hours against persistence's
    0.39. Comparing those to each other compares varieties of failure, and the
    384-model design's apparent uselessness was mostly a missing feature rather
    than a verdict on lead resolution.

    Wrapping rather than subclassing keeps the two axes separable: the same
    inner architecture can be scored with and without the anchor, so "what does
    lead resolution buy" and "what does knowing today's temperature buy" are
    answered independently instead of confounded.

    The autoregressive family is deliberately NOT wrapped -- it already carries
    the observation through ``_prev``, and adding a second copy would double-count
    it.
    """

    def __init__(self, inner, name: str = None, with_lead: bool = True):
        super().__init__(
            name=name or (inner.name + "+anchor"),
            n_models=inner.n_models,
            description=inner.description + ", anchored on the issue-time observation",
        )
        self.inner = inner
        self.with_lead = with_lead

    @staticmethod
    def _add(frame, target):
        """Attach ``_anchor`` (and ``_lead``) without mutating the caller's frame.

        The anchor is the observation at the ORIGIN'S OWN ``analysis_time`` --
        matched on the timestamp, not read off "the row with the smallest lead".

        That distinction is not cosmetic. ``RW`` is a deaccumulated flux and is
        therefore undefined at lead 0, so every lead-0 row is NaN in the forcing
        and gets dropped before fitting. The minimum surviving lead is then 3,
        and an anchor taken from it is the observation three hours AFTER the
        forecast was issued -- not available at issue time, and so not a
        forecast. The look-ahead is small (median 3-hour movement 0.056 degC)
        but it is the same order as the lead-3 error being measured, which is
        exactly where it would flatter the scores most.
        """
        work = frame.copy()
        if "anchor_obs" in work.columns:
            work["_anchor"] = work["anchor_obs"]
        else:
            # Only reachable for frames not built by `gfs.lead_resolved_frame`
            # (synthetic test frames); resolving within the frame is correct
            # there because those carry their own lead-0 rows.
            at_origin = (work.drop_duplicates("valid_time")
                         .set_index("valid_time")[target])
            work["_anchor"] = work["analysis_time"].map(at_origin)
        work["_lead"] = work["lead_hour"].astype("float64")
        return work

    def needs_columns(self):
        return ["anchor_obs"]

    def _features(self, features):
        """Add ``_anchor``, and ``_lead`` only where the inner model lacks it.

        ``LeadAsFeature`` already supplies ``lead^1``, which IS ``_lead``.
        Passing both handed the fit two identical columns -- collinear, and in a
        penalised model the shared coefficient is split between them rather than
        shrunk once. It also made `single+anchor` and `lead-as-feature+anchor`
        differ by nothing but a quadratic term, which is why they scored within
        0.001 of each other and did not read as two distinct architectures.
        """
        extra = ["_anchor"]
        if self.with_lead and not isinstance(self.inner, LeadAsFeature):
            extra.append("_lead")
        return list(features) + extra

    def fit(self, frame, features, target=cfg.TARGET):
        work = self._add(frame, target)
        work = work.dropna(subset=["_anchor"])
        self.inner.fit(work, self._features(features), target=target)
        self.models_ = self.inner.models_
        return self

    def predict(self, frame, features):
        work = self._add(frame, cfg.TARGET)
        # An origin whose own issue-time observation is missing cannot be
        # anchored. Fall back to the mean rather than dropping the forecast --
        # backtest already counts rows it could not predict, and silently
        # shrinking the scored set would flatter this architecture against the
        # ones that need no anchor.
        if work["_anchor"].isna().any():
            work["_anchor"] = work["_anchor"].fillna(work["_anchor"].mean())
        return self.inner.predict(work, self._features(features))

    def predict_sd(self, frame, features):
        work = self._add(frame, cfg.TARGET)
        if work["_anchor"].isna().any():
            work["_anchor"] = work["_anchor"].fillna(work["_anchor"].mean())
        return self.inner.predict_sd(work, self._features(features))


# --------------------------------------------------------------------------- #
# Bias correction
# --------------------------------------------------------------------------- #

class BiasCorrector:
    """State-initialisation by carrying recent forecast error into the horizon.

    The manuscript observes "a persistent, yet stable, bias at time zero that
    proliferated throughout the forecast period" and corrects it with an ARMA fit
    to the previous three days of error.  Two variants are provided:

    * ``mean``   -- the mean error over the recent window, held constant.  This
      is what the R's forecast trials actually did (a 72-hour mean offset).
    * ``ar``     -- an AR(1) fit to the error series, decaying toward zero with
      lead, which is the honest version of "the bias is stable but not eternal".

    Both are pure post-processing: they leave the underlying model untouched, so
    its attribution is preserved. That matters -- a correction folded into the
    model would compromise the interpretability claim.
    """

    def __init__(self, method: str = "mean", window_hours: int = 72):
        self.method = method
        self.window_hours = window_hours

    def fit(self, recent_error: np.ndarray) -> "BiasCorrector":
        err = np.asarray(recent_error, dtype="float64")
        err = err[np.isfinite(err)][-self.window_hours:]
        self.offset_ = float(np.mean(err)) if len(err) else 0.0
        self.phi_ = 0.0
        if self.method == "ar" and len(err) > 10:
            centred = err - err.mean()
            denom = float(np.dot(centred[:-1], centred[:-1]))
            if denom > 0:
                self.phi_ = float(np.clip(
                    np.dot(centred[:-1], centred[1:]) / denom, -0.99, 0.99))
            self.last_ = float(err[-1])
        return self

    def apply(self, prediction: np.ndarray, lead_hours: np.ndarray) -> np.ndarray:
        pred = np.asarray(prediction, dtype="float64")
        if self.method == "ar" and self.phi_:
            decay = self.phi_ ** np.asarray(lead_hours, dtype="float64")
            return pred - (self.offset_ + (self.last_ - self.offset_) * decay)
        return pred - self.offset_


# --------------------------------------------------------------------------- #
# Backtest
# --------------------------------------------------------------------------- #

class DampedPersistence(ForecastArchitecture):
    """Persist the anomaly, decayed toward climatology by the autocorrelation.

        pred(h) = clim(valid_time) + rho(h) * (TW[t0] - clim(t0))

    The standard reference forecast at subseasonal range, and a far more honest
    yardstick than raw persistence. Plain persistence holds the anomaly at full
    amplitude for sixteen days, which no physical variable does; damped
    persistence lets it decay at the rate the record actually shows, so it
    "gradually transitions from the persisted to the climatological state".
    Where damped anomaly persistence has been used as a benchmark it clearly
    outperforms both persistence and climatology at these ranges -- which is the
    point of using it: beating raw persistence is a low bar, and a model that
    cannot beat the damped version has not demonstrated it is learning anything
    the autocorrelation does not already give for free.

    ``rho(h)`` is estimated from the training window by lead, not assumed AR(1),
    so a non-exponential decay is represented as it is. It fits one curve and no
    model, so it stays a baseline rather than a candidate.
    """

    def __init__(self, name: str = "damped-persistence", climatology=None):
        """``climatology`` maps a frame to the climatological value at each row's
        ``valid_time``.

        Supplying it matters more than it looks. Estimated internally, the
        climatology is a day-of-year mean over whatever training rows the
        backtest hands the fit, with any verifying day it never saw falling
        back to the overall mean. Under the old ``TRAIN_WINDOW_HOURS`` = 1536 h
        that was 64 days -- roughly one sample per day-of-year -- and through a
        rising spring the fallback is badly biased: the baseline scored a
        holdout RMSE of 4.726 against plain persistence's 1.856, worse than the
        thing it is supposed to improve on, which a damped-persistence forecast
        cannot legitimately be, since it interpolates between persistence and
        climatology.

        That diagnosis is INCOMPLETE, and the 2026-12-15 search is what shows
        it. ``TRAIN_WINDOW_HOURS`` is now None, so the internal estimate sees
        every day-of-year in the archive several times over -- and on 237
        origins spread 2021-10-04 to 2024-09-24 it still scores 5.764 against
        persistence's 1.687. Thin day-of-year coverage was never the whole
        cause.

        What supplying a climatology does is bound the damage by how much
        archive sits in front of the window. Fitted on everything before those
        237 origins -- which is only the 81 days from 2021-07-15, because that
        set starts at the front of the archive -- it gives 2.194: much better,
        still worse than persistence. The bench fits the same reference before
        its own SELECTION window, with years rather than months behind it, and
        that is the configuration its reported number comes from. Treat the
        2.194 as the floor the reference can sink to when it is starved, not as
        the bench's figure.

        Two things follow for anyone reading a damped-persistence score. It is
        only as good as the climatology handed to it, so always pass one; and
        when it loses to plain persistence the climatology is the first thing
        to check, not the decay.
        """
        super().__init__(
            name=name, n_models=0,
            description="anomaly persistence decayed toward climatology by the "
                        "observed lead-wise autocorrelation")
        self.climatology = climatology
        self.rho_ = None
        self.clim_ = None

    def needs_columns(self):
        return ["anchor_obs"]

    def fit(self, frame, features, target=cfg.TARGET):
        work = Anchored._add(frame, target)
        work = work.dropna(subset=["_anchor", target])

        if self.climatology is None:
            # Fallback only: see __init__ for why this is the weaker path.
            doy = work["valid_time"].dt.dayofyear
            self.clim_ = work.groupby(doy)[target].mean()
            self.clim_mean_ = float(work[target].mean())
            c_vt = doy.map(self.clim_).fillna(self.clim_mean_).to_numpy()
            c_at = (work["analysis_time"].dt.dayofyear.map(self.clim_)
                    .fillna(self.clim_mean_).to_numpy())
        else:
            c_vt = self._clim_at(work, "valid_time")
            c_at = self._clim_at(work, "analysis_time")

        anom0 = work["_anchor"].to_numpy() - c_at
        anomh = work[target].to_numpy() - c_vt

        # rho(h) = regression of the verifying anomaly on the initial anomaly,
        # through the origin, per lead.
        df = pd.DataFrame({"lead": work["lead_hour"].to_numpy(),
                           "a0": anom0, "ah": anomh})
        num = df.groupby("lead").apply(lambda g: float((g.a0 * g.ah).sum()))
        den = df.groupby("lead").apply(lambda g: float((g.a0 ** 2).sum()))
        self.rho_ = (num / den.replace(0.0, np.nan)).clip(-1.0, 1.0)
        return self

    def predict(self, frame, features):
        work = Anchored._add(frame, cfg.TARGET)
        anchor = work["_anchor"].fillna(work["_anchor"].mean()).to_numpy()
        if self.climatology is None:
            c_at = (work["analysis_time"].dt.dayofyear.map(self.clim_)
                    .fillna(self.clim_mean_).to_numpy())
            c_vt = (work["valid_time"].dt.dayofyear.map(self.clim_)
                    .fillna(self.clim_mean_).to_numpy())
        else:
            c_at = self._clim_at(work, "analysis_time")
            c_vt = self._clim_at(work, "valid_time")
        rho = work["lead_hour"].map(self.rho_).fillna(0.0).to_numpy()
        return c_vt + rho * (anchor - c_at)

    def _clim_at(self, work, column):
        """Climatology evaluated at `column`, via the injected callable.

        The callable keys on ``valid_time``, so the column is renamed into that
        slot rather than the callable being asked to know about origins.
        """
        probe = work[[column]].rename(columns={column: "valid_time"})
        return np.asarray(self.climatology(probe), dtype="float64")


class Persistence(ForecastArchitecture):
    """Hold the issue-time observation flat across the whole horizon.

    Not a model -- it fits nothing and has no learner. It is the reference every
    forecast here has to beat, and it belongs in the comparison rather than in a
    footnote, for two reasons.

    First, it is a genuinely strong baseline for water temperature: thermal mass
    means ``TW[t0]`` still correlates 0.901 with the observation 384 hours later,
    and simply holding it flat beats the climatological spread by 56%. A model
    that does not clear persistence has not earned its maintenance cost.

    Second, it makes a specific failure legible. A recursive model trained with
    pure teacher forcing learns ``TW[t+1] ~ 1.0 x TW[t]`` with near-zero weight on
    the forcing; rolled forward on its own output that recursion is a fixed
    point, and it emits a horizontal line. On the archive, plain
    ``Autoregressive`` does exactly this -- its predictions vary by 0.026 degC
    over sixteen days. Plotted against this baseline the two traces coincide,
    which says the thing plainly: it is paying for a fitted model and getting
    persistence.
    """

    def __init__(self, name: str = "persistence"):
        super().__init__(
            name=name, n_models=0,
            description="hold the issue-time observation flat; fits nothing")

    def needs_columns(self):
        return ["anchor_obs"]

    def fit(self, frame, features, target=cfg.TARGET):
        return self

    def predict(self, frame, features):
        anchor = Anchored._add(frame, cfg.TARGET)["_anchor"]
        return anchor.fillna(anchor.mean()).to_numpy(dtype="float64")


def comparison_set(factory, max_lead: int = None, ar_factory=None,
                   include_unanchored: bool = False) -> list:
    """The architectures to place side by side, cheapest to maintain first.

    The point of the comparison is that these are not variations on a theme --
    they differ by two orders of magnitude in how many fitted objects an
    operator has to keep alive, retrain and monitor:

        single+anchor              1 model
        lead-as-feature+anchor     1 model
        per-lead-band 24 h+anchor 16 models
        per-lead-band  6 h+anchor 64 models
        per-lead-band  1 h+anchor 384 models
        autoregressive             1 model, applied recursively
        autoregressive-ss0.5       1 model, half its training lags its own
        autoregressive-ss0         1 model, fully free-running training

    at the full 384-hour horizon.

    Every member now sees the water temperature at issue time -- the anchored
    five through `Anchored`, the autoregressive three through `_prev`. The
    anchor is worth more than every other design choice put together. Measured
    on 237 origins spread 2021-10-04 to 2024-09-24, no window cap,
    `refit_every` 12 (`cfg.OUTPUT_DIR/anchor_worth_240.csv`, 2026-12-15):

        blind                     anchored            RMSE degC
        single            4.594   single+anchor           1.618
        lead-as-feature   4.591   lead-as-feature+anchor  1.618
        per-lead-band-24h 4.599   per-lead-band-24h+anchor 1.668
        per-lead-band-6h  4.599   per-lead-band-6h+anchor  1.668
        per-lead-band-1h  4.596   per-lead-band-1h+anchor  1.667

    2.98 degC like for like, against a 0.05 degC spread across designs that
    differ by a factor of 384 in model count. Blind, every one of them scores
    worse than simply holding today's temperature flat, which on the same
    origins is 1.687 -- the claim this docstring used to make from 24 origins,
    and it holds up: 4.59 against 1.69. Comparing blind architectures to each
    other compares varieties of failure, so the un-anchored twins are off by
    default; pass ``include_unanchored=True`` to score them anyway, which is
    the experiment that produced the table above.

    Read the anchored column again, though, because it carries the result the
    bench exists for. All five land between 1.618 and 1.668, and persistence
    is 1.687. The 384-model design buys 0.02 degC over holding the gage flat.
    The one member that genuinely separates is `autoregressive` at 1.040 --
    recursion, not lead resolution, is what beats the baseline here.

    `OriginAnchored` is left out because it IS `single+anchor` by another
    route, and running both only doubles the compute. That used to rest on
    "both scored 0.706" from a 24-origin search, which is a coincidence of
    rounding, not evidence of an identity. Scored side by side on the 237
    origins above they agree to every digit -- RMSE, MAE and bias all differ
    by 0.000e+00 over 28,725 rows -- which is what a structural identity looks
    like and what two similar models never do. If the 384-model design cannot
    be shown to beat the 1-model design by more than the noise, the Rashomon
    argument says take the single model -- and that is a conclusion about
    operations, not about statistics.

    The autoregressive members are listed last deliberately: they are the only
    ones whose errors compound, because they are fed their own output, so their
    failure mode is different in kind rather than degree. The three of them vary
    only in how much of that compounding the TRAINING was exposed to -- plain
    `Autoregressive` is pure teacher forcing (every training lag correct),
    ss0.5 mixes, ss0 trains fully free-running. `OriginAnchored` is the control:
    it uses the issue-time observation without recursing at all, so it shows what
    the anchor is worth once accumulation is taken off the table.
    """
    max_lead = max_lead or cfg.FORECAST_HORIZON_HOURS
    af = ar_factory or factory
    direct = [
        SingleModel(factory, name="single"),
        LeadAsFeature(factory, name="lead-as-feature"),
        PerLeadBand(factory, band_width=24, max_lead=max_lead),
        PerLeadBand(factory, band_width=6, max_lead=max_lead),
        PerLeadBand(factory, band_width=1, max_lead=max_lead),
    ]
    out = []
    if include_unanchored:
        out += direct      # off by default: see the docstring
    # Anchored twins of the same five. Scoring both halves is what keeps "does
    # lead resolution help" separable from "does knowing today's temperature
    # help" -- confounded, the 384-model design looked worthless when it was
    # really just blind.
    out += [Anchored(a) for a in (
        SingleModel(factory, name="single"),
        LeadAsFeature(factory, name="lead-as-feature"),
        PerLeadBand(factory, band_width=24, max_lead=max_lead),
        PerLeadBand(factory, band_width=6, max_lead=max_lead),
        PerLeadBand(factory, band_width=1, max_lead=max_lead),
    )]
    # The autoregressive family already carries the observation through _prev,
    # so wrapping it would count the same information twice.
    out += [
        Autoregressive(af),
        AutoregressiveSampled(af, teacher_forcing=0.5),
        AutoregressiveSampled(af, teacher_forcing=0.0),
    ]
    return out


def backtest(
    architecture: ForecastArchitecture,
    frame: pd.DataFrame,
    features: list[str],
    origins: list[pd.Timestamp],
    target: str = cfg.TARGET,
    corrector: BiasCorrector = None,
    train_window_hours: int = None,
    refit_every: int = 1,
    score_columns: list[str] = None,
) -> pd.DataFrame:
    """Score a forecast architecture the way it would be used.

    DELEGATES to rashomon.forecasting.backtest, which is the one
    implementation. This wrapper exists only to keep this project's default
    target, so the scripts that have always called it keep working.

    It is a wrapper rather than a copy on purpose. A second rolling-origin
    loop is a second set of boundary conditions -- the embargo on history,
    which rows count as scored, when a refit happens -- and the two would
    drift apart silently on exactly the cases that decide a ranking.
    """
    from rashomon.forecasting import backtest as _backtest
    return _backtest(architecture, frame, features, origins, target=target,
                     corrector=corrector,
                     train_window_hours=train_window_hours,
                     refit_every=refit_every, score_columns=score_columns)


def skill_by_lead(backtest_results: pd.DataFrame, group: int = 6) -> pd.DataFrame:
    """Error statistics resolved by lead time -- the operationally useful view."""
    if backtest_results.empty:
        return pd.DataFrame()
    out = backtest_results.copy()
    out["lead_band"] = ((out.lead_hour - 1) // group + 1) * group
    rows = []
    for band, g in out.groupby("lead_band"):
        rows.append({
            "lead_band_hours": int(band),
            "n": len(g),
            "bias": gm.me(g.predicted, g.observed),
            "MAE": gm.mae(g.predicted, g.observed),
            "RMSE": gm.rmse(g.predicted, g.observed),
            "MSE": gm.mse(g.predicted, g.observed),
        })
    return pd.DataFrame(rows).sort_values("lead_band_hours").reset_index(drop=True)


def persistence_baselines(
    frame: pd.DataFrame,
    origins: list[pd.Timestamp],
    target: str = cfg.TARGET,
) -> dict[str, pd.DataFrame]:
    """The two baselines TVA's system uses today.

    ``persistence`` holds the last observed value flat across the horizon;
    ``pattern_persistence`` repeats the last 24 hours. Any proposed model has to
    beat these to be worth deploying, so they belong in the comparison rather
    than in the discussion.
    """
    out = {}
    for name in ("persistence", "pattern_persistence"):
        rows = []
        for origin in origins:
            history = frame[frame["valid_time"] < origin]
            issued = frame[frame["analysis_time"] == origin]
            if history.empty or issued.empty:
                continue
            if name == "persistence":
                pred = np.full(len(issued), float(history[target].iloc[-1]))
            else:
                last_day = history[target].to_numpy()[-24:]
                if len(last_day) < 24:
                    continue
                lead = issued["lead_hour"].to_numpy().astype(int)
                pred = last_day[(lead - 1) % 24]
            truth = issued[target].to_numpy(dtype="float64")
            rows.append(pd.DataFrame({
                "origin": origin, "lead_hour": issued["lead_hour"].to_numpy(),
                "valid_time": issued["valid_time"].to_numpy(),
                "predicted": pred, "observed": truth, "error": pred - truth,
            }))
        out[name] = (pd.concat(rows, ignore_index=True) if rows
                     else pd.DataFrame())
    return out


# --------------------------------------------------------------------------- #
# Search
# --------------------------------------------------------------------------- #

def train_window_ladder(horizon_hours: int = None, multiples=(4, 8, 16, 32)) -> list:
    """Candidate training-window lengths, as multiples of the forecast horizon.

    Expressed relative to the horizon rather than in absolute hours, because
    that is the scale the question lives on: a window shorter than a few
    forecast lengths cannot contain enough complete forecast/verification pairs
    to fit a per-lead model, whatever the calendar says.

    ``None`` is included and listed first -- an expanding window that keeps
    everything. It is the right default when data is the binding constraint,
    which it is here, and the sliding windows exist to test whether recency is
    worth more than sample size. At the 384-hour horizon the ladder runs 64,
    128, 256 and 512 days.
    """
    h = horizon_hours or cfg.FORECAST_HORIZON_HOURS
    return [None] + [m * h for m in multiples]


def forecast_search(
    frame: pd.DataFrame,
    features: list,
    factory,
    origins: list,
    target: str = cfg.TARGET,
    architectures=None,
    train_windows=None,
    refit_every=(8,),
    max_lead: int = None,
    lead_group: int = 24,
    progress: bool = False,
) -> pd.DataFrame:
    """Sweep architecture x training window x retraining cadence.

    Returns one row per candidate with its error overall and by lead band, plus
    the two operational costs that the accuracy numbers alone hide: how many
    fitted objects the design carries, and how often they must be refitted.

    The three dimensions are not independent, which is the reason to search them
    together rather than tune them in sequence. A 384-model design starves each
    band of data, so it needs the longest window; a single model can afford a
    short one and track the season instead. Choosing the window first would fix
    the wrong end of that trade.
    """
    architectures = architectures or comparison_set(factory, max_lead=max_lead)
    train_windows = train_windows if train_windows is not None else train_window_ladder()

    rows = []
    for arch in architectures:
        for win in train_windows:
            for cadence in refit_every:
                # A sliding window shorter than the warm-up cannot supply a
                # full history for the first origins; skip rather than score a
                # design that silently trains on a handful of rows.
                res = backtest(arch, frame, features, origins, target=target,
                               train_window_hours=win, refit_every=cadence)
                if res.empty:
                    continue
                by = skill_by_lead(res, group=lead_group)
                row = {
                    "rows_verified": round(
                        float(res.attrs.get("rows_verified", 1.0)), 4),
                    "architecture": arch.name,
                    "n_models": arch.n_models,
                    "train_window_hours": win,
                    "train_window_horizons": (None if win is None
                                              else round(win / (max_lead or cfg.FORECAST_HORIZON_HOURS), 1)),
                    "refit_every": cadence,
                    # MEASURED, not `ceil(len(origins) / cadence)`. The two
                    # agree only when every origin is forecast; an origin
                    # that drops out -- no history, no issued rows, a
                    # missing predictor -- does not get a fit, and the
                    # formula went on reporting one. Retraining cost is an
                    # axis candidates are ranked on, so it has to be the
                    # count that happened. Review finding M4.
                    "n_refits": int(res.attrs.get("n_refits", 0)),
                    "n_forecast_origins": int(
                        res.attrs.get("n_forecast_origins", 0)),
                    "n_scored": len(res),
                    "RMSE": gm.rmse(res.predicted, res.observed),
                    "MAE": gm.mae(res.predicted, res.observed),
                    "bias": gm.me(res.predicted, res.observed),
                }
                for _, b in by.iterrows():
                    row[f"RMSE_lead_{int(b.lead_band_hours)}h"] = b.RMSE
                rows.append(row)
                if progress:
                    print(f"  {arch.name:<20} win={str(win):<6} refit={cadence:<3} "
                          f"RMSE={row['RMSE']:.4f}", flush=True)

    return (pd.DataFrame(rows).sort_values("RMSE").reset_index(drop=True)
            if rows else pd.DataFrame())


# --------------------------------------------------------------------------- #
# Manifest entry points
# --------------------------------------------------------------------------- #
#
# A manifest names an architecture by import path, and the registry expects a
# callable taking a MODEL FACTORY. The classes above take other arguments and
# some need wrapping, so the two shapes are bridged here rather than by
# teaching the registry about this project's constructors -- which would make
# the core know what an anchor is.

def anchored_direct(factory):
    """One model, fitted across all leads, anchored on the issue-time target.

    The cheapest thing that could work operationally: a single fitted object
    to train, monitor and retrain however long the horizon is.
    """
    return Anchored(SingleModel(factory, name="single"))


def recursive(factory):
    """One one-step model rolled forward to the horizon.

    Also a single object, and a very different proposition: errors compound
    with lead, and the model is no longer a direct function of lead at all.
    """
    return Autoregressive(factory)
