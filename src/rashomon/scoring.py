"""Compute the taxonomy's metrics for a fitted candidate.

Every metric is expressed as a skill score against a **named reference
baseline**, so a value means the same thing across candidates and across
datasets. The baseline is climatology by default -- the hour-of-year mean -- with
persistence available for forecast work.

Skill scores are clipped at 0 rather than allowed to go negative. A model worse
than the baseline is worse than the baseline; how much worse does not usefully
order it against another model that is also worse.
"""

from __future__ import annotations

import time

import numpy as np
import pandas as pd

from . import interpret as ip
from . import metrics as gm


# --------------------------------------------------------------------------- #
# Reference baselines
# --------------------------------------------------------------------------- #

def climatology_baseline(train: pd.DataFrame, target: str,
                         date_col: str = "date") -> callable:
    """Hour-of-year mean from the training record, interpolated across gaps.

    The honest reference for a seasonal quantity: any model that cannot beat the
    seasonal cycle has not learned anything about the system.

    An hour-of-year the training record never covered used to fall back to the
    ANNUAL mean. For a quantity with a 17 degC seasonal range that is not a
    neutral default -- it is the seasonal cycle deleted, and it lands hardest
    exactly where coverage is thin. On this record the gage starts 2021-08-01
    and is out 2022-07 to 2022-10, so July hour-of-year keys had no coverage at
    all before the 2023-07-01 train cut and resolved to 17.46 degC against
    observations near 29. That hit 16.7% of the selection window and 13.4% of
    the test window, wrong by ~12 degC on those rows.

    Because skill is ``1 - MSE/MSE_ref``, an inflated reference error flatters
    every candidate measured against it -- the bug does not move the ranking so
    much as inflate the whole scale, which is worse, because it is invisible in
    a comparison and wrong in a citation.

    Interpolating along the hour-of-year index carries the seasonal cycle
    through a gap, which is what a climatology is for. Concatenating three
    copies before interpolating lets a gap spanning New Year fill from both
    sides rather than flat-filling off one end. The annual mean survives only
    for keys outside the observed range entirely.
    """
    key = train[date_col].dt.dayofyear * 24 + train[date_col].dt.hour
    table = train.groupby(key)[target].mean()

    full = table.reindex(range(1, 367 * 24))
    filled = (pd.concat([full, full, full])
              .interpolate(method="linear", limit_direction="both")
              .iloc[len(full):2 * len(full)])
    filled.index = full.index
    overall = float(train[target].mean())

    def predict(frame: pd.DataFrame) -> np.ndarray:
        k = frame[date_col].dt.dayofyear * 24 + frame[date_col].dt.hour
        return k.map(filled).fillna(overall).to_numpy(dtype="float64")

    return predict


def skill(pred, obs, ref) -> float:
    """1 - MSE/MSE_ref, clipped at 0."""
    mse_m = gm.mse(pred, obs)
    mse_r = gm.mse(ref, obs)
    if not np.isfinite(mse_r) or mse_r <= 0:
        return np.nan
    return float(np.clip(1.0 - mse_m / mse_r, 0.0, 1.0))


# --------------------------------------------------------------------------- #
# Accuracy
# --------------------------------------------------------------------------- #

def level_skill(pred, obs, ref) -> float:
    """Volumetric accuracy -- what seasonal and budget decisions bind on."""
    return skill(pred, obs, ref)


def tail_skill(pred, obs, ref, quantile: float = 0.9) -> float:
    """Skill restricted to the upper decile of observations.

    Thermal compliance is a tail event: an NPDES or ultimate-heat-sink breach
    happens at the top of the distribution, not the middle. A model can win on
    Level and lose here, which is the ranking inversion the taxonomy warns about.
    """
    o = np.asarray(obs, dtype="float64").ravel()
    p = np.asarray(pred, dtype="float64").ravel()
    r = np.asarray(ref, dtype="float64").ravel()
    cut = np.nanquantile(o, quantile)
    mask = o >= cut
    if mask.sum() < 10:
        return np.nan
    return skill(p[mask], o[mask], r[mask])


def shape_skill(pred, obs, ref, window: int = 24 * 7) -> float:
    """Agreement on peak magnitude and timing within rolling windows.

    Scheduling decisions -- reservoir release, unit commitment -- bind on when the
    peak arrives, not on the average level. Scored as the complement of the
    normalised peak-timing and peak-magnitude error, relative to the baseline.
    """
    o = pd.Series(np.asarray(obs, dtype="float64").ravel())
    p = pd.Series(np.asarray(pred, dtype="float64").ravel())
    r = pd.Series(np.asarray(ref, dtype="float64").ravel())
    n = len(o) // window
    if n < 2:
        return np.nan

    def peak_error(series):
        t_err, m_err = [], []
        for i in range(n):
            lo, hi = i * window, (i + 1) * window
            seg_o, seg_s = o.iloc[lo:hi], series.iloc[lo:hi]
            if seg_o.isna().all() or seg_s.isna().all():
                continue
            t_err.append(abs(int(seg_s.values.argmax()) - int(seg_o.values.argmax())))
            m_err.append(abs(float(seg_s.max()) - float(seg_o.max())))
        if not t_err:
            return np.nan
        return float(np.mean(t_err) / window + np.mean(m_err) / max(o.std(), 1e-9))

    e_model, e_ref = peak_error(p), peak_error(r)
    if not np.isfinite(e_model) or not np.isfinite(e_ref) or e_ref <= 0:
        return np.nan
    return float(np.clip(1.0 - e_model / e_ref, 0.0, 1.0))


def crps_skill(model, X, obs, ref) -> float:
    """CRPS skill against the baseline, for models emitting a distribution."""
    if not hasattr(model, "predict_sd"):
        return np.nan
    mu = model.predict(X)
    # The PREDICTIVE band. CRPS scores a distribution against an OBSERVATION,
    # so the distribution has to be the one for an observation -- latent sd
    # describes the mean function and omits the noise the observation actually
    # contains, which makes every model look overconfident by the same amount
    # and rewards whichever is most overconfident.
    #
    # This read the latent band until the GP's noise was fitted, because the
    # predictive one was unusable: `var` was a regularisation constant being
    # added as though it were an observation-noise variance. See
    # GaussprLinear.amplitude.
    sd = model.predict_sd(X, include_noise=True)
    crps_m = gm.crps_gaussian(mu, sd, obs)
    # Baseline distribution: the reference mean with the training residual spread.
    ref_sd = np.full(len(obs), float(np.nanstd(np.asarray(obs) - np.asarray(ref))))
    crps_r = gm.crps_gaussian(ref, ref_sd, obs)
    if not np.isfinite(crps_r) or crps_r <= 0:
        return np.nan
    return float(np.clip(1.0 - crps_m / crps_r, 0.0, 1.0))


# --------------------------------------------------------------------------- #
# Maintainability
# --------------------------------------------------------------------------- #

def drift_robustness(model_factory, train, test, cols, target,
                     date_col: str = "date", months: int = 3) -> float:
    """Skill retained per month since the last fit.

    Fit once at the start of the evaluation period, then score each subsequent
    month. The reported value is the ratio of the last month's skill to the
    first's -- 1.0 means no decay, which sets the retraining cadence.
    """
    model = model_factory().fit(train[cols], train[target])
    ref = climatology_baseline(train, target, date_col)
    month = test[date_col].dt.tz_localize(None).dt.to_period("M")
    periods = month.unique()
    if len(periods) < 2:
        return np.nan

    scores = []
    for period in periods:
        chunk = test[month == period]
        if len(chunk) < 50:
            continue
        scores.append(skill(model.predict(chunk[cols]), chunk[target], ref(chunk)))
    scores = [s for s in scores if np.isfinite(s)]
    if len(scores) < 2 or scores[0] <= 0:
        return np.nan
    return float(np.clip(scores[-1] / scores[0], 0.0, 1.0))


def input_loss_robustness(model, X, obs, ref) -> float:
    """Skill retained with the worst single feed unavailable.

    Models that can marginalise a missing input analytically do so; the rest fall
    back to mean substitution, which is what a deployment would otherwise have to
    do. The distinction the taxonomy draws -- graceful versus silent failure -- is
    exactly this, and it is why the fallback is not hidden.
    """
    base = skill(model.predict(X), obs, ref)
    if not np.isfinite(base) or base <= 0 or X.shape[1] < 2:
        return np.nan
    worst = base
    for j in range(X.shape[1]):
        if hasattr(model, "predict_with_missing"):
            pred, _ = model.predict_with_missing(X, missing=[X.columns[j]])
        else:
            Xd = X.copy()
            Xd.iloc[:, j] = X.iloc[:, j].mean()
            pred = model.predict(Xd)
        worst = min(worst, skill(pred, obs, ref))
    return float(np.clip(worst / base, 0.0, 1.0))


# --------------------------------------------------------------------------- #
# Interpretability
# --------------------------------------------------------------------------- #

#: Share of parameters carrying physical meaning, by family. A model acting on
#: rotated components has parameters that are combinations of inputs rather than
#: inputs, so they carry less physical meaning even though the map is linear.
_PHYSICAL_PARAMETER_SHARE = {
    "GaussprLinear": 1.0,
    "GaussianGLM": 1.0,
    "SvmLinear": 1.0,
    "Ridge": 1.0,
    "Lasso": 1.0,
    "ElasticNet": 1.0,
    "HuberRegressor": 1.0,
    "PrincipalComponentRegression": 0.4,   # acts on rotated components
    "RandomForestRegressor": 0.15,         # split thresholds, not coefficients
    "ExtraTreesRegressor": 0.15,
    "HistGradientBoostingRegressor": 0.1,
    "MLPRegressor": 0.05,
}

#: Share of reruns identical given pinned inputs and seed.
_REPRODUCIBILITY = {
    "GaussprLinear": 1.0,      # closed-form solve
    "GaussianGLM": 1.0,
    "PrincipalComponentRegression": 1.0,
    "Ridge": 1.0,
    "Lasso": 0.98,             # coordinate descent, tolerance-dependent
    "ElasticNet": 0.98,
    "HuberRegressor": 0.95,
    "SvmLinear": 0.95,         # iterative SMO
    "RandomForestRegressor": 0.9,          # seeded, but thread-order sensitive
    "ExtraTreesRegressor": 0.9,
    "HistGradientBoostingRegressor": 0.9,
    "MLPRegressor": 0.7,       # stochastic optimisation
}


def feature_attribution(model, X, background) -> float:
    """How concentrated the exact Shapley attribution is.

    1.0 means one feature explains the output; low means the explanation is
    spread thin. Reported as ``1 - (features carrying 90% / total features)``.
    """
    try:
        imp = ip.importance(model, X, background)
    except TypeError:
        return np.nan
    if imp.empty:
        return np.nan
    need = ip.concentration(imp, 0.9)
    return float(np.clip(1.0 - (need - 1) / max(len(imp) - 1, 1), 0.0, 1.0))


def _family_name(model) -> str:
    """Name of the estimator, unwrapping a scaling pipeline."""
    steps = getattr(model, "named_steps", None)
    if steps:
        return type(list(steps.values())[-1]).__name__
    return type(model).__name__


def structural_transparency(model, n_features: int, effective_dof: float) -> float:
    """Physical meaning of the parameters, discounted by how many there are."""
    share = _PHYSICAL_PARAMETER_SHARE.get(_family_name(model), 0.2)
    if np.isfinite(effective_dof) and n_features > 0:
        # Spending fewer effective parameters than features is a transparency
        # gain: the fit is simpler than the design allows.
        thrift = float(np.clip(1.0 - effective_dof / (n_features + 1), 0.0, 1.0))
    else:
        thrift = 0.5
    return float(np.clip(0.6 * share + 0.4 * thrift, 0.0, 1.0))


def reproducibility(model) -> float:
    return _REPRODUCIBILITY.get(_family_name(model), 0.5)


def forecast_auditability(arch, card, n_models: int, n_features: int) -> dict:
    """The auditability metrics a forecast candidate can honestly carry.

    The forecast half scored NONE of this axis, so a manifest weighting
    auditability at 25% got a forecast ranking on the other two and a notice
    saying so. Two of the three metrics never needed a fit.

    `protocols.ModelMetric` already provides for this: a metric may declare
    `assigned_per_family` and be supplied as a constant per model card, which
    is precisely what `structural_transparency` and `reproducibility` are.
    They want the estimator's family, not its fitted state.

    WHAT IS NOT MEASURED, and why it is left blank rather than filled:

    `feature_attribution` needs a fitted model and a background sample. A
    rolling-origin backtest has one fitted model per refit, not one to
    interrogate; the last is a defensible choice and so is none, but inventing
    a number for an axis is how an unmeasured quantity becomes a ranked one.

    `effective_dof` is likewise unavailable, for the same reason, so
    `structural_transparency` falls back to its own neutral thrift term and
    the value reflects the family alone. That is comparable across the
    forecast half -- which is where it is normalised -- and not across halves.

    AN ARCHITECTURE THAT FITS NOTHING gets no value from its card. The runner
    crosses every architecture with every learner, so `Ridge/persistence` and
    `Huber/persistence` exist and are the same model: persistence ignores the
    learner entirely, and on the building example all eleven scored an
    identical 44.879 RMSE. Reading the card would hand them eleven different
    auditability scores for one model, and credit a zero-parameter rule with
    Ridge's transparency. `n_models == 0` is the architecture saying it fits
    nothing; such an architecture may DECLARE its own constants, and the
    framework will not invent them on its behalf.

    OPERATIONAL TRANSPARENCY IS DISCOUNTED BY HOW MANY MODELS YOU OPERATE.
    The idea is Guntersville's forecast exporter's, and it is right: an
    exactly-attributable learner replicated 384 times is not transparent in
    operation, and nobody audits 384 fits. `n_models` is the count an
    operator trains, monitors and retrains, so it discounts the family's own
    transparency rather than sitting only on the cost axis where it cannot
    reach the question a reader is actually asking.
    """
    def _transparency(m):
        base = structural_transparency(m, n_features, float("nan"))
        if n_models <= 1:
            return base
        return base * (0.5 if n_models <= 16 else 0.25)

    out: dict = {}
    jobs = (("reproducibility", lambda m: reproducibility(m)),
            ("structural_transparency", _transparency))
    for name, measure in jobs:
        declared = getattr(arch, name, None)
        if isinstance(declared, (int, float)) and not isinstance(declared, bool):
            out[name] = float(declared)
            continue
        if n_models >= 1 and card is not None:
            try:
                out[name] = float(measure(card.factory()))
                continue
            except Exception:                            # noqa: BLE001
                pass
        out[name] = float("nan")
    return out

# --------------------------------------------------------------------------- #
# Bundle
# --------------------------------------------------------------------------- #

def score_candidate(model, model_factory, train, test, cols, target,
                    date_col: str = "date", effective_dof: float = np.nan,
                    n_inputs: int = None, ref_fn=None) -> dict:
    """Every taxonomy metric for one fitted candidate, plus gate inputs.

    `ref_fn` is the reference baseline, as a callable from frame to array.
    It defaults to the hour-of-year climatology, which is the right choice for
    a quantity governed by season and the wrong one for a quantity governed by
    the working week -- so a project whose target is the latter passes its own.
    The manifest makes this an explicit field precisely because every accuracy
    number downstream is a ratio against it: a reference chosen badly does not
    make the scores wrong, it makes them flattering, which is harder to see.
    """
    if ref_fn is None:
        ref_fn = climatology_baseline(train, target, date_col)
    ref_te = ref_fn(test)
    Xte, yte = test[cols], test[target]

    t0 = time.perf_counter()
    pred = model.predict(Xte)
    runtime = (time.perf_counter() - t0) / max(len(Xte), 1) * 24  # per 24-step run

    return {
        # accuracy
        "level_skill": level_skill(pred, yte, ref_te),
        "shape_skill": shape_skill(pred, yte, ref_te),
        "tail_skill": tail_skill(pred, yte, ref_te),
        "crps_skill": crps_skill(model, Xte, yte, ref_te),
        # Honesty of the stated uncertainty, kept separate from CRPS:
        # CRPS mixes calibration with sharpness, so a model can trade a
        # dishonest interval for a tight one and come out level.
        "interval_calibration": interval_calibration(model, Xte, yte, ref_te),
        "measured_coverage": measured_coverage(model, Xte, yte),
        # maintainability
        "drift_robustness": drift_robustness(model_factory, train, test, cols,
                                             target, date_col),
        "input_loss_robustness": input_loss_robustness(model, Xte, yte, ref_te),
        "dependency_surface": int(n_inputs if n_inputs is not None else len(cols)),
        # interpretability
        "feature_attribution": feature_attribution(model, Xte, train[cols]),
        "structural_transparency": structural_transparency(
            model, len(cols), effective_dof),
        "reproducibility": reproducibility(model),
        # gate inputs
        "runtime_seconds": float(runtime),
        "is_probabilistic": hasattr(model, "predict_sd"),
        "inputs_available": True,
    }


def persistence_baseline(train: pd.DataFrame, target: str,
                         date_col: str = "date"):
    """Reference forecast: the last value observed before the row.

    The honest floor for a forecast, and usually a far harder one to beat
    than a climatology. On the reservoir archive the gage reading at issue
    time correlates 0.998 with the verifying observation at 24 hours and
    still 0.901 at 384; holding it flat for sixteen days beats the
    climatological spread by 56%. Scoring a forecast against a seasonal mean
    while persistence is available is not a skill score, it is a compliment.

    Two frame shapes are handled, because a forecast archive and a plain
    series are both legitimate inputs:

      with `analysis_time`   the value observed at the ORIGIN is held flat
                             across every lead, which is what persistence
                             means for a forecast
      without it             the last observed value strictly before each
                             timestamp

    Falls back to the training mean where no prior observation exists, which
    degrades the reference rather than dropping the rows that depend on it.
    """
    hist = train[[date_col, target]].dropna().sort_values(date_col)
    if hist.empty:
        raise ValueError("no training rows with an observed target")
    overall = float(hist[target].mean())
    times = pd.DatetimeIndex(hist[date_col]).to_numpy()
    values = hist[target].to_numpy(dtype="float64")

    def reference(frame: pd.DataFrame) -> np.ndarray:
        # The origin where the frame has one; otherwise the row's own time.
        #
        # The side differs, and it matters. At an ORIGIN the observation is
        # available -- that is what "issue time" means -- so the lookup is
        # inclusive. On a plain series the row's own observation is the thing
        # being predicted, so the lookup must stop strictly before it.
        #
        # Getting this wrong is quiet: an exclusive lookup at the origin
        # makes the reference one step staler than the forecasts it is
        # scoring, which inflates everyone's skill. Measured on the building
        # example, a persistence ARCHITECTURE scored 0.052 against a
        # persistence REFERENCE, when the only honest answer is zero.
        if "analysis_time" in frame.columns:
            at = pd.DatetimeIndex(frame["analysis_time"]).to_numpy()
            side = "right"
        else:
            at = pd.DatetimeIndex(frame[date_col]).to_numpy()
            side = "left"
        pos = np.searchsorted(times, at, side=side) - 1
        out = np.where(pos >= 0, values[np.clip(pos, 0, len(values) - 1)],
                       np.nan)
        return np.where(np.isfinite(out), out, overall)

    return reference


persistence_baseline.kind = "reference"


def skill_floor(train: pd.DataFrame, test: pd.DataFrame, target: str,
                reference: np.ndarray, date_col: str = "date") -> dict:
    """What a model that knows NOTHING scores against this reference.

    A skill score is a ratio, so its zero is wherever the reference sits --
    not at zero. If the reference is weaker than a constant, then predicting
    that constant beats it and scores well above zero while knowing nothing,
    and every candidate inherits the same free head start.

    Measured on a synthetic fixture whose reference was noise, a model
    fitted on SHUFFLED labels scored 0.296, and a constant scored 0.296
    against the same reference. On the reservoir record the same check
    returns 0.000, because an hour-of-year climatology is a strong reference
    for a seasonal quantity. Both numbers are worth having; only one of them
    is reassuring, and nothing in the framework used to report either.

    Returns the floor, which trivial predictor reached it, and a verdict:

        ok        the reference beats every trivial predictor
        weak      a trivial predictor scores materially above zero, so
                  every skill number on this bench is inflated by roughly
                  that much
    """
    obs = test[target].to_numpy(dtype="float64")
    ref = np.asarray(reference, dtype="float64")
    hist = train[[date_col, target]].dropna()
    if hist.empty or not np.isfinite(obs).any():
        return {}

    trivial: dict[str, np.ndarray] = {
        # The cheapest thing anyone could do.
        "constant (train mean)": np.full(len(obs), float(hist[target].mean())),
        # Harder to beat than it sounds on a slow-moving quantity.
        "persistence": persistence_baseline(train, target, date_col)(test),
    }
    scores = {k: level_skill(v, obs, ref) for k, v in trivial.items()}
    scores = {k: v for k, v in scores.items() if np.isfinite(v)}
    if not scores:
        return {}

    best = max(scores, key=scores.get)
    floor = float(scores[best])
    return {
        "floor": round(floor, 4),
        "by": best,
        "scores": {k: round(float(v), 4) for k, v in scores.items()},
        # 0.05 is a judgement, and a lenient one: a reference handing every
        # candidate five points of free skill is already misleading, and
        # anything above that is not a reference, it is a handicap.
        "verdict": "ok" if floor <= 0.05 else "weak",
    }


def interval_calibration(model, X, obs, ref=None, nominal: float = 0.95,
                         include_noise: bool = True) -> float:
    """Does the model's stated uncertainty match its actual errors?

    A predictive interval is a claim with a frequency attached: a 95% band
    should contain the observation 95% of the time. Measured on this
    project's own bench, candidate bands cover anywhere from 46% to 100% of
    the held-out window -- the first is overconfident by roughly a factor of
    two, the second is so wide it excludes nothing, and both sit in the same
    ranking as a well-calibrated model with no way to tell them apart.

    CRPS penalises miscalibration, but it mixes it with sharpness into one
    number, so a model can trade a dishonest interval for a tight one and
    come out level. This measures only the honesty.

    Returns 1 at perfect calibration, falling linearly to 0 as measured
    coverage departs from nominal. Both directions are penalised: an
    interval that covers everything has told the reader nothing, and is a
    different failure from one that covers half, not a lesser one.

    MEASURE THE BAND THAT MAKES THE CLAIM. `include_noise` defaults True.
    A 95% band is a statement about where the next OBSERVATION falls, and
    only the predictive band makes it. The latent band describes the mean
    function: with a few thousand training rows it is narrow by
    construction and is not meant to contain observations at all, so
    scoring its coverage against a nominal 95% asks it for something it
    never claimed and marks every honest model down.

    This defaulted False for a while, and the reason is worth keeping. The
    predictive band was unusable -- `GaussprLinear` added `var`, a
    regularisation constant, as though it were an observation-noise
    variance, giving an sd of 2.1 to 65.5 degC against a mean absolute
    error near 0.6. It covered 100% of observations at every setting, so
    every GPR candidate scored 0.947 and the metric separated nothing. The
    response then was to measure the band the panel drew instead, which
    made the metric discriminate again by pointing it at a quantity that
    was never a 95% claim.

    That treated the symptom. The cause was the model, and it is fixed:
    the GP amplitude is now fitted rather than pinned at 1, so the
    predictive band means what it says and separates candidates on this
    record 0.87 / 0.66 / 0.37 across the published noise grid.
    """
    sd_fn = getattr(model, "predict_sd", None)
    if sd_fn is None:
        return float("nan")
    try:
        try:
            sd = sd_fn(X, include_noise=include_noise)
        except TypeError:
            sd = sd_fn(X)
    except Exception:                                    # noqa: BLE001
        return float("nan")
    if sd is None:
        return float("nan")

    sd = np.asarray(sd, dtype="float64")
    mu = np.asarray(model.predict(X), dtype="float64")
    y = np.asarray(obs, dtype="float64")
    m = np.isfinite(sd) & np.isfinite(mu) & np.isfinite(y) & (sd > 0)
    if m.sum() < 30:
        return float("nan")

    z = 1.959963984540054                      # two-sided 95%
    if abs(nominal - 0.95) > 1e-9:
        from scipy.stats import norm as _norm
        z = float(_norm.ppf(0.5 + nominal / 2.0))
    hit = np.abs(y[m] - mu[m]) <= z * sd[m]
    covered = float(hit.mean())

    # Linear in the coverage error, normalised by the larger distance to an
    # endpoint so the two directions are comparable: at nominal 0.95 there
    # is 0.95 of room below and 0.05 above, and dividing by a single
    # constant would make over-wide intervals look catastrophic and
    # overconfident ones look mild.
    room = max(nominal, 1.0 - nominal)
    return float(np.clip(1.0 - abs(covered - nominal) / room, 0.0, 1.0))


interval_calibration.kind = "model"


def measured_coverage(model, X, obs, nominal: float = 0.95,
                      include_noise: bool = True) -> float:
    """The raw fraction covered, for reporting beside the score.

    Defaults to the predictive band for the same reason as
    `interval_calibration`: it is the band that makes a 95% claim.
    """
    sd_fn = getattr(model, "predict_sd", None)
    if sd_fn is None:
        return float("nan")
    try:
        try:
            sd = sd_fn(X, include_noise=include_noise)
        except TypeError:
            sd = sd_fn(X)
    except Exception:                                    # noqa: BLE001
        return float("nan")
    if sd is None:
        return float("nan")
    sd = np.asarray(sd, dtype="float64")
    mu = np.asarray(model.predict(X), dtype="float64")
    y = np.asarray(obs, dtype="float64")
    m = np.isfinite(sd) & np.isfinite(mu) & np.isfinite(y) & (sd > 0)
    if m.sum() < 30:
        return float("nan")
    return float((np.abs(y[m] - mu[m]) <= 1.959963984540054 * sd[m]).mean())
