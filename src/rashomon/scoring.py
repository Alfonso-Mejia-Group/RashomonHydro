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
                         date_col: str = "date",
                         gap_policy: str = "interpolate") -> callable:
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

    `gap_policy` is the manifest's, and it is a real choice now. The schema
    has offered `interpolate` and `overall_mean` since the manifest existed,
    with a paragraph explaining what each does; only the first was ever
    implemented, so a project selecting the second got the first and was told
    nothing. `overall_mean` is the pre-correction behaviour and exists to
    reproduce an older result -- an escape hatch that does not open is not an
    escape hatch. Review finding H3.
    """
    if gap_policy not in ("interpolate", "overall_mean"):
        raise ValueError(
            f"climatology_baseline: unknown gap_policy {gap_policy!r}; "
            f"available: interpolate, overall_mean")

    key = train[date_col].dt.dayofyear * 24 + train[date_col].dt.hour
    table = train.groupby(key)[target].mean()
    overall = float(train[target].mean())

    full = table.reindex(range(1, 367 * 24))
    if gap_policy == "interpolate":
        filled = (pd.concat([full, full, full])
                  .interpolate(method="linear", limit_direction="both")
                  .iloc[len(full):2 * len(full)])
        filled.index = full.index
    else:
        # Every uncovered key resolves to the annual mean -- the seasonal
        # cycle deleted exactly where coverage is thinnest. On this record
        # that inflated MSE_ref elevenfold. It is wrong, it is documented as
        # wrong, and it is selectable because reproducing a published number
        # is a legitimate need.
        filled = full.fillna(overall)

    def predict(frame: pd.DataFrame) -> np.ndarray:
        k = frame[date_col].dt.dayofyear * 24 + frame[date_col].dt.hour
        return k.map(filled).fillna(overall).to_numpy(dtype="float64")

    return predict


climatology_baseline.kind = "reference"

#: A reference that LEARNS, so it must be fitted on the training partition
#: alone. The runner enforces this by default: a reference factory is handed
#: history ending at the training boundary unless it declares otherwise.
#:
#: What goes wrong when it is not. This table is an hour-of-year mean, and
#: the reservoir record is thin at exactly the hour-of-year keys the
#: selection window opens on -- the archive starts 2021-07-15 and the gage is
#: out 2022-07 to 2022-10, so early-July keys had ONE contributing year. The
#: Guntersville scripts filtered the training rows on `analysis_time`, not
#: `valid_time`, which keeps every observation a pre-boundary origin verified
#: against: 384 h, sixteen days, into the window the table then scores. On
#: those rows the "reference" was the observation, exactly, and a reference
#: with zero error hands every candidate a skill of zero where it has earned
#: more -- or, where the table is used as a model component, hands damped
#: persistence the answer.
climatology_baseline.needs_full_record = False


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


#: Error statistics `skill_vs_reference` can be asked for. A skill score is a
#: ratio of the SAME statistic computed two ways, so the choice changes what
#: "accuracy" means on the axis, not merely its scale: MSE weights one large
#: error like four errors half its size and MAE does not.
_STATISTICS = {
    "mse": lambda p, o: gm.mse(p, o),
    "mae": lambda p, o: float(np.nanmean(np.abs(
        np.asarray(p, dtype="float64").ravel()
        - np.asarray(o, dtype="float64").ravel()))),
}


def skill_vs_reference(pred, obs, ref, statistic: str = "mse",
                       subset: dict = None) -> float:
    """1 - stat/stat_ref, clipped at 0, optionally on a subset of rows.

    This is what `builtin:skill_vs_reference` resolves to. It used to resolve
    to `level_skill`, which takes no parameters at all -- while all three
    shipped manifests declare `params: {statistic: mse}` on it and two of
    them also declare `subset: {quantile_above: 0.9}`. The registry's own
    docstring for the builtin promised "`subset` selects rows first". Nothing
    read either one. Review finding H3.

    `subset` supports one selector, `quantile_above`, because that is the one
    the manifests ask for and inventing the rest would be writing an API with
    no caller. An unknown selector RAISES rather than being ignored, which is
    the whole point of the finding: a filter that silently does nothing turns
    a tail metric into a duplicate of the level metric, and the two then sit
    side by side on the same axis looking like independent evidence.
    """
    p = np.asarray(pred, dtype="float64").ravel()
    o = np.asarray(obs, dtype="float64").ravel()
    r = np.asarray(ref, dtype="float64").ravel()

    if statistic not in _STATISTICS:
        raise ValueError(
            f"skill_vs_reference: unknown statistic {statistic!r}; "
            f"available: {', '.join(sorted(_STATISTICS))}")

    for key, value in (subset or {}).items():
        if key != "quantile_above":
            raise ValueError(
                f"skill_vs_reference: unknown subset selector {key!r}; "
                f"available: quantile_above")
        cut = np.nanquantile(o, float(value))
        mask = o >= cut
        # The same floor `tail_skill` has always used. A quantile of a
        # handful of rows is not a tail, it is an anecdote.
        if mask.sum() < 10:
            return np.nan
        p, o, r = p[mask], o[mask], r[mask]

    fn = _STATISTICS[statistic]
    s_m, s_r = fn(p, o), fn(r, o)
    if not np.isfinite(s_r) or s_r <= 0:
        return np.nan
    return float(np.clip(1.0 - s_m / s_r, 0.0, 1.0))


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


def shape_skill(pred, obs, ref, window_hours: int = 24 * 7) -> float:
    """Agreement on peak magnitude and timing within rolling windows.

    Scheduling decisions -- reservoir release, unit commitment -- bind on when the
    peak arrives, not on the average level. Scored as the complement of the
    normalised peak-timing and peak-magnitude error, relative to the baseline.

    The parameter was called `window` while every manifest declaring it wrote
    `window_hours`, so the appliances bench asked for a 24-hour window and was
    scored on 168-hour ones. Renamed rather than aliased: an alias keeps both
    spellings alive and the next manifest picks the wrong one again. Review
    finding H3.
    """
    window = int(window_hours)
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
    # Baseline distribution: the reference mean, with a spread measured on
    # the SCORED window -- `obs` and `ref` are both the scored window here.
    #
    # The comment said "the training residual spread" and the code never read
    # the training window. The difference is not cosmetic: the reference gets
    # its spread fitted in-sample while the model's comes from a fit it made
    # before seeing these rows, so the baseline is handed an advantage the
    # model is denied.
    #
    # That bias runs AGAINST the model, which is the safe direction -- CRPS
    # skill reported here is conservative and cannot flatter a candidate --
    # and a probe found it moved no published number. Making the reference
    # out-of-sample is a defensible change, but it would move every CRPS
    # figure in the paper, so it is a decision to take deliberately rather
    # than a comment to quietly correct in the other direction.
    ref_sd = np.full(len(obs), float(np.nanstd(np.asarray(obs) - np.asarray(ref))))
    crps_r = gm.crps_gaussian(ref, ref_sd, obs)
    if not np.isfinite(crps_r) or crps_r <= 0:
        return np.nan
    return float(np.clip(1.0 - crps_m / crps_r, 0.0, 1.0))


# --------------------------------------------------------------------------- #
# Maintainability
# --------------------------------------------------------------------------- #

#: First-month skill below which "skill retained" is not a question worth
#: answering, and `drift_robustness` reports 0.0 rather than a ratio.
#:
#: A STATED CHOICE, not a measured constant, and it is load-bearing, so it is
#: here rather than buried in a signature. The metric is a ratio, and a ratio
#: of two numbers this small is two noise terms dividing each other: it lands
#: near 1.0 by arithmetic and is then read as "no decay".
#:
#: What that was worth, measured on the shipped appliances bench: the 21
#: candidates with any skill at all held between 0.001 and 0.044 of it, and
#: scored a MEAN drift_robustness of 0.946, twelve of them above 0.95. The
#: bench's own top row -- `SVR-linear - indoor_only+ma1r`, level_skill
#: 0.001 -- carried a drift score of exactly 1.000. It retained all of
#: nothing, and the maintainability axis paid it for the stability.
#:
#: 0.05 zeroes this metric for every candidate on that bench, which is a
#: large claim and the right one: nothing there is 5% better than a
#: weekday-hour profile, so there is no model whose decay is worth
#: describing. It is also the conclusion the acceptance threshold reaches
#: independently -- no candidate comes within 70% of the declared 4,900 Wh^2
#: (see `sets.acceptance_set`). Two different gates agreeing is the reason
#: to believe the number, not the fact that it was convenient.
MIN_INITIAL_SKILL = 0.05


def drift_robustness(model_factory, train, test, cols, target,
                     date_col: str = "date", months: int = 3,
                     min_initial_skill: float = None, ref_fn=None) -> float:
    """Skill retained per month since the last fit.

    Fit once at the start of the evaluation period, then score each subsequent
    month. The reported value is the ratio of the last month's skill to the
    first's -- 1.0 means no decay, which sets the retraining cadence.

    NaN means NOT MEASURED and 0.0 means MEASURED AT NOTHING, and the two are
    never interchangeable here. Everything downstream renormalises an axis
    over the metrics that carry a value, so a NaN is an abstention that
    redistributes the candidate's score onto its other metrics. Returning one
    for a model that simply failed hands it that redistribution as a reward.
    """
    model = model_factory().fit(train[cols], train[target])
    # The bench's OWN reference, when the caller has one.
    #
    # This built its own hour-of-year climatology and scored against that,
    # while every accuracy metric on the same candidate scored against the
    # reference the manifest declares. Two axes, two baselines, no mention
    # of it anywhere -- so "drift_robustness 1.000" could mean "stable
    # against a baseline this project never chose".
    #
    # Measured on the appliances bench, whose declared reference is a
    # weekday-hour profile: the top candidate holds a level_skill of 0.001
    # against that profile and a drift_robustness of exactly 1.000 against
    # the climatology built here. The dataset is four and a half months
    # long, so an hour-of-year climatology has barely any year to key on and
    # is weak; beating it is easy, retaining that is easy, and the
    # maintainability axis paid for both. This is the mechanism behind
    # review finding H1's symptom -- a model with no skill scoring 1.0 on
    # the axis -- and it is neither of the two paths the finding names.
    ref = ref_fn if ref_fn is not None else climatology_baseline(
        train, target, date_col)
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
    # Not measurable: fewer than two months we could score at all. The axis
    # renormalises over the metrics that were measured, which is right --
    # a gap in the bench must not be charged to the candidate.
    if len(scores) < 2:
        return np.nan
    # Measured, and the worst result there is: no skill to retain. This
    # returned NaN too, and the two were then indistinguishable downstream.
    #
    # That is review finding H1, and the direction of the error is the
    # problem: the renormalisation written to protect candidates from the
    # BENCH's gaps was silently protecting bad candidates from their own
    # result. A model with no skill in the first month had its maintainability
    # axis scored on whatever else was available -- typically the column
    # count, where fewer inputs scores better -- so being useless and small
    # could return 1.0 on the axis. On the appliances bench that is how
    # zero-skill models reached the top of the table.
    #
    # Zero, not NaN: "retains none of its skill" is a true and measured
    # statement about a model that had none to begin with, and it is the
    # statement an operator needs. NaN says "we did not look".
    #
    # The threshold is MIN_INITIAL_SKILL rather than zero, because the
    # boundary that matters is not where the denominator changes sign but
    # where it stops carrying information. `scores[0] <= 0` alone left the
    # appliances bench's entire top eight untouched: every one of them had a
    # first-month skill just above zero and a drift score just below one.
    # `max(0.0, ...)` so that a caller lowering the floor cannot reach the
    # division. The sign guard is not an instance of the magnitude guard, it
    # is what keeps `scores[0]` in the denominator finite, and a parameter
    # must not be able to switch it off -- passing -1.0 here raised
    # ZeroDivisionError on a model that scored exactly 0.000.
    floor = max(0.0, MIN_INITIAL_SKILL if min_initial_skill is None
                else float(min_initial_skill))
    if scores[0] <= floor:
        return 0.0
    return float(np.clip(scores[-1] / scores[0], 0.0, 1.0))


def input_loss_robustness(model, X, obs, ref,
                          marginalise_when_supported: bool = True) -> float:
    """Skill retained with the worst single feed unavailable.

    Models that can marginalise a missing input analytically do so; the rest fall
    back to mean substitution, which is what a deployment would otherwise have to
    do. The distinction the taxonomy draws -- graceful versus silent failure -- is
    exactly this, and it is why the fallback is not hidden.

    NaN means not measured -- no baseline, or a single feed, so there is no
    worst one to drop. 0.0 means measured: the model had no skill to retain.
    See the longer note in `drift_robustness`; conflating the two is review
    finding H1.
    """
    base = skill(model.predict(X), obs, ref)
    # Not measurable: no baseline to compare against, or a single feed, so
    # there is no "worst input lost" to take. NaN, and the axis renormalises.
    if not np.isfinite(base) or X.shape[1] < 2:
        return np.nan
    # Measured: nothing to lose. See the note in `drift_robustness` -- this
    # returned NaN for the same reason and bought the same undeserved axis
    # score (review finding H1), and the same ratio argument applies to a
    # denominator just above zero.
    if base <= MIN_INITIAL_SKILL:
        return 0.0
    worst = base
    for j in range(X.shape[1]):
        # All three manifests declare `marginalise_when_supported: true` and
        # none of them was read; the behaviour was unconditional. Setting it
        # false forces the mean-substitution fallback on every model, which
        # is what a deployment that cannot marginalise actually faces -- and
        # it is the comparison that shows what the capability is worth.
        if marginalise_when_supported and hasattr(model, "predict_with_missing"):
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


def family_transparency(model) -> float:
    """How much of this family's parameters carry physical meaning.

    The first half of `structural_transparency`, on its own, for the one
    caller that genuinely cannot have the second: a rolling-origin backtest
    has no single fitted model to count parameters in. It is a property of
    the FAMILY, so it needs no fit, and saying so in the name is the point
    -- it is a different quantity from the one below and must not be mixed
    into the same column by a silent fallback.
    """
    return float(np.clip(
        _PHYSICAL_PARAMETER_SHARE.get(_family_name(model), 0.2), 0.0, 1.0))


def structural_transparency(model, n_features: int, effective_dof: float) -> float:
    """Physical meaning of the parameters, discounted by how many there are.

    ABSTAINS when the effective degrees of freedom are not computable. This
    used to substitute a thrift of 0.5, and the substitution was worth more
    than any thrift a real model could earn: a linear SVR, whose complexity
    the port cannot measure at all, scored 0.80, while an OLS fit -- whose
    complexity is exactly known and exactly maximal -- scored 0.60. Not
    knowing outranked knowing, by 0.20, on the interpretability axis. On
    the reservoir bench 64 of 416 candidates were scored at that invented
    0.80, including every SVR-linear, and the leader is an SVR-linear.

    Review finding H5. It is the same defect as H1 wearing different
    clothes: a measurement that did not happen was given a value instead of
    an absence. NaN means NOT MEASURED, and the axis renormalises over the
    metrics that were; 0.5 meant "measured, and middling", which was false.
    """
    if not (np.isfinite(effective_dof) and n_features > 0):
        return float("nan")
    # Spending fewer effective parameters than features is a transparency
    # gain: the fit is simpler than the design allows.
    thrift = float(np.clip(1.0 - effective_dof / (n_features + 1), 0.0, 1.0))
    return float(np.clip(0.6 * family_transparency(model) + 0.4 * thrift,
                         0.0, 1.0))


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
    used to cross every architecture with every learner unconditionally, so
    `Ridge/persistence` and `Huber/persistence` both existed and were the
    same model: persistence ignores the learner entirely, and on the building
    example all eleven scored an identical 44.879 RMSE. Reading the card
    would have handed them eleven different auditability scores for one
    model, and credited a zero-parameter rule with Ridge's transparency.
    `n_models == 0` is the architecture saying it fits nothing; such an
    architecture may DECLARE its own constants, and the framework will not
    invent them on its behalf.

    Those eleven rows are now one: `cli.run_forecast` MEASURES whether an
    architecture ever called the factory it was handed and scores it once if
    it did not (review finding M6). This guard is no longer the only thing
    standing between a flat line and Ridge's transparency, and it is kept for
    the case it was always the wrong shape to catch: `n_models` is a
    DECLARATION, and an architecture that fits something of its own making
    can declare 0 while reading its card, or declare 1 while reading nothing.
    The runner's measurement decides, and it now passes `card=None` wherever
    the run proved the card went unread -- so where the two disagree, the
    fact wins and the run says which was which.

    OPERATIONAL TRANSPARENCY IS DISCOUNTED BY HOW MANY MODELS YOU OPERATE.
    The idea is Guntersville's forecast exporter's, and it is right: an
    exactly-attributable learner replicated 384 times is not transparent in
    operation, and nobody audits 384 fits. `n_models` is the count an
    operator trains, monitors and retrains, so it discounts the family's own
    transparency rather than sitting only on the cost axis where it cannot
    reach the question a reader is actually asking.
    """
    def _transparency(m):
        # The family term, asked for by name. This called
        # `structural_transparency` with a NaN dof and relied on its
        # fallback, so the half's values carried a constant +0.2 that no
        # model had earned -- and because the discount below is
        # MULTIPLICATIVE, that constant did not cancel: it reordered
        # candidates whose `n_models` differ.
        base = family_transparency(m)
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

def call_metric(kind: str, fn, kwargs: dict, ctx: dict):
    """One declared metric, called by the convention its `kind` names.

    The kinds are calling conventions, and until review finding H3 none of
    them was load-bearing: every builtin was invoked from a hardcoded list in
    `score_candidate`, so a `kind` that did not match its function produced
    no error anywhere. Four of eleven did not match.

    `features` is deliberately absent. It is dispatched by the runner, which
    holds the provenance map recording which engineered column came from
    which sensor; this function sees a column list and would have to guess.
    See `complexity.distinct_sensors`.
    """
    if kind == "prediction":
        return fn(ctx["pred"], ctx["obs"], ctx["ref"], **kwargs)
    if kind == "model":
        return fn(ctx["model"], ctx["X"], ctx["obs"], ctx["ref"], **kwargs)
    if kind == "refit":
        return fn(ctx["model_factory"], ctx["train"], ctx["test"],
                  ctx["cols"], ctx["target"], ctx["date_col"],
                  ref_fn=ctx["ref_fn"], **kwargs)
    if kind == "attribution":
        return fn(ctx["model"], ctx["X"], ctx["background"], **kwargs)
    raise ValueError(f"score_candidate cannot dispatch metric kind {kind!r}")


def score_candidate(model, model_factory, train, test, cols, target,
                    date_col: str = "date", effective_dof: float = np.nan,
                    n_inputs: int = None, ref_fn=None, specs=None) -> dict:
    """Every taxonomy metric for one fitted candidate, plus gate inputs.

    `ref_fn` is the reference baseline, as a callable from frame to array.
    It defaults to the hour-of-year climatology, which is the right choice for
    a quantity governed by season and the wrong one for a quantity governed by
    the working week -- so a project whose target is the latter passes its own.
    The manifest makes this an explicit field precisely because every accuracy
    number downstream is a ratio against it: a reference chosen badly does not
    make the scores wrong, it makes them flattering, which is harder to see.

    `specs` is what the MANIFEST declared: an iterable of
    `(name, kind, callable, kwargs)`. Each is computed by its own convention
    with its own declared parameters, and anything the manifest did not
    declare falls back to the standard bundle below.

    Passing None keeps the historical behaviour exactly -- the whole bundle,
    every parameter at its default -- which is the path `scripts/11` takes
    and the reason the reservoir numbers do not move.

    WHY THIS EXISTS. The bundle used to be the only truth. A manifest naming
    `builtin:shape_skill` with `params: {window_hours: 24}` got
    `shape_skill(pred, obs, ref)` at a 168-hour window, because the plugin
    name and its parameters reached the payload and the page and never
    reached a call. Configuration that looks like a control and operates
    nothing is worse than no configuration at all. Review finding H3.

    Each declared metric is computed ONCE: the bundle fills only what the
    manifest left out. `drift_robustness` refits a model per month, so
    computing it twice to honour a parameter would have been a real cost.
    """
    if ref_fn is None:
        ref_fn = climatology_baseline(train, target, date_col)
    ref_te = ref_fn(test)
    Xte, yte = test[cols], test[target]

    t0 = time.perf_counter()
    pred = model.predict(Xte)
    runtime = (time.perf_counter() - t0) / max(len(Xte), 1) * 24  # per 24-step run

    out: dict = {}
    if specs:
        ctx = {"pred": pred, "obs": yte, "ref": ref_te, "model": model,
               "X": Xte, "model_factory": model_factory, "train": train,
               "test": test, "cols": cols, "target": target,
               "date_col": date_col, "ref_fn": ref_fn,
               "background": train[cols]}
        for name, kind, fn, kwargs in specs:
            if fn is None or kind in ("assigned", "reference", "features"):
                continue
            # A plugin that raises ABSTAINS rather than killing the run, and
            # NaN here means exactly what it means everywhere else: not
            # measured. The alternative is one bad third-party metric ending
            # an eight-hour sweep at candidate 300 (review finding H1 on why
            # the distinction matters).
            try:
                out[name] = call_metric(kind, fn, dict(kwargs or {}), ctx)
            except Exception:
                out[name] = np.nan

    # The standard bundle, as thunks, so nothing the manifest already
    # declared is computed a second time.
    bundle = {
        # accuracy
        "level_skill": lambda: level_skill(pred, yte, ref_te),
        "shape_skill": lambda: shape_skill(pred, yte, ref_te),
        "tail_skill": lambda: tail_skill(pred, yte, ref_te),
        "crps_skill": lambda: crps_skill(model, Xte, yte, ref_te),
        # Honesty of the stated uncertainty, kept separate from CRPS:
        # CRPS mixes calibration with sharpness, so a model can trade a
        # dishonest interval for a tight one and come out level.
        "interval_calibration": lambda: interval_calibration(
            model, Xte, yte, ref_te),
        "measured_coverage": lambda: measured_coverage(model, Xte, yte),
        # maintainability
        "drift_robustness": lambda: drift_robustness(
            model_factory, train, test, cols, target, date_col, ref_fn=ref_fn),
        "input_loss_robustness": lambda: input_loss_robustness(
            model, Xte, yte, ref_te),
        "dependency_surface": lambda: int(
            n_inputs if n_inputs is not None else len(cols)),
        # interpretability
        "feature_attribution": lambda: feature_attribution(
            model, Xte, train[cols]),
        "structural_transparency": lambda: structural_transparency(
            model, len(cols), effective_dof),
        "reproducibility": lambda: reproducibility(model),
    }
    for name, make in bundle.items():
        if name not in out:
            out[name] = make()

    # Gate inputs, never manifest-declared and never overridable: they decide
    # whether a candidate is ranked at all, which is not a metric's business.
    out["runtime_seconds"] = float(runtime)
    out["is_probabilistic"] = hasattr(model, "predict_sd")
    out["inputs_available"] = True
    return out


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

#: The exception, and the reason the flag exists rather than a blanket rule.
#:
#: Persistence does not learn; it looks up the observation at the ORIGIN,
#: which is known at issue time by definition. Restricting its table to the
#: training partition would not remove a leak -- there is none to remove --
#: it would make the reference return one constant for every valid time after
#: the training boundary: a flat line masquerading as persistence, weak
#: enough to hand every candidate skill it had not earned. That exact
#: mistake scored a persistence ARCHITECTURE at 0.052 against a persistence
#: REFERENCE, where zero is the only honest answer (test_forecast_runner).
#:
#: A third-party reference that declares this is making the same claim: that
#: it reads only what was observable at each row's issue time. The default is
#: False because a reference that learns is the common case and the unsafe
#: one, and a default must fail towards the safe side.
persistence_baseline.needs_full_record = True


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


# The nominal levels the reliability curve is read at: 0.05 to 0.95.
# Symmetric about 0.5, so a band that covers everything and a band that
# covers nothing are equally far from honest and both score zero.
CALIBRATION_LEVELS = tuple(round(0.05 * i, 2) for i in range(1, 20))


def interval_calibration(model, X, obs, ref=None, levels=None,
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

    Returns 1 at perfect calibration, falling linearly to 0 as the model's
    stated uncertainty departs from its actual errors. Both directions are
    penalised: an interval that covers everything has told the reader
    nothing, and is a different failure from one that covers half, not a
    lesser one.

    READ AT MANY LEVELS, BECAUSE ONE LEVEL SATURATES. This scored coverage
    at a single nominal level, and coverage at one level cannot see past
    the point where a band covers everything. A band twice too wide and a
    band a thousand times too wide both cover 100% of the window, so they
    received the same score -- and that score was 0.947, because the whole
    over-wide failure mode had to fit in the 0.05 of coverage that lies
    above a nominal of 0.95. Every over-wide band, however absurd, scored
    in the top 5% of the scale, and one 1000x too wide beat a band 20% too
    narrow. The band that is useless outranked the band that is merely
    wrong.

    A band that is honest at 95% is also honest at 50% and at 10%, and an
    over-wide one fails those at once: a band twice too wide covers 20% of
    the window at a nominal 10%, not 10%. So the score is the mean absolute
    distance between the coverage curve and the diagonal, over
    `CALIBRATION_LEVELS`. The question the metric asks did not change; it
    is asked at nineteen levels instead of one, which is what makes the
    answer informative where it used to saturate.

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

    ls = np.asarray(CALIBRATION_LEVELS if levels is None else levels,
                    dtype="float64").ravel()
    if ls.size == 0 or np.any((ls <= 0.0) | (ls >= 1.0)):
        raise ValueError(
            "levels must be nominal coverages strictly between 0 and 1; "
            f"got {list(np.asarray(levels).ravel())!r}")

    # The standardised residual. Dividing by each row's own sd is what lets
    # a model with a varying band be scored at all: the question is whether
    # the claim is honest row by row, not whether one average width is.
    zres = np.abs((y[m] - mu[m]) / sd[m])

    # A band of +/- k*sd is read as a central interval under the normal the
    # model's `predict_sd` implies. That assumption was already here, as the
    # hardcoded 1.96 for 95%; it is simply load-bearing at more than one
    # level now, so it is stated rather than embedded in a constant.
    from scipy.stats import norm as _norm
    crit = _norm.ppf(0.5 + ls / 2.0)
    cov = (zres[None, :] <= crit[:, None]).mean(axis=1)

    # Mean absolute reliability error. A band that covers everything sits at
    # mean(1 - p) from honest, one that covers nothing at mean(p); for the
    # default symmetric grid both are 0.5, so both failure modes reach zero.
    dev = float(np.mean(np.abs(cov - ls)))
    worst = max(float(np.mean(ls)), float(np.mean(1.0 - ls)))
    return float(np.clip(1.0 - dev / worst, 0.0, 1.0))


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
    # Honour the nominal that was asked for. This took `nominal` and then
    # measured 95% regardless, so a manifest asking for an 80% band was told
    # how often the 95% one covered -- a number that is not wrong, just an
    # answer to a different question, reported under the name of the one
    # that was asked. Latent only because nothing could pass the argument
    # until builtin metric params started reaching their plugins.
    if abs(nominal - 0.95) <= 1e-9:
        z = 1.959963984540054
    else:
        from scipy.stats import norm as _norm
        z = float(_norm.ppf(0.5 + nominal / 2.0))
    return float((np.abs(y[m] - mu[m]) <= z * sd[m]).mean())
