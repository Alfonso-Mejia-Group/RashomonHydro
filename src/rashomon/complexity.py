"""Complexity measures for model selection across a Rashomon set.

Comparing "complexity" across a GP, an SVR, a PCR and a GLM needs a measure that
means the same thing in each.  Parameter counts do not: a linear-kernel GP has
``n`` dual coefficients but behaves like a shrunken ``p``-parameter linear model.

The measure that travels is **effective degrees of freedom** -- the trace of the
hat matrix, i.e. how many parameters the fit actually spends:

* OLS / GLM            ``edf = p + 1``
* PCR with k comps     ``edf = k + 1``
* GP-linear, noise v   ``edf = sum_i lambda_i / (lambda_i + v)``  over the
                       eigenvalues of the Gram matrix, which for a dot-product
                       kernel are the squared singular values of the scaled
                       design.  Always ``<= p``, and strictly less when the
                       shrinkage is doing anything.
* SVR-linear           no hat matrix; the fitted function is still linear in
                       ``p`` features, so ``p`` is reported as representational
                       complexity and the support-vector count separately.

This is what makes the manuscript's parsimony claim measurable rather than
rhetorical: it lets you say a GP-linear on 23 features is *simpler* than OLS on
the same 23 features, and by how much.

Complexity is not one number, though, so :func:`describe` returns the several
axes that a selection decision actually trades off -- statistical complexity,
how many inputs must be kept running, how many models must be maintained, and
whether the model admits direct attribution.
"""

from __future__ import annotations

from dataclasses import dataclass, asdict

import numpy as np
import pandas as pd

from . import transforms as tfm

from .models import (
    GaussprLinear,
    GaussianGLM,
    PrincipalComponentRegression,
    SvmLinear,
)

#: How directly a fitted model attributes its output to its inputs.
#: Ordered from most to least interpretable; used as a selection axis.
INTERPRETABILITY = {
    "linear-attribution": 0,   # output is a fixed linear function of the inputs
    "sparse-kernel": 1,        # linear in features but fit via support vectors
    "latent-projection": 2,    # acts on rotated components, not raw features
    "opaque": 3,
}


@dataclass
class ComplexityCard:
    """The complexity profile of one fitted candidate."""
    n_features: int
    effective_dof: float
    n_support_vectors: float
    n_models: int
    n_inputs_required: int
    interpretability: str
    interpretability_rank: int
    notes: str = ""

    def as_dict(self) -> dict:
        return asdict(self)


def effective_dof(model, X) -> float:
    """Trace of the hat matrix, or its closest analogue.

    Returns ``nan`` where no hat matrix exists (SVR), rather than inventing a
    number that would not be comparable.
    """
    X = np.asarray(X, dtype="float64")
    p = X.shape[1]

    if isinstance(model, GaussprLinear):
        # Gram eigenvalues of the scaled design == squared singular values.
        Xs = model.x_scaler_.transform(X)
        s = np.linalg.svd(Xs, compute_uv=False)
        lam = s ** 2
        # `var_`, not `var`. The declared `var` may be the string "ml",
        # which this read instead and died on; `var_` is what fit() settled
        # on and is always a float. The trailing underscore is the whole
        # convention for that distinction, and reading across it is the
        # defect. Accessed directly: on an unfitted model the line above
        # has already raised for `x_scaler_`, so a guard here would be
        # unreachable.
        var = model.var_
        # +1 for the intercept. The fit is on centred y, so the mean is
        # fitted and unpenalised -- exactly one degree of freedom, and the
        # centred design's eigenvalues do not carry it. Without it a linear
        # GP was credited with spending one parameter fewer than the OLS it
        # converges to as var -> 0, which is a transparency gain it had not
        # made. Every other branch here already counts it (+1).
        return float(np.sum(lam / (lam + float(var))) + 1.0)

    if isinstance(model, PrincipalComponentRegression):
        return float(model.pca_.n_components_ + 1)

    if isinstance(model, GaussianGLM):
        # Aliased columns were dropped, so charge only for what was fit.
        return float(len(model.kept_) + 1)

    if isinstance(model, SvmLinear):
        return float("nan")

    return float(p + 1)


def describe(
    model,
    X,
    n_models: int = 1,
    n_inputs_required: int = None,
    notes: str = "",
) -> ComplexityCard:
    """Build the complexity card for a fitted model."""
    X = np.asarray(X, dtype="float64")
    p = int(X.shape[1])

    if isinstance(model, SvmLinear):
        kind = "sparse-kernel"
        nsv = float(model.n_support_)
    elif isinstance(model, PrincipalComponentRegression):
        kind = "latent-projection"
        nsv = float("nan")
    elif isinstance(model, (GaussprLinear, GaussianGLM)):
        kind = "linear-attribution"
        nsv = float("nan")
    else:
        kind = "opaque"
        nsv = float("nan")

    return ComplexityCard(
        n_features=p,
        effective_dof=effective_dof(model, X),
        n_support_vectors=nsv,
        n_models=int(n_models),
        n_inputs_required=int(p if n_inputs_required is None else n_inputs_required),
        interpretability=kind,
        interpretability_rank=INTERPRETABILITY[kind],
        notes=notes,
    )


#: Columns that are separate readings of ONE instrument. Wind arrives as two
#: numbers from one anemometer, and charging an operator for two devices
#: because the vector was resolved into components measures the arithmetic,
#: not the site. Site knowledge, hardcoded here because the reservoir
#: pipeline predates manifests; a project with its own shared instruments
#: supplies a `features`-kind plugin rather than editing this.
SENSOR_ALIASES = {"U_east": "US/UD", "V_north": "US/UD"}

#: A fold chases `origins` and suffixes until the name stops changing. The
#: cap only bounds a map a caller has made cyclic; two hops is the most any
#: shipped pipeline produces.
_MAX_FOLD_HOPS = 8


def distinct_sensors(feature_names, origins=None, aliases=None) -> int:
    """How many physical inputs must be kept running to serve a feature set.

    Engineered features do not add operational burden -- ``TA`` and
    ``TA_ma24r`` both come from one thermometer -- so derived columns are
    folded back onto their source.  This is the axis an operator cares about,
    and it is usually smaller than the feature count.

    `origins` maps an engineered column to the column it was computed from,
    and passing one -- even an EMPTY one -- switches the name rule off
    entirely. That is the point of it. `transforms.expand` knows exactly
    which columns it made, so when its record says a column is raw, a column
    is raw; a site may genuinely own a sensor called ``pump_ma12r``, and
    folding it into a ``pump`` that does not exist would invent a saving on
    the one axis an operator reads as money.

    `origins=None` means no record exists, and then the naming convention
    this package writes is inverted instead. That is the path every feature
    list from before `expand` existed takes, the reservoir pipeline
    included, and it is a rule rather than a fact.

    Review finding H2. This function was correct and unreachable: it stripped
    a bare ``_ma`` suffix that nothing has been named since the window and
    the alignment went into the tag, and the runner never called it at all --
    it counted columns. So every moving-average variant was charged twice,
    and on the building bench ``with_badge+ma24r`` was billed for ten sensors
    the site does not have.
    """
    if origins is None:
        def fold(n):
            return tfm.strip_engineered(n)
    else:
        def fold(n):
            return origins.get(n, n)
    alias = SENSOR_ALIASES if aliases is None else aliases
    sources = set()
    for name in feature_names:
        base = name
        for _ in range(_MAX_FOLD_HOPS):
            nxt = fold(base)
            if nxt == base:
                break
            base = nxt
        sources.add(alias.get(base, base))
    return len(sources)


#: The calling convention the registry resolves this under. Declared on the
#: function so a third-party replacement is written the same way -- the
#: builtin table is a shortcut, not a privilege.
distinct_sensors.kind = "features"


def summarise(cards: dict[str, ComplexityCard]) -> pd.DataFrame:
    """Tabulate several complexity cards for reporting."""
    rows = []
    for name, card in cards.items():
        row = {"model": name}
        row.update(card.as_dict())
        rows.append(row)
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- #
# Specification complexity -- the taxonomy from Thesis/ModelComplexity.xlsx
# --------------------------------------------------------------------------- #
#
# That workbook is the study's own complexity accounting, and it measures
# something effective degrees of freedom cannot: how much a modeller must
# specify and a reviewer must check.  Its three-way split is kept verbatim:
#
#   hyperparameter                    set prior to training
#   parameter                         learned during training and optimisation
#   hyperparameter_feature_dependent  set prior to training, but itself learned
#                                     in an earlier step outside model fitting
#
# The third category is the one edf misses entirely.  Choosing ma=72 from a grid
# of four is a real cost paid before the model is fit, and it does not show up
# anywhere in the hat matrix.  Counting it is what stops "optimise the transform
# first, then report a small model" from looking free.
#
# Counts are computed from the fitted object rather than transcribed, so they
# cannot drift from the code.  Where this disagrees with the workbook, the
# difference is recorded in SPEC_DISCREPANCIES below.

#: Shared across every family: the rolling-origin resampling settings.
_RESAMPLING_HYPERPARAMETERS = ("initialWindow", "horizon", "fixedWindow")

#: Model-specific settings that must be chosen before fitting.
_FAMILY_HYPERPARAMETERS = {
    "GaussprLinear": ("kernel", "var"),
    "SvmLinear": ("kernel", "epsilon", "C", "scaling"),
    "PrincipalComponentRegression": ("ncomp", "center"),
    "GaussianGLM": ("link", "convergence_tol", "max_iter"),
}


@dataclass
class SpecificationCount:
    """Specification burden, in the workbook's categories."""
    hyperparameters: int
    learned_parameters: int
    feature_dependent: int
    convention: str

    @property
    def total(self) -> int:
        return self.hyperparameters + self.learned_parameters + self.feature_dependent

    def as_dict(self) -> dict:
        d = asdict(self)
        d["spec_total"] = self.total
        return d


def learned_parameter_count(model, n_features: int, convention: str = "storage") -> int:
    """How many fitted numbers the model involves.

    Two defensible conventions, and they differ enough to matter:

    ``storage``
        What must be persisted to deploy the model.  An SVR has to carry its
        support vectors, so its footprint really is ``nSV * p``; that is what
        makes the workbook's SVR total run to four figures.
    ``free``
        How many quantities were actually fit from data -- closer to a
        degrees-of-freedom reading, and never larger than ``storage``.

    The workbook records **0** learned parameters for ``gausspr``.  That
    understates it: with a dot-product kernel the GP mean is a linear function
    with ``p`` weights, and those weights must be stored to predict.  We count
    ``p``.  It changes the workbook's headline -- gausspr is no longer the
    single cheapest model on raw count -- but the qualitative ordering it
    establishes (kernel-with-support-vectors >> everything else) survives, and
    on effective degrees of freedom the GP still wins.
    """
    name = type(model).__name__

    if name == "GaussprLinear":
        return int(n_features)                       # linear kernel -> p weights

    if name == "GaussianGLM":
        return int(len(getattr(model, "kept_", range(n_features))) + 1)

    if name == "PrincipalComponentRegression":
        k = int(model.pca_.n_components_)
        return int(k * n_features + k + 1) if convention == "storage" else int(k + 1)

    if name == "SvmLinear":
        nsv = int(model.n_support_)
        return int(nsv * n_features + 1) if convention == "storage" else int(nsv + 1)

    return int(n_features + 1)


def specification_complexity(
    model,
    feature_names,
    convention: str = "storage",
    n_resampling_hyperparameters: int = len(_RESAMPLING_HYPERPARAMETERS),
) -> SpecificationCount:
    """Specification burden for a fitted model, in the workbook's categories."""
    names = list(feature_names)
    p = len(names)
    family = type(model).__name__

    hyper = n_resampling_hyperparameters + len(_FAMILY_HYPERPARAMETERS.get(family, ()))

    # Engineered features carry a transform chosen before fitting -- the
    # moving-average window.  One selected window serves them all, but each
    # engineered column is an application of it, which is how the workbook
    # counts its three (TA_ma, TD_ma, RW_ma).
    feature_dependent = sum(1 for n in names if n.endswith(("_ma", "_sin", "_cos")))

    return SpecificationCount(
        hyperparameters=int(hyper),
        learned_parameters=int(learned_parameter_count(model, p, convention)),
        feature_dependent=int(feature_dependent),
        convention=convention,
    )


#: Where the generated counts disagree with Thesis/ModelComplexity.xlsx, and why.
SPEC_DISCREPANCIES = [
    ("gausspr", "var = 0.001",
     "kernlab's gausspr default is var = 1, not 0.001. Confirmed empirically: "
     "var=1 reproduces the saved R metrics to all printed digits, var=0.001 "
     "collapses the GP to OLS. On the honest holdout, var=10 is selected."),
    ("gausspr", "Total(parameter) = 0",
     "A dot-product-kernel GP predicts through p linear weights, which must be "
     "stored. Counted as p here."),
    ("glm / glm-GA / glm_SA", "Total(parameter) = True",
     "Spreadsheet artifact: a count was coerced to TRUE. Should be the number "
     "of fitted coefficients (kept columns + intercept)."),
    ("SVR-GA / glm-GA", "model$iters = True, model$control$repeats = True",
     "Same coercion artifact; these are counts (iterations, repeats), not flags."),
    ("pcr", "model$finalModel$ncomp = '?'",
     "Left unresolved in the workbook. Recovered here: ncomp is selected per "
     "feature set and is reported with each candidate."),
]
