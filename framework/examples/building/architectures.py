"""A forecast architecture written outside the framework.

This exists to check a claim. The framework says an architecture is a
plugin: a callable taking a model factory and returning something that can
be fitted and asked to predict. If that were only true for the architectures
the project ships, "plugin" would mean "one of ours", and the reservoir
example would be the only project that could ever forecast.

So this one is written here, in an example, importing nothing from
`rashomon` at all -- the same position a third party is in. Nineteen lines
of actual logic.

What it does
------------
One model, fitted across every lead at once, given the observation at the
origin and the lead itself as features. That is the cheapest forecast that
is not simply persistence: it can learn that error grows with lead and that
the anchor matters less at 48 hours than at 2, which persistence cannot.

It is deliberately NOT a good forecaster. The point is the interface.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


class AnchoredDirect:
    """One fitted model across all leads, anchored on the issue-time value.

    `n_models` is read by the framework as the operational-complexity
    number: how many fitted objects somebody has to train, monitor and
    retrain. One is the cheapest answer there is, and it is the honest
    counterweight to the accuracy a per-lead family would buy.
    """

    name = "anchored_direct"
    n_models = 1
    description = "one model over all leads, anchor and lead as features"

    def __init__(self, factory):
        self._factory = factory
        self._model = None

    # -- the features this architecture adds to whatever it is given -------- #

    @staticmethod
    def _design(frame: pd.DataFrame, features: list[str]) -> pd.DataFrame:
        out = pd.DataFrame(index=frame.index)
        for c in features:
            if c in frame.columns:
                out[c] = frame[c].to_numpy()
        # The observation at the origin. Known at issue time by definition,
        # and on most records the single most informative thing available.
        out["_anchor"] = frame["anchor_obs"].to_numpy(dtype="float64")
        # The lead itself, so one model can represent error growing with it.
        out["_lead"] = frame["lead_hour"].to_numpy(dtype="float64")
        return out

    def needs_columns(self) -> list[str]:
        """Columns a row must have before it can be forecast at all.

        The anchor is a predictor, so an origin with no observation at its
        own issue time cannot be forecast and must be counted rather than
        imputed -- imputing it would invent the signal being relied on.
        """
        return ["anchor_obs"]

    # -- the interface the framework calls ---------------------------------- #

    def fit(self, frame: pd.DataFrame, features: list[str], target: str):
        X = self._design(frame, features)
        y = frame[target].to_numpy(dtype="float64")
        ok = np.isfinite(y) & np.isfinite(X.to_numpy()).all(axis=1)
        self._model = self._factory()
        self._model.fit(X[ok], y[ok])
        return self

    def predict(self, frame: pd.DataFrame, features: list[str]) -> np.ndarray:
        return np.asarray(self._model.predict(self._design(frame, features)),
                          dtype="float64")


def anchored_direct(factory):
    """Entry point. The manifest names this by import path."""
    return AnchoredDirect(factory)


class Persistence(AnchoredDirect):
    """Hold the issue-time observation flat across the horizon.

    Not a learner, and included on purpose: the floor every other
    architecture has to clear. A forecast that cannot beat holding the last
    reading constant has not earned the cost of being maintained, and the
    only way for a reader to see that is for the floor to be in the table
    with everything else rather than mentioned in a footnote.
    """

    name = "persistence"
    n_models = 0
    description = "last observation held flat; the floor, not a model"

    # Auditability, declared rather than inferred. This architecture fits
    # nothing, so there is no learner for the axis to be read off, and the
    # runner will not read one: it notices that `fit` never calls the factory
    # and leaves the axis blank unless the architecture says something. Here
    # there is something true to say -- the rule has no parameters to be
    # opaque about and no randomness to reproduce. Both are claims about this
    # class, which is what `protocols.ModelMetric.assigned_per_family` is for.
    #
    # `n_models = 0` above is the same fact DECLARED. It is what the
    # operational-complexity number should be, and the runner checks it
    # against what the run observed rather than taking it on trust; see
    # `_WatchedFactory` in `rashomon.cli` and review finding M6.
    #
    # The same measurement is why this class appears ONCE in the bench
    # instead of once per learner. It is crossed with the model repository
    # like any other architecture, but the first card settles it: the factory
    # goes uncalled, the remaining cards would reproduce the row exactly, and
    # they are not run.
    reproducibility = 1.0
    structural_transparency = 1.0

    def fit(self, frame, features, target):
        return self

    def predict(self, frame, features) -> np.ndarray:
        return frame["anchor_obs"].to_numpy(dtype="float64")


def persistence(factory=None):
    return Persistence(factory)
