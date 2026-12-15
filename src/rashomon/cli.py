"""Run any manifest end to end: data -> candidates -> three axes -> ranking.

    python -m rashomon.cli framework/examples/building/building.yaml

This is the file that turns the generalisation from a claim into something
testable. Everything it does is driven by the manifest: which adapter supplies
the data, what the axes are CALLED, which metrics load them, what the
reference baseline is, where the windows fall. It imports no example by name.

Scope, stated plainly
---------------------
This is the framework's core loop, not the full seventeen-script pipeline.
It fits one model per (feature set, model family) on the training window,
RANKS ON THE SELECTION WINDOW, and reports the held-out window as a verdict
on that choice. Ranking on held-out data would be testing a winner on the
evidence that crowned it.

It also runs the bootstrap (`evaluation.bootstrap` in the manifest), the
forecast half (`forecast:`, for any adapter offering `forecast_frame`), and
the dashboard export (`--export`).

The one thing it does NOT do is the hyperparameter search, which is still
wired to the reservoir example.

That paragraph used to say the bootstrap, the forecast half AND the export
were all reservoir-only. They were, when it was written. The sentence then
outlived three of its four claims, which is the ordinary way a scope note
goes wrong: nobody rereads the docstring when they widen the code it
describes. Review finding, documentation block.

The boundary that remains is honest rather than convenient: the core loop is
the part that has to be general for the framework's claim to mean anything,
so it is the part that is general first. The rest is work, not doubt.

Transformations ARE applied, together with the embargo that makes them
safe: see src/rashomon/transforms.py, and framework/test_embargo.py for the
step-function measurement that sizes it.
"""
from __future__ import annotations

import argparse
import inspect
import time

import numpy as np
import pandas as pd

# Plain relative imports. This module used to prepend the repository's src/
# and root to sys.path, which worked only when it was run from a checkout.
# An installed package has no repository around it, and a library that edits
# sys.path on import is a library that breaks whatever imported it.
from . import complexity as cx
from . import export as ex
from . import forecasting as fx
from . import manifest as mf
from . import registry as reg
from . import repository as repo
from . import scoring as sc
from . import sets as rs
from . import taxonomy as tx
from . import uncertainty as unc
from . import transforms as tfm


def _resolve_source(man):
    """Manifest adapter spec -> a live DataSource, checked against the protocol.

    Checked here rather than trusted, because the failure otherwise surfaces
    as an AttributeError several hundred rows into a fit, by which point the
    message has nothing to do with the cause.
    """
    src = reg.resolve_datasource(man.adapter, man.adapter_params)
    for method in ("load", "feature_groups", "describe"):
        if not callable(getattr(src, method, None)):
            raise SystemExit(
                f"{man.adapter}: does not satisfy the DataSource protocol -- "
                f"no {method}(). See src/rashomon/protocols.py.")
    return src


def _resolve_reference(man):
    """The reference baseline named by the manifest, or None for the default.

    EVERY declared plugin is resolved, builtins included. This returned None
    for anything `builtin:` and let scoring fall back to the hour-of-year
    climatology -- which is right for exactly one of the builtins and silent
    for the other. A manifest asking for `builtin:persistence` on the
    simulation half got a seasonal mean instead and was told nothing, while
    the forecast half two hundred lines below resolved the same string
    correctly through the registry. Review finding H3.

    Latent on the shipped manifests: Guntersville declares
    `builtin:hour_of_year_climatology`, which is what the fallback happened
    to be. Latent is not harmless -- it is a defect nobody can see until
    somebody changes one word in a YAML file, and then the number moves with
    no indication that it has.

    None still means "nothing declared", and the caller's own default
    applies. That is a manifest saying nothing, which is different from a
    manifest saying something this function could not honour.
    """
    ref = man.reference or {}
    spec = ref.get("plugin", "")
    if not spec:
        return None                      # nothing declared; caller decides
    # The same door the forecast half uses, so the two halves of one
    # manifest cannot disagree about what its reference is.
    try:
        fn = reg.resolve_metric(spec)["callable"]
    except reg.PluginError:
        # A non-builtin reference that declares no `kind`. That used to be
        # the ONLY path this function had -- it called `_import_path`
        # directly -- so refusing it here would fix a silent builtin by
        # breaking a working custom one. The registry is the better door and
        # this is the one that was already open.
        if spec.startswith("builtin:"):
            raise
        fn = reg._import_path(spec)
    if fn is None:
        return None

    # The reference's own declared settings, bound here rather than ignored.
    #
    # `gap_policy` sits beside `plugin` in the manifest and the schema spends
    # a paragraph on what each value does. It reached nothing: the builtin
    # climatology hardcoded `interpolate` and a project asking for
    # `overall_mean` silently got the other one. Offered only to a factory
    # that accepts it, because a custom reference is under no obligation to
    # have the concept -- the two shipped custom references key on the
    # weekday-hour and on the same hour last week, and neither has a gap in
    # the sense this names. Review finding H3.
    import inspect
    extra = dict(ref.get("params") or {})
    try:
        accepted = set(inspect.signature(fn).parameters)
    except (TypeError, ValueError):
        accepted = set()
    if "gap_policy" in accepted and ref.get("gap_policy"):
        extra["gap_policy"] = ref["gap_policy"]
    if not extra:
        return fn

    def factory(train, target, date_col="date"):
        return fn(train, target, date_col, **extra)
    factory.__name__ = getattr(fn, "__name__", "reference")
    # Carried through, or a persistence reference bound this way would lose
    # its claim on the whole record and be refitted per window.
    for attr in ("needs_full_record",):
        if hasattr(fn, attr):
            setattr(factory, attr, getattr(fn, attr))
    return factory


def _apply_exclusions(frame, man, date_col):
    """Blank the TARGET over excluded spans; keep the rows.

    Dropping them would delete hours that are perfectly predictable and merely
    unscoreable, which quietly shrinks the evaluation window and flatters
    whichever candidates happen to need those rows least.
    """
    n = 0
    for e in man.exclusions:
        start = pd.Timestamp(e.start, tz=man.timezone)
        end = (pd.Timestamp(e.end, tz=man.timezone) if e.end
               else frame[date_col].max())
        m = (frame[date_col] >= start) & (frame[date_col] <= end)
        frame.loc[m, man.target] = np.nan
        n += int(m.sum())
    return n


def _scored_metrics(man):
    """The manifest's metrics as `(name, kind, callable, kwargs)`, resolved.

    This is what makes `plugin:` and `params:` load-bearing for a BUILTIN.
    They were already load-bearing for a custom metric -- that is what
    `_custom_metrics` is for -- and decorative for everything the framework
    ships, because builtins were computed from a hardcoded list inside
    `score_candidate` that no manifest could reach. Review finding H3.

    `features`, `assigned` and `reference` are filtered out here rather than
    in the scorer: the first is dispatched by the runner with the provenance
    map, and the other two are not computed from a fitted candidate at all.

    BUILTINS ONLY. A custom metric is already dispatched, with its params, by
    the block `_custom_metrics` feeds -- which also injects `timestamps` for
    the plugins that ask for it and scores both partitions in one pass.
    Returning customs here too would compute each of them twice and fit an
    extra prediction per partition for nothing.
    """
    out = []
    for spec in getattr(man, "metrics", ()) or ():
        if not spec.plugin.startswith("builtin:"):
            continue
        try:
            d = reg.resolve_metric(spec.plugin)
        except reg.PluginError:
            continue
        kind = d.get("kind")
        if kind in ("features", "assigned", "reference"):
            continue
        if d.get("callable") is None:
            continue
        out.append((spec.name, kind, d["callable"],
                    reg.metric_kwargs(spec.params)))
    return out


def _bootstrap_unit(man, half: str) -> str:
    """Which resampling unit this half uses, from the manifest.

    The schema offers `auto`, `block` and `origin_block`, and describes what
    each means. One was implemented: the simulation half always resampled
    moving blocks of rows and the forecast half always resampled whole
    origins, which is what `auto` means -- so `auto` was right by accident
    and the other two were accepted and ignored. Review finding H3.

    `origin_block` on the simulation half is refused rather than silently
    downgraded. A gap-filling bench has no origins to resample; a setting
    that cannot be honoured is an error in the manifest, and answering it
    with the other unit would report an effective sample size computed a way
    nobody asked for.
    """
    unit = ((man.evaluation or {}).get("bootstrap") or {}).get("unit", "auto")
    if unit == "auto":
        return "origin_block" if half == "forecast" else "block"
    if unit == "origin_block" and half == "simulation":
        raise SystemExit(
            "evaluation/bootstrap/unit: 'origin_block' resamples whole "
            "forecast origins, and the simulation half has none -- it scores "
            "a completed record hour by hour. Use 'block' or 'auto'.")
    if unit not in ("block", "origin_block"):
        raise SystemExit(
            f"evaluation/bootstrap/unit: unknown unit {unit!r}; "
            f"available: auto, block, origin_block")
    return unit


def _check_metric_params(man):
    """Refuse a manifest whose declared params the plugin cannot accept.

    BEFORE anything is fitted. The alternative is discovering it at candidate
    300 of a sweep that has been running for eight hours, and the alternative
    before this fix was never discovering it at all: the params did not reach
    a call, so a misspelling was indistinguishable from a setting that worked.

    Every parameter in all three shipped manifests was wrong in exactly that
    way -- `window_hours` against a signature spelling it `window`,
    `statistic` and `subset` against a function taking neither -- and the
    benches have been published for months without a word. Review finding H3.
    """
    errs = []
    for spec in getattr(man, "metrics", ()) or ():
        errs += reg.metric_param_errors(spec.name, spec.plugin, spec.params)
    if errs:
        raise SystemExit(
            f"{man.name}: {len(errs)} metric parameter problem(s)\n  - "
            + "\n  - ".join(errs))


def _feature_metrics(man):
    """Manifest metrics measured from the FEATURE LIST alone, resolved.

    These were being skipped from both ends. `_custom_metrics` passes over
    anything `builtin:`, and the scoring bundle supplied its own column count
    for `dependency_surface` -- so `builtin:distinct_sensors`, which all three
    shipped manifests declare, never ran. The manifest said "count sensors"
    and the bench counted columns. Review finding H2.

    A plugin that cannot be resolved is left out rather than raised on: the
    manifest loader has already validated the names, and a metric the
    framework happens not to recognise should not stop a run that was going
    to report it as missing anyway.
    """
    out = []
    # getattr, because `run_forecast` is also called directly with a
    # manifest-shaped object that implements only what the forecast half
    # needs. A probe that declares no metrics has no feature metrics.
    for spec in getattr(man, "metrics", ()) or ():
        try:
            d = reg.resolve_metric(spec.plugin)
        except reg.PluginError:
            continue
        if d.get("kind") == "features" and d.get("callable") is not None:
            out.append((spec, d))
    return out


def _feature_values(featm, cols, origins):
    """Call each feature-list metric on one candidate's columns.

    `origins` is offered only to a plugin that asks for it by name, so a
    third party's two-argument function still works. Inspecting the signature
    beats catching TypeError, which cannot tell a wrong call from a plugin
    that raised one of its own.
    """
    vals = {}
    for spec, d in featm:
        fn = d["callable"]
        kwargs = dict(spec.params or {})
        try:
            if "origins" in inspect.signature(fn).parameters:
                kwargs["origins"] = origins
        except (TypeError, ValueError):                  # builtins, C funcs
            pass
        try:
            vals[spec.name] = float(fn(list(cols), **kwargs))
        except Exception:                                # noqa: BLE001
            vals[spec.name] = float("nan")
    return vals


def _custom_metrics(man):
    """Manifest metrics that are NOT builtins, with their resolved callables.

    These are the whole reason the registry exists. If every metric resolved
    to something the framework already shipped, "pluggable" would be a longer
    word for "configurable".
    """
    out = []
    for spec in man.metrics:
        if spec.plugin.startswith("builtin:"):
            continue
        d = reg.resolve_metric(spec.plugin)
        out.append((spec, d))
    return out



# --------------------------------------------------------------------------- #
# The forecast half
# --------------------------------------------------------------------------- #

def _valid_range(man):
    """The manifest's physical bound on the target, or None."""
    vr = getattr(man, "valid_range", None)
    return (float(vr[0]), float(vr[1])) if vr else None


class _WatchedFactory:
    """A model card's factory, with a note of whether anyone ever called it.

    The runner crosses every architecture with every learner, and an
    architecture is free to ignore the learner it is handed: persistence
    does, by construction, and so does any rule with no parameters to fit.
    Crossing one of those with eleven cards produced ELEVEN ROWS FOR ONE
    MODEL -- identical RMSE, identical skill, identical everything the
    backtest measured -- separated only by the name and the complexity class
    of a card none of them read (review finding M6).

    The card reaches the run through exactly one door, `factory(card.factory)`,
    so counting calls at that door settles it: a factory that was never called
    produced no estimator, and an architecture with no estimator cannot have
    had its predictions changed by the card it was handed. That is a
    MEASUREMENT of the completed backtest, not a promise, which is why it is
    preferred to the `n_models == 0` declaration it is checked against. An
    architecture that fits something of its own making -- no card involved --
    produces the same eleven duplicates while declaring `n_models = 1`, and
    the declaration would not catch it.

    Everything else is delegated, so wrapping cannot change what an
    architecture is able to read off the factory it is given.
    """

    def __init__(self, inner):
        self.inner = inner
        self.calls = 0

    def __call__(self, *a, **kw):
        self.calls += 1
        return self.inner(*a, **kw)

    def __getattr__(self, name):
        try:
            inner = self.__dict__["inner"]
        except KeyError:                                 # pragma: no cover
            raise AttributeError(name) from None
        return getattr(inner, name)


def _needs_columns(factory, card) -> list:
    """What one architecture says a row must carry before it can be forecast.

    Constructed with a card only because an architecture's constructor takes
    one. Nothing is fitted and nothing is read off the card: the answer is a
    property of the architecture, not of the learner it was handed.

    Anything that goes wrong here is answered with "nothing required". This
    is used to WIDEN the common row set, so a failure costs the strictness
    the architecture would have added, not the run.
    """
    if card is None:
        return []
    try:
        arch = factory(card.factory)
        getter = getattr(arch, "needs_columns", None)
        return list(getter()) if callable(getter) else []
    except Exception:                                    # noqa: BLE001
        return []


def _arch_complexity(arch) -> int:
    """The complexity class of an architecture that fits no learner.

    Such a candidate has no card to take one from, and taking it from the
    card anyway is what labelled one flat-line rule as everything from a
    linear model (1) to gradient boosting (5) depending on which learner the
    cross product happened to pair it with.

    0 is the default because the scale starts at 1 for the simplest fitted
    family, so a rule that fits nothing at all sits below it rather than
    inside it -- the same number `15_export_forecast_bench.py` has always
    given its two baselines. An architecture may declare its own.
    """
    v = getattr(arch, "complexity_class", None)
    if isinstance(v, (int, float)) and not isinstance(v, bool):
        return int(v)
    return 0


def run_forecast(man, src, frame, date_col, ref_factory, quiet=False,
                 families=None, customs=()):
    """Rolling-origin backtest for every (architecture x learner) pair.

    EXCEPT WHERE THE PAIR IS A FICTION. An architecture that never calls the
    factory it is handed has no learner, and pairing it with eleven of them
    does not make eleven candidates -- it makes one candidate eleven times.
    Such an architecture is scored ONCE, under its own name, and the
    remaining cards are not run. `15_export_forecast_bench.py` reached this
    conclusion first and for the same reason; the framework's own runner did
    not, so the example it ships carried the duplicates (review finding M6).

    Returns rows in the same shape the simulation half produces, so the same
    ranking and the same page handle both. The metric NAMES are the
    manifest's, which is what lets one taxonomy score two different problems.

    FEATM is resolved once here rather than per candidate: plugin resolution
    imports, and importing the same module several hundred times to get the
    same object back is a cost with no answer attached.

    A forecast is scored the way it would be used: at each origin the model
    sees only data strictly before that time, issues the full horizon, and is
    verified against what happened. What it may use at issue time is the
    manifest's decision, not this function's.

    Origins are split on the manifest's own windows, the same way the
    simulation half splits rows. Bare metric names are the SELECT window and
    are what the ranking reads; `holdout_` names are the test window and are
    read once, afterwards. Being out of sample at every origin -- which a
    rolling-origin backtest genuinely is -- was taken as a reason not to
    split at all, and it is not one: it protects each candidate's own number
    and does nothing about picking the best of fifty and quoting its score.
    See `forecasting.split_origins`.
    """
    featm = _feature_metrics(man)
    spec = man.forecast
    if spec is None:
        return [], {}

    tz = man.timezone
    train_end = pd.Timestamp(man.windows.train_end, tz=tz)
    select_end = pd.Timestamp(man.windows.select_end, tz=tz)
    test_end = pd.Timestamp(man.windows.test_end, tz=tz)

    # Architectures are plugins; the loop that drives them is the core's.
    # Requiring a backtest() beside each architecture -- which an earlier
    # draft of this did -- would have made every third party shipping an
    # architecture also ship a rolling-origin loop, which is both a burden
    # and an invitation for their boundary conditions to differ from ours.
    archs = {name.rsplit(":", 1)[-1]: reg.resolve_architecture(name)
             for name in spec.architectures}
    backtest = fx.backtest

    # -- the frame ---------------------------------------------------------- #
    if spec.input_source == "adapter":
        getter = getattr(src, "forecast_frame", None)
        if not callable(getter):
            print(f"  forecast: {man.adapter} declares inputs.source "
                  f"'adapter' but has no forecast_frame(). The manifest says "
                  f"a real forecast archive exists; the adapter does not "
                  f"supply one, and substituting observations would measure "
                  f"something else entirely.")
            return [], {}
        fframe = getter()
        exog = tuple(spec.available_at_issue)
        # CHECKED, because the adapter half of this branch had never run.
        # `inputs.source: adapter` went straight from the manifest into a
        # frame nobody had produced, so there was no first caller to find
        # out what the frame had to look like (review finding M7). The
        # other branch builds its frame here and knows these hold; this one
        # takes someone else's and would otherwise fail several hundred
        # lines later inside a backtest, on a KeyError naming a column the
        # adapter author never saw a requirement for.
        need = ("analysis_time", "lead_hour", "valid_time", man.target)
        missing = [c for c in need if c not in getattr(fframe, "columns", ())]
        if fframe is None or missing:
            print(f"  forecast: {man.adapter}.forecast_frame() returned "
                  f"{'nothing' if fframe is None else f'no {missing} column(s)'}"
                  f". The frame needs one row per (analysis_time, lead_hour) "
                  f"carrying {list(need)}.")
            return [], {}
        absent = [c for c in exog if c not in fframe.columns]
        if absent:
            print(f"  forecast: available_at_issue names {absent}, which "
                  f"{man.adapter}.forecast_frame() does not supply. A column "
                  f"declared available at issue time and then missing is a "
                  f"model trained on fewer inputs than the manifest says.")
            return [], {}
        # THE MANIFEST'S HORIZON GOVERNS, not the archive's reach. The
        # adapter returns what it has -- here 0..384 h because that is what
        # was retrieved -- and a manifest asking for less must get less, or
        # `horizon_hours` is a number the forecast half only obeys on the
        # branch that builds its own frame.
        over = fframe["lead_hour"] > spec.horizon_hours
        if over.any():
            print(f"  forecast: dropped {int(over.sum()):,} row(s) beyond "
                  f"the manifest's {spec.horizon_hours}h horizon; the "
                  f"archive reaches {int(fframe['lead_hour'].max())}h")
            fframe = fframe[~over].reset_index(drop=True)
    else:
        step = tfm.step_hours(frame[date_col])
        origins = fx.operational_origins(
            frame[date_col], spec.issue_interval_hours,
            spec.effective_warmup, spec.horizon_hours)
        if not origins:
            print(f"  forecast: no origin has {spec.effective_warmup}h of "
                  f"history behind it and {spec.horizon_hours}h of truth "
                  f"ahead; the record is too short for this horizon")
            return [], {}
        exog = tuple(c for c in spec.available_at_issue if c in frame.columns)
        fframe = fx.build_frame(
            frame, date_col, man.target, origins, spec.horizon_hours,
            exog=exog, perfect_forcing=spec.perfect_forcing,
            lead_step_hours=max(step, 1.0))

    if fframe is None or fframe.empty:
        print("  forecast: no evaluable (origin, lead) rows")
        return [], {}

    all_origins = sorted(pd.DatetimeIndex(fframe["analysis_time"]).unique())

    # Ranked on one set of origins, reported from another, and the two share
    # no verifying hour. Everything scored below comes out of this split.
    win = fx.split_origins(all_origins, spec.horizon_hours,
                           {"select": (train_end, select_end),
                            "holdout": (select_end, test_end)})
    origins = sorted(set(win["select"]) | set(win["holdout"]))
    if not origins:
        print(f"  forecast: no origin falls inside the manifest's windows "
              f"with a full {spec.horizon_hours}h horizon to verify against. "
              f"The record reaches {all_origins[-1]:%Y-%m-%d} and the test "
              f"window ends {test_end:%Y-%m-%d}.")
        return [], {}
    if not win["select"]:
        # Deliberately fatal to the forecast half rather than silently
        # ranking on the hold-out, which is the defect this split exists to
        # remove and which would be invisible in the output.
        print(f"  forecast: {len(win['holdout'])} hold-out origins but none "
              f"in the selection window ({train_end:%Y-%m-%d} -> "
              f"{select_end:%Y-%m-%d}). There is nothing to rank ON, and "
              f"ranking on the hold-out is what the split forbids.")
        return [], {}

    print(f"  forecast: {len(win['select']):,} select + "
          f"{len(win['holdout']):,} hold-out origins of {len(all_origins):,} "
          f"x {spec.horizon_hours}h horizon, refit every {spec.refit_every}"
          + ("  [PERFECT FORCING -- an upper bound, not the operational "
             "system]" if spec.perfect_forcing else ""))
    dropped = len(all_origins) - len(origins)
    if dropped:
        print(f"            {dropped:,} origins dropped: before "
              f"{train_end:%Y-%m-%d}, after {test_end:%Y-%m-%d}, or within "
              f"{spec.horizon_hours}h of a window's end")

    # -- the reference ------------------------------------------------------ #
    # How much of the record the reference may see is the reference's own
    # declaration, not this function's guess.
    #
    # Persistence is a lookup, and the value it looks up is the observation
    # at the ORIGIN -- known at issue time by definition, so reading it is
    # not leakage. Restricting its table to pre-boundary history makes it
    # return one constant for every valid time after that boundary: a flat
    # line masquerading as persistence, weak enough to hand every candidate
    # skill it had not earned. A persistence ARCHITECTURE scored 0.052
    # against it where zero is the only honest answer, and that was the clue.
    # So it declares `needs_full_record` and gets the whole record.
    #
    # Anything that LEARNS gets the training partition and nothing else.
    # That was the sharp edge this comment used to name and leave in place:
    # `hist = frame` handed a climatology the window it was about to score.
    # On the reservoir record an hour-of-year table built that way reproduced
    # the observation exactly on early-July rows -- one contributing year,
    # and it was the leaked one.
    ref_spec = spec.reference or (man.reference or {}).get("plugin", "")
    ref_maker = (reg.resolve_metric(ref_spec)["callable"] if ref_spec
                 else ref_factory)
    ref_fn = None
    if ref_maker is not None:
        full = bool(getattr(ref_maker, "needs_full_record", False))
        hist = frame if full else frame[frame[date_col] < train_end]
        print(f"  reference {ref_spec or getattr(ref_maker, '__name__', '?')}: "
              + ("the whole record; it declares it reads only what was "
                 "observable at each origin"
                 if full else
                 f"fitted on {len(hist):,} rows before "
                 f"{train_end:%Y-%m-%d}, the training boundary"))
        if not full and hist.empty:
            print("  forecast: the reference has no training rows to fit on")
            return [], {}
        ref_fn = (ref_maker(hist.rename(columns={date_col: "date"}),
                            man.target, "date") if ref_spec
                  else ref_maker(hist, man.target, date_col))

    # `origin` is this frame's name for the issue time; the reference
    # protocol calls it analysis_time. Without the rename persistence fell
    # through to its plain-series branch and read the last value before each
    # VALID time -- a one-step-ahead oracle, which is a different and much
    # stronger baseline than the one the manifest asked for.
    def _ref_for(part):
        return (ref_fn(part.rename(columns={"valid_time": "date",
                                            "origin": "analysis_time"}))
                if ref_fn is not None else np.full(len(part), np.nan))

    # -- candidates --------------------------------------------------------- #
    cards = {c.name: c for c in repo.build_repository(include_flexible=True)}
    wanted = {n for sp in man.models for n in reg.resolve_models(sp)}
    cards = {k: v for k, v in cards.items() if k in wanted}
    if families:
        cards = {k: v for k, v in cards.items() if k in set(families)}

    # EVERY ARCHITECTURE IS SCORED ON THE SAME ROWS. The union of what any
    # of them needs becomes what all of them need, so a candidate cannot buy
    # an easier evaluation set by requiring less of the record.
    #
    # `backtest` has asked its callers for this since `score_columns` was
    # added, and its docstring records what happens without it: on the
    # reservoir bench the recursive family scored 9% more rows than the
    # anchored one, and those rows were EASIER -- restricting it to the
    # common set moved its RMSE from 1.555 to 1.594 while every anchored
    # model stayed put. Scripts 15 and 16 pass it. THIS runner, the one
    # every manifest goes through, did not, so the framework's own path
    # carried the defect its own docstring exists to warn about. Found while
    # enabling the reservoir manifest's forecast half (review finding M7).
    #
    # It moves no shipped number: in both example manifests every
    # architecture already declares the same `needs_columns`, so the union
    # equals each. It decides what happens to the next manifest that mixes
    # two that do not -- which is the only moment the defect was ever
    # visible, and the moment nobody would have been watching.
    probe_card = next(iter(sorted(cards.items())), (None, None))[1]
    score_columns = sorted({c for factory in archs.values()
                            for c in _needs_columns(factory, probe_card)})
    if score_columns and not quiet:
        print(f"           scored rows require {score_columns}, for every "
              f"architecture alike")

    rows = []
    # The backtest rows themselves, kept so the lead plot can draw the
    # trajectories that produced the numbers rather than a second set.
    runs: dict = {}
    for aname, factory in archs.items():
        # A contradiction between what an architecture declares and what it
        # does is a property of the ARCHITECTURE, so it is said once. Said
        # per card it was the same sentence eleven times, which is the shape
        # of the problem this whole block exists to remove.
        noted = False
        for cname, card in sorted(cards.items()):
            t0 = time.time()
            # Wrapped so the run can MEASURE whether this architecture ever
            # asks for the learner it is handed rather than trust what it
            # declares about itself. See `_WatchedFactory`.
            watched = _WatchedFactory(card.factory)
            try:
                arch = factory(watched)
                # One backtest per window, the way the Guntersville exporter
                # does it. Running the pooled origins once and masking the
                # rows afterwards is all but the same arithmetic -- but
                # `rows_verified` is an attribute of the RUN, so the share of
                # hours the HOLD-OUT could verify would ride into the ranked
                # row under a bare name. That is the shape of the defect this
                # split exists to remove, in miniature.
                parts = {w: backtest(arch, fframe, list(exog), o,
                                     target=man.target,
                                     train_window_hours=spec.train_window_hours,
                                     refit_every=spec.refit_every,
                                     score_columns=score_columns,
                                     valid_range=_valid_range(man))
                         for w, o in win.items() if o}
            except Exception as e:                       # noqa: BLE001
                print(f"    {cname}/{aname}: {type(e).__name__}: "
                      f"{str(e)[:70]}")
                continue
            sel_rows = parts.get("select")
            if sel_rows is None or len(sel_rows) == 0:
                continue
            hold_rows = parts.get("holdout")
            if hold_rows is None:
                hold_rows = sel_rows.iloc[:0]
            # Kept together only for the lead plot, which splits them again at
            # `select_end`; nothing is SCORED off this frame.
            res = pd.concat([sel_rows, hold_rows], ignore_index=True)

            # DID IT EVER ASK FOR ITS LEARNER? Asked of a backtest that
            # has now finished, so the answer covers every fit the run made
            # rather than only construction.
            #
            # The declaration and the measurement are checked against each
            # other and the measurement wins. `n_models` is a promise about
            # how many fitted objects an operator maintains; `watched.calls`
            # is what happened. When they disagree one of them is wrong
            # about this architecture, and a run that quietly picks a side
            # is how a flat line came to be credited with Ridge's
            # transparency.
            learner_free = watched.calls == 0
            n_models = int(getattr(arch, "n_models", 1))
            if not noted and learner_free and n_models >= 1:
                noted = True
                print(f"    NOTE  {aname} declares n_models={n_models} but "
                      f"never called the learner it was handed. Scored once, "
                      f"on its own name; its card is not read.")
            elif not noted and not learner_free and n_models == 0:
                noted = True
                print(f"    NOTE  {aname} declares n_models=0 -- fits "
                      f"nothing -- yet called its learner factory "
                      f"{watched.calls}x on the first card. Its auditability "
                      f"is blank on a declaration this run contradicts.")

            ref, hold_ref = _ref_for(sel_rows), _ref_for(hold_rows)
            row = fx.score_run(sel_rows, ref, spec.bands)
            if not row:
                continue
            # Reported from, never ranked on. Prefixed for the same reason
            # the simulation half prefixes: nothing downstream can use one
            # where it means the other without saying so in the column name.
            hold = (fx.score_run(hold_rows, hold_ref, spec.bands)
                    if not hold_rows.empty else {})
            row.update({f"holdout_{k}": v for k, v in hold.items()})

            # The loss the manifest's acceptance is stated in. `rmse` is in
            # target units and `acceptance` in squared ones, so the square
            # is the comparison, not a convenience.
            for src_key, dst in (("rmse", "select_mse"),
                                 ("holdout_rmse", "holdout_mse")):
                v = row.get(src_key)
                if v is not None and v == v:
                    row[dst] = float(v) ** 2

            # The manifest's OWN prediction metrics, computed on the
            # forecast's rows. Without this a project's custom accuracy
            # measure -- the whole reason it wrote one -- exists on the
            # simulation half and silently not on the forecast half, and the
            # axis it loads is scored on fewer metrics than it declares.
            for spec_m, d in customs:
                if d["kind"] != "prediction":
                    continue
                fn = d["callable"]
                # Both windows, so a project's own accuracy measure is
                # reported on the same footing as the builtins rather than
                # existing only on the ranked one.
                for part, part_ref, prefix in (
                        (sel_rows, ref, ""),
                        (hold_rows, hold_ref, "holdout_")):
                    if part.empty:
                        continue
                    params = dict(spec_m.params or {})
                    if "timestamps" in fn.__code__.co_varnames:
                        params["timestamps"] = part["valid_time"].to_numpy()
                    try:
                        row[prefix + spec_m.name] = fn(
                            part["predicted"].to_numpy(dtype="float64"),
                            part["observed"].to_numpy(dtype="float64"),
                            np.asarray(part_ref, dtype="float64"), **params)
                    except Exception:                    # noqa: BLE001
                        row[prefix + spec_m.name] = float("nan")

            # The axes the backtest cannot measure, taken from what the
            # candidate IS rather than from what it scored. `n_models` --
            # the operational-complexity number, how many fitted objects an
            # operator trains, monitors and retrains -- was read further up,
            # beside the measurement it is checked against.
            row.update({
                # A learner-free architecture is named for itself. It was
                # `{card}/{arch}` for every card in the repository, which is
                # how one rule acquired eleven identities, eleven rows in
                # the pool, and eleven places in a Rashomon set it belongs
                # in once or not at all.
                "model_id": aname if learner_free else f"{cname}/{aname}",
                "architecture": aname,
                "learner": "none" if learner_free else cname,
                "family": aname if learner_free else cname,
                "feature_set": "forecast_inputs",
                "feature_set_label": "forecast_inputs",
                "n_models": n_models,
                "n_features": len(exog),
                "inputs": sorted(exog),
                # Sensors, not columns -- the same rule the simulation half
                # uses, so one number means one thing across the page. The
                # forecast manifests name raw channels in
                # `available_at_issue`, so this currently equals the column
                # count; it is here so that stops being a coincidence.
                "dependency_surface": cx.distinct_sensors(exog),
                "complexity_class": (_arch_complexity(arch) if learner_free
                                     else card.complexity_class),
                "is_probabilistic": getattr(arch, "predict_sd", None) is not None,
                "inputs_available": True,
                "perfect_forcing": bool(spec.perfect_forcing),
                "fit_seconds": round(time.time() - t0, 2),
            })
            # The manifest's own feature-list metrics, under its names.
            row.update(_feature_values(featm, exog, {}))
            # The axis the forecast half used to score on nothing at all.
            # The card goes in only where the run proved it was read. The
            # function's own `n_models == 0` guard says the same thing from
            # the architecture's declaration; this says it from the run, and
            # where the two differ this is the one that holds.
            row.update(sc.forecast_auditability(
                arch, None if learner_free else card, n_models, len(exog)))
            # And the row-completeness figure the Guntersville exporter has
            # always carried, under the name that does not collide with the
            # simulation half's interval coverage.
            row["rows_verified"] = round(
                float(sel_rows.attrs.get("rows_verified", 1.0)), 4)
            if len(hold_rows):
                row["holdout_rows_verified"] = round(
                    float(hold_rows.attrs.get("rows_verified", 1.0)), 4)
            rows.append(row)
            runs[row["model_id"]] = res
            if not quiet:
                _h = row.get("holdout_rmse", float("nan"))
                print(f"    {row['model_id']:<34}"
                      f"{row['fit_seconds']:>7.1f}s  "
                      f"select rmse {row.get('rmse', float('nan')):.3f}  "
                      f"skill {row.get('level_skill', float('nan')):.3f}"
                      + (f"   holdout rmse {_h:.3f}" if _h == _h else
                         "   holdout --"),
                      flush=True)
            if learner_free:
                # The remaining cards would reproduce this row exactly, at
                # full backtest cost, and then sit beside it in the pool
                # looking like independent evidence.
                rest = len(cards) - 1
                if rest and not quiet:
                    print(f"      ^ no learner: the other {rest} card(s) "
                          f"would be this row again, so they are not run.",
                          flush=True)
                break

    _report_axis_coverage(man, rows)
    return rows, runs


def _print_acceptance(report: dict, man) -> None:
    """Say what the Rashomon set is, including when it is empty.

    An empty set is printed as a WARNING block rather than a line in the
    stream, because it invalidates the leaderboard that follows it: the
    ranking below is still arithmetic, but no row in it meets the
    requirement the project declared, and a reader who skims to the table
    will otherwise take the top row as an answer. On the shipped appliances
    manifest that is exactly what happened.
    """
    units = (man.units or "").strip()
    sq = f" {units}^2" if units else ""
    if report["acceptance"] is None or not report["n_measured"]:
        if report["reason"]:
            print(f"\n  no Rashomon set built -- {report['reason']}")
        return

    acc, best = report["acceptance"], report["best_loss"]
    if report["empty"]:
        print("\n  " + "!" * 68)
        print(f"  !! EMPTY RASHOMON SET: no candidate meets the declared "
              f"acceptance.")
        print(f"  !! requirement {acc:g}{sq}   best achieved "
              f"{best:.4g}{sq}  ({best / acc:.2f}x)")
        print(f"  !! every one of the {report['n_measured']} candidates "
              f"below misses it. The ranking that")
        print(f"  !! follows orders them; it does not endorse any of them.")
        print("  " + "!" * 68)
        return

    print(f"\n  Rashomon set: {report['n_members']} of "
          f"{report['n_measured']} candidates meet the declared acceptance "
          f"{acc:g}{sq}")
    print(f"    ratio |R(F)|/|F| = {report['ratio']:.3f}   "
          f"best {best:.4g}{sq}")
    if report["n_members"] == 1:
        print("    a set of one: the requirement is doing the selecting, "
              "not the axes")


def _report_axis_coverage(man, rows) -> None:
    """Say which declared metrics the forecast half could not measure.

    An axis with no measurable metric does not fail -- the ranking drops it
    and renormalises the remaining weights, which is reasonable arithmetic
    and a terrible silence. The manifest says 25% auditability; a forecast
    ranking that cannot score auditability gives it 0% and still prints a
    confident overall number.

    So the gap is named, with the weight that moved. Nobody can act on a
    silently reweighted ranking, and nobody can even notice one.
    """
    if not rows:
        return
    present = set()
    for r in rows:
        present |= {k for k, v in r.items() if v == v and v is not None}
    for axis in man.axis_names:
        declared = [m.name for m in man.metrics_for_axis(axis)]
        missing = [n for n in declared if n not in present]
        if not missing:
            continue
        weight = man.default_weights.get(axis, 0.0)
        if len(missing) == len(declared):
            print(f"  NOTE  '{axis}' has no measurable metric on the forecast "
                  f"half ({', '.join(missing)}).")
            print(f"        Its {weight:.0%} weight is redistributed across "
                  f"the other axes, so this ranking is NOT the weighting the "
                  f"manifest declares.")
        else:
            print(f"  NOTE  '{axis}' is scored on "
                  f"{len(declared) - len(missing)} of {len(declared)} "
                  f"declared metrics here; missing {', '.join(missing)}")

def run(manifest_path: str, top: int = 8, quiet: bool = False,
        families: list | None = None,
        only_groups: list | None = None,
        export: str | None = None) -> pd.DataFrame:
    t0 = time.time()
    man = mf.load(manifest_path)
    tx.configure(man)                     # axes and metrics now come from here

    print(f"manifest   {man.name}")
    print(f"  target   {man.target} ({man.units})  tz {man.timezone}")
    print(f"  axes     {list(man.axis_names)}")
    print(f"  weights  " + "  ".join(f"{k}={v:g}"
                                     for k, v in man.default_weights.items()))

    src = _resolve_source(man)
    desc = src.describe()
    frame = src.load()

    date_col = "timestamp" if "timestamp" in frame.columns else "date"
    if date_col not in frame.columns:
        raise SystemExit(
            f"{man.adapter}: load() returned no timestamp column. The "
            f"DataSource protocol requires one.")
    frame = frame.sort_values(date_col).reset_index(drop=True)

    n_excl = _apply_exclusions(frame, man, date_col)
    groups = src.feature_groups()
    print(f"  adapter  {man.adapter}")
    print(f"           {len(frame):,} rows, {len(groups)} feature sets, "
          f"{n_excl:,} rows excluded from scoring"
          + ("  [SYNTHETIC]" if desc.get("synthetic") else ""))

    # -- windows ----------------------------------------------------------- #
    tz = man.timezone
    train_end = pd.Timestamp(man.windows.train_end, tz=tz)
    select_end = pd.Timestamp(man.windows.select_end, tz=tz)
    test_end = pd.Timestamp(man.windows.test_end, tz=tz)

    # -- transformations, and the embargo that makes them safe ------------- #
    #
    # These arrive together or not at all. A moving average is a window, a
    # window near a boundary reaches across it, and the embargo is the width
    # of that reach. Applying the first without the second buys better
    # numbers by breaking the split, which is the one thing this project
    # cannot afford to do quietly.
    trans = man.transformations or {}
    frame, groups = tfm.expand(frame, date_col, groups, trans, target=man.target)
    # Which engineered column came from which sensor. Read out NOW, into a
    # plain dict: `frame.attrs` rides along through a copy but not reliably
    # through every slice, and this frame is about to be cut three ways per
    # feature set. Empty when the manifest declares no transformations.
    origins = dict(frame.attrs.get("feature_origins", {}))
    featm = _feature_metrics(man)
    # Resolved once for the whole sweep, not per candidate: resolution
    # imports a module, and there are 416 candidates on the reference bench.
    _check_metric_params(man)
    scoredm = _scored_metrics(man)
    emb = tfm.embargo_hours(trans.get("moving_average_hours"),
                            trans.get("alignment"),
                            trans.get("interpolation_max_gap_hours", 0))
    if trans.get("moving_average_hours"):
        print(f"  transform ma={trans.get('moving_average_hours')} "
              f"align={trans.get('alignment')} -> {len(groups)} feature sets")
        centred = "center" in (trans.get("alignment") or [])
        why = ("centred windows reach forward, plus the interpolation gap"
               if centred else
               "interpolation only; right-aligned windows are causal")
        print(f"  embargo  {emb:g} h before the training boundary  ({why})")

    ref_factory = _resolve_reference(man)
    customs = _custom_metrics(man)
    floor_report: dict = {}
    if customs and not quiet:
        for spec, d in customs:
            print(f"  plugin   {spec.name}  [{d['kind']}]  {spec.plugin}")

    # -- candidates --------------------------------------------------------- #
    cards = {c.name: c for c in repo.build_repository(include_flexible=True)}
    wanted = {n for s in man.models for n in reg.resolve_models(s)}
    cards = {k: v for k, v in cards.items() if k in wanted}
    if families:
        cards = {k: v for k, v in cards.items() if k in set(families)}

    rows = []
    # Predictions kept per candidate so the page can draw them. Held in
    # memory rather than refitted at export time: a second fit is a
    # second answer, and the line being drawn must be the one scored.
    traces: dict = {}
    frames_meta: dict = {}
    # SELECT-window residuals, kept only to choose the leader the hold-out
    # verdicts are measured against. Picking that leader on the hold-out and
    # then testing every candidate against it on the same hold-out is
    # selection and inference on one sample: the winner of a noisy maximum is
    # biased upward by construction, so the gaps to it are overstated and
    # genuine ties get called apart. On a null of 30 equally good candidates
    # that ran at 36% false "distinguishable" against a nominal 5%.
    sel_resid: dict = {}
    # Held-out residuals per candidate, kept for the paired bootstrap.
    # Stored WITH their timestamps: feature sets survive different dropna
    # calls, so two candidates' error series are not the same rows and
    # pairing them by position would difference unrelated hours.
    resid: dict = {}
    wanted_groups = set(only_groups or [])
    run_groups = {g: [c for c in cols if c in frame.columns]
                  for g, cols in groups.items()
                  if not wanted_groups or g in wanted_groups}

    # -- common evaluation rows -------------------------------------------- #
    # `evaluation.common_rows` was read into the export payload, defended at
    # length in the schema, warned about when set false -- and enforced
    # nowhere. Each feature set dropped only the rows IT could not use, so a
    # narrower set was scored on more hours than a wider one and the two were
    # then ranked against each other. This project has already measured what
    # that is worth on its forecast half: restricting the recursive family to
    # the common set moved its RMSE from 1.555 to 1.594 while every anchored
    # model was unchanged, because the 9% of rows it uniquely enjoyed were
    # the easier ones. Candidates ranked on different evidence are not ranked
    # at all. Review finding H3.
    #
    # THE SCORED WINDOWS ONLY. Training rows are deliberately left alone: a
    # 168-hour moving average costs a week of warm-up at the start of the
    # record, and throwing that week away for every candidate would discard
    # real evidence to equalise something that is not being compared. What
    # has to be identical is what the ranking READS.
    common_dates = None
    if bool((man.evaluation or {}).get("common_rows", True)) and run_groups:
        scored_span = ((frame[date_col] >= train_end)
                       & (frame[date_col] < test_end)
                       & frame[man.target].notna())
        for _g, _cols in run_groups.items():
            ok = scored_span & frame[_cols].notna().all(axis=1)
            d = set(frame.loc[ok, date_col])
            common_dates = d if common_dates is None else (common_dates & d)
        widest = max(int((scored_span & frame[cs].notna().all(axis=1)).sum())
                     for cs in run_groups.values())
        # Printed even under --quiet. That flag exists to silence the
        # per-candidate chatter, not the structural facts about what was
        # measured: how many rows every feature set could be scored on, and
        # whether enforcing that cost anything, is evidence about the
        # comparison itself. The feature-set lines above are already
        # exempt for the same reason.
        lost = widest - len(common_dates)
        print(f"  common rows  {len(common_dates):,} scoreable by every "
              f"one of {len(run_groups)} feature sets"
              + (f"  ({lost:,} dropped from the widest)" if lost else
                 "  (no set was carrying rows the others lacked)"),
              flush=True)
        if not common_dates:
            raise SystemExit(
                "evaluation/common_rows is true and no row is scoreable by "
                "every feature set, so there is no shared evidence to rank "
                "on. Either the sets have disjoint coverage or one of them "
                "is empty.")

    for gname, cols in run_groups.items():
        # What an operator has to keep running, which is not how many columns
        # the matrix has: a moving average is a second reading of the same
        # instrument. Charged per feature SET, so every candidate fitted on
        # it is billed the same -- the burden belongs to the inputs, not to
        # the learner. Review finding H2.
        n_sensors = cx.distinct_sensors(cols, origins=origins)
        sub = frame.dropna(subset=cols)
        # The embargo comes off the TRAINING side. The held-out window is
        # what the model is judged on; shortening it would both weaken the
        # test and discard the rows nearest the boundary, which are the ones
        # a model fitted up to it should handle best.
        tr = tfm.apply_embargo(sub[sub[date_col] < train_end],
                               date_col, train_end, emb)
        # THREE partitions, not two. Candidates are ranked on `select` and
        # reported from `holdout`, and the two must not be the same rows:
        # picking the best of N on a window and then quoting that window's
        # score is selection bias however honest each number is on its own.
        # The runner used to skip `select` entirely and rank on the held-out
        # window, which is exactly the thing the split exists to prevent.
        # The scored partitions, held to the rows EVERY candidate can be
        # scored on when the manifest asks for that. `sub` is still this
        # group's own dropna, so a row the group cannot use is already gone;
        # this removes the rows it could use and another group could not.
        scoreable = sub if common_dates is None else sub[
            sub[date_col].isin(common_dates)]
        sel = scoreable[(scoreable[date_col] >= train_end)
                        & (scoreable[date_col] < select_end)]
        te = scoreable[(scoreable[date_col] >= select_end)
                       & (scoreable[date_col] < test_end)]
        tr_fit = tr[tr[man.target].notna()]
        sel_sc = sel[sel[man.target].notna()]
        te_sc = te[te[man.target].notna()]
        if len(tr_fit) < 200 or len(sel_sc) < 50 or len(te_sc) < 50:
            print(f"  skip {gname}: {len(tr_fit)} train / {len(sel_sc)} select "
                  f"/ {len(te_sc)} holdout rows")
            continue

        ref_fn = (ref_factory(tr_fit, man.target, date_col)
                  if ref_factory else None)

        # What a model that knows nothing scores against this reference.
        # Computed once, on the first feature set to be evaluated, because
        # it is a property of the REFERENCE and the window -- not of any
        # candidate. If it is materially above zero, every accuracy number
        # on this bench carries the same free head start.
        if not floor_report:
            _ref_te = (ref_fn(te_sc) if ref_fn
                       else sc.climatology_baseline(
                           tr_fit, man.target, date_col)(te_sc))
            floor_report = sc.skill_floor(tr_fit, te_sc, man.target,
                                          _ref_te, date_col) or {}
            if floor_report:
                f, verdict = floor_report["floor"], floor_report["verdict"]
                if verdict == "ok":
                    print(f"  skill floor {f:+.3f} ({floor_report['by']}) "
                          f"-- the reference beats a trivial predictor")
                else:
                    print(f"  WARNING  skill floor is {f:+.3f}, reached by "
                          f"{floor_report['by']}.")
                    print(f"           A model that knows nothing scores "
                          f"{f:.3f} against this reference, so every skill")
                    print(f"           number below is inflated by roughly "
                          f"that much. The reference is too weak to")
                    print(f"           measure against; zero on this bench "
                          f"does not mean no skill.")

        print(f"  {gname}: {len(cols)} features, {len(tr_fit):,} train / "
              f"{len(sel_sc):,} select / {len(te_sc):,} holdout rows", flush=True)

        if export:
            stride = ex._decimate(max(len(sel_sc), len(te_sc)))
            fm = {"step_hours": max(1, round(
                stride * tfm.step_hours(sub[date_col]))), "_stride": stride}
            for wname, part in (("select", sel_sc), ("holdout", te_sc)):
                t, o = ex.decimated(part[date_col], part[man.target], stride)
                fm[wname] = {"t": t, "obs": o}
            frames_meta[gname] = fm
        for cname, card in sorted(cards.items()):
            ok, why = card.feasible(len(tr_fit), len(cols))
            if not ok:
                continue
            t_cand = time.time()
            try:
                model = card.factory()
                model.fit(tr_fit[cols], tr_fit[man.target])
                edof = cx.effective_dof(model, tr_fit[cols])
                # Ranked on. Bare metric names, as the dashboard expects.
                row = sc.score_candidate(
                    model, card.factory, tr_fit, sel_sc, cols, man.target,
                    date_col=date_col, effective_dof=edof,
                    n_inputs=n_sensors, ref_fn=ref_fn, specs=scoredm)
                # Reported from, never ranked on. Same metrics, prefixed, so
                # that nothing downstream can use one where it means the other
                # without saying so in the column name.
                hold = sc.score_candidate(
                    model, card.factory, tr_fit, te_sc, cols, man.target,
                    date_col=date_col, effective_dof=edof,
                    n_inputs=n_sensors, ref_fn=ref_fn, specs=scoredm)
                row.update({f"holdout_{k}": v for k, v in hold.items()})
                # The manifest's own feature-list metrics, under the names it
                # gave them. They go in LAST so a manifest that declares its
                # own sensor-count plugin gets that plugin's answer and not
                # the default the bundle carries. Same value on both windows:
                # a feature set does not change between them.
                _fv = _feature_values(featm, cols, origins)
                row.update(_fv)
                row.update({f"holdout_{k}": v for k, v in _fv.items()})
            except Exception as e:                      # noqa: BLE001
                print(f"  {gname}/{cname}: {type(e).__name__}: {e}")
                continue

            # Manifest metrics the framework does not ship. Called by KIND,
            # which the registry reports, because a prediction metric and a
            # model metric take different arguments and guessing is how you
            # get a number that means nothing.
            if customs:
                # Both partitions, so a manifest's own metrics are reported
                # on the same footing as the builtins rather than existing
                # only on the ranked window.
                for part, prefix in ((sel_sc, ""), (te_sc, "holdout_")):
                    pred = model.predict(part[cols])
                    ref_part = (ref_fn(part) if ref_fn
                                else sc.climatology_baseline(
                                    tr_fit, man.target, date_col)(part))
                    for spec, d in customs:
                        fn = d["callable"]
                        # Framework metadata removed. `requires` selects the
                        # output type and `description` is prose for the
                        # page; both live inside `params:` and neither is a
                        # plugin argument. A custom metric declaring
                        # `requires: probabilistic` -- which the schema
                        # allows and the taxonomy reads -- was handed it as a
                        # keyword and raised TypeError. No shipped example
                        # does both, so it has never fired.
                        params = reg.metric_kwargs(spec.params)
                        key = prefix + spec.name
                        if d["kind"] == "prediction":
                            if "timestamps" in fn.__code__.co_varnames:
                                params["timestamps"] = part[date_col].to_numpy()
                            row[key] = fn(pred, part[man.target].to_numpy(),
                                          ref_part, **params)
                        elif d["kind"] == "model":
                            row[key] = fn(model, part[cols], part[man.target],
                                          ref_part, **params)

            if export:
                _st = frames_meta[gname]["_stride"]
                traces[f"{cname} - {gname}"] = {
                    "select": ex.decimated(
                        sel_sc[date_col], model.predict(sel_sc[cols]), _st)[1],
                    "holdout": ex.decimated(
                        te_sc[date_col], model.predict(te_sc[cols]), _st)[1],
                }

            try:
                _p = np.asarray(model.predict(te_sc[cols]), dtype="float64")
                resid[f"{cname} - {gname}"] = (
                    te_sc[date_col].to_numpy(),
                    _p - te_sc[man.target].to_numpy(dtype="float64"))
                _ps = np.asarray(model.predict(sel_sc[cols]), dtype="float64")
                sel_resid[f"{cname} - {gname}"] = (
                    sel_sc[date_col].to_numpy(),
                    _ps - sel_sc[man.target].to_numpy(dtype="float64"))
                # The raw loss, in the units the manifest states its
                # acceptance in. Every accuracy column on this half is a
                # SKILL score -- a ratio against the reference, clipped at
                # zero -- so there was no quantity on a candidate that could
                # be compared to a kW^2 or a degC^2 requirement at all. That
                # is the mechanical reason `acceptance` reached the export
                # and stopped: nothing in the frame was in its units.
                row["select_mse"] = float(np.nanmean(
                    (_ps - sel_sc[man.target].to_numpy(dtype="float64")) ** 2))
                row["holdout_mse"] = float(np.nanmean(
                    (_p - te_sc[man.target].to_numpy(dtype="float64")) ** 2))
            except Exception:                            # noqa: BLE001
                pass

            row.update({"model_id": f"{cname} - {gname}", "family": cname,
                        "feature_set": gname, "n_features": len(cols),
                        "feature_set_label": gname,
                        "complexity_class": card.complexity_class,
                        # How many rows each number was actually computed on.
                        #
                        # The payload asserted `common_rows` and carried
                        # nothing a reader could check it against, so a bench
                        # where the promise silently failed looked exactly
                        # like one where it held. The forecast half has
                        # reported `rows_verified` since the coverage rename;
                        # this is the simulation half's equivalent, and it is
                        # the evidence for the claim rather than the claim.
                        "n_train_rows": int(len(tr_fit)),
                        "n_select_rows": int(len(sel_sc)),
                        "n_holdout_rows": int(len(te_sc)),
                        "fit_seconds": round(time.time() - t_cand, 2)})
            rows.append(row)
            # Printed per candidate, and flushed. A run that reports nothing
            # for twenty minutes is indistinguishable from a hung one, and
            # gets killed by the user on that assumption -- which is what
            # happened the first time this was run on the reservoir example.
            if not quiet:
                print(f"    {cname:<22}{row['fit_seconds']:>7.1f}s  "
                      f"skill {row.get('level_skill', float('nan')):.3f}",
                      flush=True)

    if not rows:
        raise SystemExit("no candidate could be fitted; nothing to rank")

    # The forecast half, when the manifest declares one. Scored separately
    # and ranked separately: a simulation and a forecast are different
    # problems on the same record, and a single leaderboard across both
    # would compare numbers that do not mean the same thing.
    forecast_rows, forecast_runs = [], {}
    if man.forecast is not None:
        print("\n== forecast ==")
        forecast_rows, forecast_runs = run_forecast(
            man, src, frame, date_col, ref_factory,
            quiet=quiet, families=families, customs=customs)

    # -- rank --------------------------------------------------------------- #
    df = pd.DataFrame(rows)

    # Which of these the evidence can actually tell apart.
    #
    # Anchored on ACCURACY, not on the three-axis winner, and deliberately:
    # the axis weights are a slider on the page, so a verdict relative to the
    # weighted winner would be wrong the moment anyone moved one. Accuracy is
    # fixed for a given bench, so the verdict stays true however the weights
    # are set.
    #
    # Chosen on the SELECT window and tested on the hold-out. That is the
    # protocol the manifest already declares -- `ranked_on: select,
    # reported_on: test` -- and what the README promises: "the test partition
    # is reported from, never selected on". This chose the leader by hold-out
    # score and then tested every candidate against it on the same hold-out,
    # which broke both. It is selection and inference on one sample: the
    # winner of a noisy maximum is biased upward by construction, so the gaps
    # to it are overstated and real ties are called apart. On a null of 30
    # equally good candidates that ran at 36% false "distinguishable" against
    # a nominal 5%; with the leader pre-specified the same test gives 7%.
    #
    # By RMSE rather than by `level_skill`, which is clipped at zero. Where
    # every candidate's skill clipped to 0 -- a bench beaten outright by its
    # own reference -- `idxmax` returned the FIRST ROW rather than the best
    # model, and the page named an arbitrary candidate leader with nothing to
    # show anything was wrong. A raw error has no floor to collapse onto.
    if resid and sel_resid:
        shared = [m for m in sel_resid if m in resid]
        best = min(shared, key=lambda m: float(
            np.sqrt(np.nanmean(sel_resid[m][1] ** 2)))) if shared else None
        if best is not None:
            # From the manifest, not from a constant here. draws/unit/seed
            # were declared in every example and read by nothing: a user
            # setting draws to 10,000 believed they had done something and
            # had not. Inert configuration is worse than absent, because it
            # looks like a control.
            boot = (man.evaluation or {}).get("bootstrap") or {}
            # Raises on `origin_block`, which this half cannot honour.
            _bootstrap_unit(man, "simulation")
            verdicts = unc.leader_verdicts(
                resid, best,
                draws=int(boot.get("draws", 2000)),
                seed=int(boot.get("seed", 0)))
            # Translated to the page's key names. Setting the raw dict here
            # put `lo`/`hi` where the page reads `ci_lo`/`ci_hi`, so the chip
            # rendered and its tooltip read "95% CI [undefined, undefined]".
            df["vs_leader"] = df["model_id"].map(
                unc.for_page(verdicts, unit="hours"))
            print(f"\n  leader (lowest select RMSE): {best}")
            print(f"  {unc.summarise(verdicts)}")

    # The same question on the forecast half. Until now only the
    # Guntersville-specific script 16 computed this, so any project driven by
    # a manifest got ties marked on its simulation half and a bare ranking on
    # its forecast half -- the half whose effective sample size is the
    # smallest, and so the half where an unsupported ordering is likeliest.
    #
    # Anchored on the lowest RMSE rather than the weighted winner, for the
    # reason given above -- and on the SELECT window's RMSE, with the test
    # measured on the hold-out origins.
    #
    # This used to pick the leader and measure the gaps on the same pooled
    # set of every origin in the record, defended by the fact that a
    # rolling-origin backtest is out of sample at every origin. It is, and
    # that is not the point: being out of sample protects one candidate's
    # number, and says nothing about choosing the best of fifty of them and
    # then testing the other forty-nine against that choice on the same
    # rows. On a null of 30 equally good candidates the pooled version ran
    # at 36% false "distinguishable" against a nominal 5%.
    if forecast_rows and forecast_runs:
        scored = [r for r in forecast_rows
                  if r.get("rmse") is not None and r["rmse"] == r["rmse"]]
        if scored:
            fbest = min(scored, key=lambda r: r["rmse"])["model_id"]
            boot = (man.evaluation or {}).get("bootstrap") or {}
            funit = _bootstrap_unit(man, "forecast")
            held = {mid: res[res["origin"] >= select_end]
                    for mid, res in forecast_runs.items()}
            held = {mid: r for mid, r in held.items() if not r.empty}
            if funit == "origin_block":
                fverdicts = unc.leader_verdicts_by_origin(
                    {mid: (res["origin"].to_numpy(),
                           res["valid_time"].to_numpy(),
                           res["error"].to_numpy(dtype="float64"))
                     for mid, res in held.items()},
                    fbest,
                    draws=int(boot.get("draws", 2000)),
                    seed=int(boot.get("seed", 0))) if fbest in held else {}
            else:
                # Row blocks on a forecast half, because the manifest asked
                # for them. It is the weaker test and the project says so:
                # consecutive origins six hours apart over a 384-hour horizon
                # overlap almost completely, so resampling rows counts one
                # issued forecast as hundreds of independent observations.
                # Measured on a synthetic bench where 15% of issues go wrong
                # across their whole horizon, grouping by origin widens the
                # interval 3.0x. Selectable, because reproducing an older
                # number is a real need, and never the default.
                print("  bootstrap: resampling ROW BLOCKS on the forecast "
                      "half, as the manifest asks. Origins overlap, so this "
                      "treats one issued forecast as many independent "
                      "observations and reports a narrower interval than the "
                      "evidence supports.")
                fverdicts = unc.leader_verdicts(
                    {mid: (res["valid_time"].to_numpy(),
                           res["error"].to_numpy(dtype="float64"))
                     for mid, res in held.items()},
                    fbest,
                    draws=int(boot.get("draws", 2000)),
                    seed=int(boot.get("seed", 0))) if fbest in held else {}
            # Whole origins were resampled, so the page must say "origins"
            # and not "hours": the same effective n means a very different
            # amount of evidence between them.
            # Named after what was ACTUALLY resampled, not after the half it
            # ran on. The two carry very different amounts of evidence for
            # the same count, so a page reading "n = 195 origins" beside a
            # number computed over rows would overstate it by the 3.0x this
            # project measured.
            shaped = unc.for_page(
                fverdicts,
                unit="origins" if funit == "origin_block" else "hours")
            for r in forecast_rows:
                r["vs_leader"] = shaped.get(r["model_id"])
            print(f"\n  forecast leader (lowest SELECT RMSE): {fbest}")
            if fverdicts:
                print(f"  measured on {len(held)} candidates' hold-out "
                      f"origins")
                print(f"  {unc.summarise(fverdicts)}")
            else:
                print("  no hold-out origins to measure the gaps on; "
                      "no verdicts")

    # The floor comes from the manifest, like the bootstrap settings above.
    # A constant here would be a number nobody declared and nobody could
    # change; 0.0 is the default, and it is the weakest bar that still means
    # anything -- beat the reference, at all, on the window that decides.
    prefs = tx.Preferences(
        axis_weights=dict(man.default_weights),
        # Per-metric weights, from the manifest.
        #
        # `Preferences.metric_weights` and `normalised_metric_weights` have
        # existed and worked the whole time; nothing ever filled the dict, so
        # every metric weighed 1.0 within its axis and `weight: 2.0` in a
        # manifest did nothing at all. The building example declares exactly
        # that on `peak_window_skill` -- the demand charge is set in that
        # window, so error there is worth several times error at 3am -- and
        # the bench has been ranking as though it had not. Review finding H3.
        #
        # Inert configuration is worse than absent configuration, because it
        # looks like a control that has been used.
        metric_weights={m.name: float(m.weight) for m in man.metrics},
        accuracy_floor=(man.evaluation or {}).get("accuracy_floor", 0.0))

    # The Rashomon set: every model that meets the stated requirement.
    #
    # This is the step the README promises and the runner did not take. The
    # manifest's `acceptance` was read once, in `export.build_payload`, and
    # printed in the page header as though it had filtered something. It had
    # not: `cli.py` did not import `sets.py` at all, so |F| was ranked and
    # |R(F)| was never built. See `sets.acceptance_set`.
    acceptance = (man.evaluation or {}).get("acceptance")
    df, accept_report = rs.acceptance_set(df, acceptance)
    _print_acceptance(accept_report, man)

    ranked = tx.score(df, prefs).sort_values("overall_score", ascending=False)

    # Ranked, not fitted. `tx.score` gives an ineligible candidate a NaN
    # overall and sorts it to the bottom, so the table below holds only the
    # candidates still in contention -- and announcing the size of the
    # fitted field above it claimed every one of them had been ranked. On a
    # bench where the acceptance threshold removes two thirds, that is the
    # same overstatement finding C1 is about, one line further down.
    _n_ranked = int(ranked["eligible"].sum()) if "eligible" in ranked else len(ranked)
    _excluded = len(ranked) - _n_ranked
    print(f"\n{_n_ranked} of {len(ranked)} candidates ranked on the "
          f"manifest's own weights"
          + (f"  ({_excluded} excluded)" if _excluded else ""))
    if _excluded:
        for reason, n in (ranked.loc[~ranked["eligible"], "ineligible_reason"]
                          .value_counts().items()):
            print(f"    {n:>4}  {reason}")
    axis_cols = [f"{a}_score" for a in man.axis_names]
    head = ["model_id"] + axis_cols + ["overall_score"]
    show = ranked[head].head(top).copy()
    for c in axis_cols + ["overall_score"]:
        show[c] = show[c].astype(float).round(3)
    widths = {"model_id": 38}
    print("  " + "model_id".ljust(widths["model_id"]) +
          "".join(a[:13].rjust(15) for a in man.axis_names) + "overall".rjust(10))
    for _, r in show.iterrows():
        print("  " + str(r.model_id)[:widths["model_id"]].ljust(widths["model_id"]) +
              "".join(f"{r[c]:>15.3f}" for c in axis_cols) +
              f"{r.overall_score:>10.3f}")
    print(f"\nran in {time.time() - t0:.1f}s")
    if export:
        extra_uses = {}
        if forecast_rows:
            fdf, _ = rs.acceptance_set(pd.DataFrame(forecast_rows), acceptance)
            franked = tx.score(fdf, prefs).sort_values("overall_score",
                                                       ascending=False)
            extra_uses["forecast"] = franked
        out = ex.write(export, ex.build_payload(
            man, ranked, groups, tx, describe=desc,
            extra_uses=extra_uses, skill_floor=floor_report,
            acceptance_report=accept_report))
        print(f"   wrote {out}  ({out.stat().st_size / 1024:.0f} KB)")
        if forecast_runs and extra_uses.get("forecast") is not None:
            fpath = out.parent / (out.stem + ".forecast.json")
            fout = ex.write(fpath, ex.build_forecast_series(
                man, extra_uses["forecast"], forecast_runs,
                pd.Timestamp(man.windows.select_end, tz=man.timezone)))
            print(f"   wrote {fout}  "
                  f"({fout.stat().st_size / 1024:.0f} KB, forecast traces)")

        if traces:
            spath = out.parent / (out.stem + ".series.json")
            sout = ex.write(spath, ex.build_series(
                man, ranked, traces, frames_meta))
            print(f"   wrote {sout}  "
                  f"({sout.stat().st_size / 1024:.0f} KB, "
                  f"predicted vs observed)")
        print(f"   build the page with:  python dashboard/build.py "
              f"--data {out} --out <path>")

    return ranked


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("manifest")
    ap.add_argument("--top", type=int, default=8)
    ap.add_argument("--quiet", action="store_true")
    ap.add_argument("--families", default="",
                    help="comma-separated subset, e.g. Ridge,GLM. The full "
                         "repository on a wide feature set is expensive.")
    ap.add_argument("--groups", default="",
                    help="comma-separated feature groups to run.")
    ap.add_argument("--export", default=None, metavar="PATH",
                    help="write a dashboard payload (bench.json) to PATH")
    a = ap.parse_args()
    run(a.manifest, top=a.top, quiet=a.quiet,
        families=[f for f in a.families.split(",") if f],
        only_groups=[g for g in a.groups.split(",") if g],
        export=a.export)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
