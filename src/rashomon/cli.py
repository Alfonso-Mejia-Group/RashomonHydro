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
scores on the held-out window, and ranks. It does NOT do the hyperparameter
search, the bootstrap, the forecast half or the dashboard export, which
remain wired to the reservoir example.

That boundary is honest rather than convenient: the core loop is the part
that has to be general for the framework's claim to mean anything, so it is
the part that is general first. The rest is work, not doubt.

Transformations ARE applied, together with the embargo that makes them
safe: see src/rashomon/transforms.py, and framework/test_embargo.py for the
step-function measurement that sizes it.
"""
from __future__ import annotations

import argparse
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
    """The reference baseline named by the manifest, or None for the default."""
    spec = (man.reference or {}).get("plugin", "")
    if not spec or spec.startswith("builtin:"):
        return None                      # scoring falls back to climatology
    obj = reg._import_path(spec)
    return obj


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

def _forecast_auditability(arch, card, n_models: int, n_features: int) -> dict:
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
    """
    out: dict = {}
    jobs = (("reproducibility", lambda m: sc.reproducibility(m)),
            ("structural_transparency",
             lambda m: sc.structural_transparency(m, n_features, float("nan"))))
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


def run_forecast(man, src, frame, date_col, ref_factory, quiet=False,
                 families=None, customs=()):
    """Rolling-origin backtest for every (architecture x learner) pair.

    Returns rows in the same shape the simulation half produces, so the same
    ranking and the same page handle both. The metric NAMES are the
    manifest's, which is what lets one taxonomy score two different problems.

    A forecast is scored the way it would be used: at each origin the model
    sees only data strictly before that time, issues the full horizon, and is
    verified against what happened. What it may use at issue time is the
    manifest's decision, not this function's.
    """
    spec = man.forecast
    if spec is None:
        return [], {}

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

    origins = sorted(pd.DatetimeIndex(fframe["analysis_time"]).unique())
    print(f"  forecast: {len(origins):,} origins x {spec.horizon_hours}h "
          f"horizon, refit every {spec.refit_every}"
          + ("  [PERFECT FORCING -- an upper bound, not the operational "
             "system]" if spec.perfect_forcing else ""))

    # -- the reference ------------------------------------------------------ #
    # The reference is given the WHOLE record, not just pre-origin history.
    #
    # Persistence is a lookup, and the value it looks up is the observation
    # at the ORIGIN -- which is known at issue time by definition, so reading
    # it is not leakage. Restricting the table to pre-origin history, as an
    # earlier version did, made it return one constant for every valid time
    # after the first origin: a flat line masquerading as persistence, weak
    # enough to hand every candidate skill it had not earned. A persistence
    # ARCHITECTURE scored 0.052 against it, when the only honest answer is
    # zero, and that was the clue.
    #
    # The sharp edge this leaves: a LEARNED reference -- a climatology --
    # fitted over the whole record would leak. Persistence does not learn,
    # and a manifest choosing something that does should fit it on history.
    hist = frame
    ref_spec = spec.reference or (man.reference or {}).get("plugin", "")
    if ref_spec:
        d = reg.resolve_metric(ref_spec)
        ref_fn = d["callable"](hist.rename(columns={date_col: "date"}),
                               man.target, "date")
    else:
        ref_fn = ref_factory(hist, man.target, date_col) if ref_factory else None

    # -- candidates --------------------------------------------------------- #
    cards = {c.name: c for c in repo.build_repository(include_flexible=True)}
    wanted = {n for sp in man.models for n in reg.resolve_models(sp)}
    cards = {k: v for k, v in cards.items() if k in wanted}
    if families:
        cards = {k: v for k, v in cards.items() if k in set(families)}

    rows = []
    # The backtest rows themselves, kept so the lead plot can draw the
    # trajectories that produced the numbers rather than a second set.
    runs: dict = {}
    for aname, factory in archs.items():
        for cname, card in sorted(cards.items()):
            t0 = time.time()
            try:
                arch = factory(card.factory)
                res = backtest(arch, fframe, list(exog), origins,
                               target=man.target,
                               train_window_hours=spec.train_window_hours,
                               refit_every=spec.refit_every)
            except Exception as e:                       # noqa: BLE001
                print(f"    {cname}/{aname}: {type(e).__name__}: "
                      f"{str(e)[:70]}")
                continue
            if res is None or len(res) == 0:
                continue

            # `origin` is this frame's name for the issue time; the
            # reference protocol calls it analysis_time. Without the rename
            # persistence fell through to its plain-series branch and read
            # the last value before each VALID time -- a one-step-ahead
            # oracle, which is a different and much stronger baseline than
            # the one the manifest asked for.
            ref = (ref_fn(res.rename(columns={"valid_time": "date",
                                              "origin": "analysis_time"}))
                   if ref_fn is not None else np.full(len(res), np.nan))
            row = fx.score_run(res, ref, spec.bands)
            if not row:
                continue

            # The manifest's OWN prediction metrics, computed on the
            # forecast's rows. Without this a project's custom accuracy
            # measure -- the whole reason it wrote one -- exists on the
            # simulation half and silently not on the forecast half, and the
            # axis it loads is scored on fewer metrics than it declares.
            for spec_m, d in customs:
                if d["kind"] != "prediction":
                    continue
                fn = d["callable"]
                params = dict(spec_m.params or {})
                if "timestamps" in fn.__code__.co_varnames:
                    params["timestamps"] = res["valid_time"].to_numpy()
                try:
                    row[spec_m.name] = fn(
                        res["predicted"].to_numpy(dtype="float64"),
                        res["observed"].to_numpy(dtype="float64"),
                        np.asarray(ref, dtype="float64"), **params)
                except Exception:                        # noqa: BLE001
                    row[spec_m.name] = float("nan")

            # The axes the backtest cannot measure, taken from what the
            # candidate IS rather than from what it scored. n_models is the
            # operational-complexity number: how many fitted objects an
            # operator trains, monitors and retrains.
            n_models = int(getattr(arch, "n_models", 1))
            row.update({
                "model_id": f"{cname}/{aname}",
                "architecture": aname,
                "learner": cname,
                "family": cname,
                "feature_set": "forecast_inputs",
                "feature_set_label": "forecast_inputs",
                "n_models": n_models,
                "n_features": len(exog),
                "inputs": sorted(exog),
                "dependency_surface": len(exog),
                "complexity_class": card.complexity_class,
                "is_probabilistic": getattr(arch, "predict_sd", None) is not None,
                "inputs_available": True,
                "perfect_forcing": bool(spec.perfect_forcing),
                "fit_seconds": round(time.time() - t0, 2),
            })
            # The axis the forecast half used to score on nothing at all.
            row.update(_forecast_auditability(arch, card, n_models, len(exog)))
            # And the row-completeness figure the Guntersville exporter has
            # always carried, under the name that does not collide with the
            # simulation half's interval coverage.
            row["rows_verified"] = round(
                float(res.attrs.get("rows_verified", 1.0)), 4)
            rows.append(row)
            runs[row["model_id"]] = res
            if not quiet:
                print(f"    {cname + '/' + aname:<34}"
                      f"{row['fit_seconds']:>7.1f}s  "
                      f"rmse {row.get('rmse', float('nan')):.3f}  "
                      f"skill {row.get('level_skill', float('nan')):.3f}",
                      flush=True)

    _report_axis_coverage(man, rows)
    return rows, runs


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
    # Held-out residuals per candidate, kept for the paired bootstrap.
    # Stored WITH their timestamps: feature sets survive different dropna
    # calls, so two candidates' error series are not the same rows and
    # pairing them by position would difference unrelated hours.
    resid: dict = {}
    wanted_groups = set(only_groups or [])
    for gname, cols in groups.items():
        if wanted_groups and gname not in wanted_groups:
            continue
        cols = [c for c in cols if c in frame.columns]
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
        sel = sub[(sub[date_col] >= train_end) & (sub[date_col] < select_end)]
        te = sub[(sub[date_col] >= select_end) & (sub[date_col] < test_end)]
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
                    n_inputs=len(cols), ref_fn=ref_fn)
                # Reported from, never ranked on. Same metrics, prefixed, so
                # that nothing downstream can use one where it means the other
                # without saying so in the column name.
                hold = sc.score_candidate(
                    model, card.factory, tr_fit, te_sc, cols, man.target,
                    date_col=date_col, effective_dof=edof,
                    n_inputs=len(cols), ref_fn=ref_fn)
                row.update({f"holdout_{k}": v for k, v in hold.items()})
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
                        params = dict(spec.params or {})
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
            except Exception:                            # noqa: BLE001
                pass

            row.update({"model_id": f"{cname} - {gname}", "family": cname,
                        "feature_set": gname, "n_features": len(cols),
                        "feature_set_label": gname,
                        "complexity_class": card.complexity_class,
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
    # Anchored on the best HOLDOUT ACCURACY, not on the three-axis winner,
    # and deliberately: the axis weights are a slider on the page, so a
    # verdict relative to the weighted winner would be wrong the moment
    # anyone moved one. Accuracy is fixed for a given bench, so the verdict
    # computed here stays true however the weights are set. This is also
    # what the forecast half anchors on, so "tied with leader" means the
    # same thing on both.
    if resid and "holdout_level_skill" in df.columns:
        best = df.loc[df["holdout_level_skill"].idxmax(), "model_id"]             if df["holdout_level_skill"].notna().any() else None
        if best in resid:
            # From the manifest, not from a constant here. draws/unit/seed
            # were declared in every example and read by nothing: a user
            # setting draws to 10,000 believed they had done something and
            # had not. Inert configuration is worse than absent, because it
            # looks like a control.
            boot = (man.evaluation or {}).get("bootstrap") or {}
            verdicts = unc.leader_verdicts(
                resid, best,
                draws=int(boot.get("draws", 2000)),
                seed=int(boot.get("seed", 0)))
            # Translated to the page's key names. Setting the raw dict here
            # put `lo`/`hi` where the page reads `ci_lo`/`ci_hi`, so the chip
            # rendered and its tooltip read "95% CI [undefined, undefined]".
            df["vs_leader"] = df["model_id"].map(
                unc.for_page(verdicts, unit="hours"))
            print(f"\n  leader (best holdout accuracy): {best}")
            print(f"  {unc.summarise(verdicts)}")

    # The same question on the forecast half. Until now only the
    # Guntersville-specific script 16 computed this, so any project driven by
    # a manifest got ties marked on its simulation half and a bare ranking on
    # its forecast half -- the half whose effective sample size is the
    # smallest, and so the half where an unsupported ordering is likeliest.
    #
    # Anchored on the lowest RMSE rather than the weighted winner, for the
    # reason given above. There is no hold-out split to prefer here: a
    # rolling-origin backtest is already out of sample at every origin, since
    # the model is refitted on data strictly before the issue time and never
    # sees what it is scored against.
    if forecast_rows and forecast_runs:
        scored = [r for r in forecast_rows
                  if r.get("rmse") is not None and r["rmse"] == r["rmse"]]
        if scored:
            fbest = min(scored, key=lambda r: r["rmse"])["model_id"]
            boot = (man.evaluation or {}).get("bootstrap") or {}
            fverdicts = unc.leader_verdicts_by_origin(
                {mid: (res["origin"].to_numpy(),
                       res["valid_time"].to_numpy(),
                       res["error"].to_numpy(dtype="float64"))
                 for mid, res in forecast_runs.items()},
                fbest,
                draws=int(boot.get("draws", 2000)),
                seed=int(boot.get("seed", 0)))
            # Whole origins were resampled, so the page must say "origins"
            # and not "hours": the same effective n means a very different
            # amount of evidence between them.
            shaped = unc.for_page(fverdicts, unit="origins")
            for r in forecast_rows:
                r["vs_leader"] = shaped.get(r["model_id"])
            print(f"\n  forecast leader (lowest RMSE): {fbest}")
            print(f"  {unc.summarise(fverdicts)}")

    # The floor comes from the manifest, like the bootstrap settings above.
    # A constant here would be a number nobody declared and nobody could
    # change; 0.0 is the default, and it is the weakest bar that still means
    # anything -- beat the reference, at all, on the window that decides.
    prefs = tx.Preferences(
        axis_weights=dict(man.default_weights),
        accuracy_floor=(man.evaluation or {}).get("accuracy_floor", 0.0))
    ranked = tx.score(df, prefs).sort_values("overall_score", ascending=False)

    print(f"\n{len(ranked)} candidates, ranked on the manifest's own weights")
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
            fdf = pd.DataFrame(forecast_rows)
            franked = tx.score(fdf, prefs).sort_values("overall_score",
                                                       ascending=False)
            extra_uses["forecast"] = franked
        out = ex.write(export, ex.build_payload(
            man, ranked, groups, tx, describe=desc,
            extra_uses=extra_uses, skill_floor=floor_report))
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
