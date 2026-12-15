"""Fit and score every candidate, and export the dashboard's data.

The expensive half -- fitting models and measuring the ten metrics -- runs here,
once. The interactive half is arithmetic on the result: normalising metrics,
applying the user's weights, re-ranking. That runs in the browser.
"""
from __future__ import annotations

import json
import sys
import time
import warnings
from itertools import product
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd

from guntersville import availability as av
from rashomon import complexity as cx
from guntersville import config as cfg
from guntersville import data as gdata
from guntersville import features as feat
from rashomon import repository as repo
from rashomon import scoring as sc
from rashomon import taxonomy as tx

# Three partitions, ordered and disjoint, as Algorithm 2 specifies:
#
#   train  ..< 2023-07-01     fit the models
#   select 2023-07-01 ..      rank, shortlist, probe the accuracy ceiling
#   test   2024-02-01 ..      touched once, to report what the winner does
#
# The select partition used to be named and then thrown away -- `tr` ran to
# SELECT_START and `te` began at TEST_START, leaving seven months and ~5,100
# rows unused while all 416 candidates were ranked on the test set. Picking the
# best of 416 by their test score and then reporting that same score is
# selection bias, however honest each individual metric is.
SELECT_START = pd.Timestamp("2023-07-01", tz="UTC")
TEST_START = pd.Timestamp("2024-02-01", tz="UTC")
TEST_END = pd.Timestamp("2024-09-15", tz="UTC")     # target sensor drifts here


def embargo_hours(ma: int, align: str) -> int:
    """Gap to leave before a boundary so no row can see across it.

    A right-aligned moving average is causal and reaches back only, so it needs
    nothing. A centred one at time t spans t +/- ma/2, which was measured
    directly: with a step-function marker series, exactly ma/2 rows before a
    boundary carry post-boundary values (36 h at ma=72, 168 h at ma=336).
    Without an embargo the last week of the select partition would contain test
    observations, and selection would be reading the very data it is meant to
    be held out from.

    INTERP_MAXGAP is added on top because na_approx interpolates the inputs
    across gaps of up to that many hours, and linear interpolation is
    bidirectional -- a pre-boundary gap can be filled from a post-boundary
    reading.
    """
    return (ma // 2 if align == "center" else 0) + cfg.INTERP_MAXGAP


MA_WINDOWS = (72, 336)
FEATURE_SETS = list(feat.FEATURE_SET_CATEGORIES) + ["manual_selection"]

#: Model configurations drawn from the repository, with the hyperparameters the
#: downstream search would tune.
CONFIGS = [
    ("GLM", {}),
    ("Ridge", {"a": 1.0}), ("Ridge", {"a": 100.0}),
    ("Lasso", {"a": 0.01}),
    ("PCR", {"k": 2}), ("PCR", {"k": 6}),
    ("GPR-linear", {"v": 1.0}), ("GPR-linear", {"v": 10.0}), ("GPR-linear", {"v": 100.0}),
    ("SVR-linear", {"C": 0.01}), ("SVR-linear", {"C": 0.1}),
    ("RandomForest", {"d": 12}),
    ("HistGradientBoosting", {"lr": 0.1}),
]


def build_candidates(raw, inventory, model_use):
    task = av.FORECAST if model_use == tx.ModelUse.FORECAST else av.ASSIMILATION
    aligns = ("right",) if model_use == tx.ModelUse.FORECAST else ("right", "center")
    library = {c.name: c for c in repo.build_repository(include_flexible=True)}

    rows, ceilings = [], {}

    # Every candidate is scored on the SAME dates, whatever its transformation.
    #
    # The partitions below are cut from the POST-MA frame, so the moving average
    # decides which rows survive: a 336-hour window needs more of its span
    # present than a 72-hour one and drops more rows near every gap. Measured on
    # the bench's own test window that is 4,169 rows at ma=336 right against
    # 4,480 at ma=72 centre -- a 7.5% spread, concentrated exactly where the
    # record is patchy and therefore where prediction is hardest. Candidates
    # ranked against each other on different evidence are not ranked at all.
    #
    # So: take the intersection across every (ma, align) first, and score
    # everyone on it. The cost is the rows only a short window could reach,
    # which is the right thing to give up -- it is a cost of the comparison, not
    # of any one candidate.
    common_dates = None
    for ma, align in product(MA_WINDOWS, aligns):
        f = feat.add_ma_columns(raw, ma, align=align,
                                source_cols=cfg.MA_SOURCE_COLS)
        fc = [c for c in f.columns if c != cfg.TARGET]
        d = set(f.dropna(subset=fc)["date"])
        common_dates = d if common_dates is None else (common_dates & d)
    print(f"  common evaluable dates across all transformations: "
          f"{len(common_dates):,}", flush=True)

    for ma, align in product(MA_WINDOWS, aligns):
        frame = feat.add_ma_columns(raw, ma, align=align,
                                    source_cols=cfg.MA_SOURCE_COLS)
        # Drop rows missing a PREDICTOR; keep rows missing only the target. A
        # plain dropna() would delete every hour the Taildeck gage was offline
        # -- 947 hours of the held-out window -- even though every predictor is
        # present for them. Those rows cannot be scored, but they can be
        # predicted, and 13_export_series.py plots them.
        feature_cols = [c for c in frame.columns if c != cfg.TARGET]
        frame = frame.dropna(subset=feature_cols)
        frame = frame[frame["date"].isin(common_dates)].reset_index(drop=True)

        # Fitting and scoring need an observed target, so both run on the
        # subset that has one. The partitions below are therefore unchanged in
        # meaning: every metric is still computed only where truth exists.
        scored = frame[frame[cfg.TARGET].notna()]

        # Embargo the trailing edge of each partition only. Rows near the START
        # of a partition look backwards into the previous one, which is past
        # data and legitimate at deployment; rows near its END look forward into
        # the next, which is not.
        gap = pd.Timedelta(hours=embargo_hours(ma, align))
        tr = scored[scored.date < SELECT_START - gap]
        se = scored[(scored.date >= SELECT_START) & (scored.date < TEST_START - gap)]
        te = scored[(scored.date >= TEST_START) & (scored.date < TEST_END)]
        # Gate on the partitions used to BUILD a candidate, never on the one
        # used to report it. Including `te` here let the size of the test set
        # decide which configurations entered the pool at all -- a weak channel,
        # since only a count crosses, but the test partition should have no say
        # in what gets built. If a configuration is viable to fit and rank, it
        # is scored, and a thin test set is reported rather than silently
        # removing the candidate.
        if min(len(tr), len(se)) < 500:
            continue
        if len(te) < 500:
            print(f"    NOTE ma={ma} {align}: only {len(te)} test rows",
                  flush=True)

        for fs in FEATURE_SETS:
            cols = feat.feature_set_columns(frame, fs)
            if not cols or not inventory.is_feasible_set(cols, task, 0.0):
                continue

            key = f"{fs}|ma{ma}|{align}"
            # Ceiling on the SELECT partition. It decides whether the flexible
            # classes get pruned (step 5), so computing it on `te` let the test
            # set choose which models were even considered.
            ceiling = repo.flexibility_ceiling(tr[cols], tr[cfg.TARGET],
                                               se[cols], se[cfg.TARGET])
            meta = repo.meta_features(tr[cols], tr[cfg.TARGET])
            shortlist, rejected = repo.shortlist(
                list(library.values()), meta, k=6, ceiling=ceiling)
            ceilings[key] = {
                "feature_set": fs, "ma": ma, "align": align,
                "meta": {k: (None if not np.isfinite(v) else round(float(v), 5))
                         for k, v in meta.items()},
                "ceiling": {k: (round(float(v), 5) if isinstance(v, (int, float))
                                and np.isfinite(v) else v)
                            for k, v in ceiling.items()},
                "shortlist": [c.name for c in shortlist],
                "rejected": [{"model": n, "reason": r} for n, r in rejected],
            }

            for name, kwargs in CONFIGS:
                card = library[name]
                ok, _ = card.feasible(len(tr), len(cols))
                if not ok:
                    continue
                factory = (lambda c=card, kw=kwargs: c.factory(**kw))
                try:
                    model = factory().fit(tr[cols], tr[cfg.TARGET])
                    edf = cx.effective_dof(model, tr[cols])
                    # Scored twice against the same fit. The SELECT scores carry
                    # the metric names, because those are what the dashboard
                    # ranks on. The TEST scores go in under holdout_* and are
                    # read only after the ranking is settled -- that is the
                    # whole point of keeping them apart.
                    #
                    # Against a reference this script NAMES, rather than one
                    # it lets each metric pick for itself. The value is
                    # unchanged -- `score_candidate` fell back to exactly
                    # this, fitted on exactly this partition -- so the bench
                    # does not move. What changes is that the choice is
                    # stated once here instead of being made independently
                    # inside each metric.
                    #
                    # That silence was a live defect elsewhere.
                    # `drift_robustness` built its own hour-of-year
                    # climatology and scored against it while the accuracy
                    # metrics beside it scored against the manifest's
                    # declared reference. Here the two happen to coincide,
                    # because `guntersville.yaml` declares
                    # `builtin:hour_of_year_climatology` and the fallback IS
                    # that -- so this bench was correct by luck. On the
                    # appliances bench, which declares a weekday-hour
                    # profile, the same silence put a model with 0.027 skill
                    # at 0.945 drift_robustness (review finding H1). Change
                    # that one manifest line and this script would have
                    # acquired the same defect without a word.
                    ref_fn = sc.climatology_baseline(tr, cfg.TARGET)
                    m = sc.score_candidate(model, factory, tr, se, cols,
                                           cfg.TARGET, effective_dof=edf,
                                           n_inputs=cx.distinct_sensors(cols),
                                           ref_fn=ref_fn)
                    held = sc.score_candidate(model, factory, tr, te, cols,
                                              cfg.TARGET, effective_dof=edf,
                                              n_inputs=cx.distinct_sensors(cols),
                                              ref_fn=ref_fn)
                except Exception as exc:                       # noqa: BLE001
                    print(f"    skip {name}|{key}: {type(exc).__name__}")
                    continue

                m.update({f"holdout_{k}": v for k, v in held.items()
                          if k not in ("is_probabilistic", "inputs_available")})

                hp = ", ".join(f"{k}={v}" for k, v in kwargs.items()) or "defaults"
                m.update({
                    "model_id": f"{name} · {fs} · ma{ma} · {align}",
                    "family": name,
                    "feature_set": fs,
                    "ma": ma,
                    "align": align,
                    "hyperparam": hp,
                    "effective_dof": None if not np.isfinite(edf) else round(float(edf), 3),
                    "n_features": len(cols),
                    "inputs": sorted({c[:-3] if c.endswith("_ma") else c for c in cols}),
                    "engineered": [c for c in cols if c.endswith("_ma")],
                    "complexity_class": card.complexity_class,
                    "tags": sorted(card.tags),
                    "note": card.note,
                    "in_shortlist": name in {c.name for c in shortlist},
                    "ceiling_key": key,
                })
                rows.append(m)
        print(f"    ma={ma:4d} align={align:6s} -> {len(rows)} candidates", flush=True)

    _disambiguate(rows)
    return rows, ceilings


def _disambiguate(rows: list) -> None:
    """Make `model_id` identify a candidate, in place.

    CONFIGS may list one model family several times with different
    hyperparameters, but the label was built from family, feature set, window
    and alignment only -- so 160 of 416 simulation candidates shared a label
    with another. Rows under `Ridge . final_temp . ma72 . right` differed in
    level_skill (0.870 vs 0.873), shape_skill (0.548 vs 0.587),
    holdout_level_skill (0.717 vs 0.758) and feature_attribution (0.556 vs
    0.333) -- the same name over materially different results.

    Inside the dashboard that is survivable, because everything keys on array
    position. Outside it is not: a results table with two identically named
    rows and a 0.04 gap in held-out skill is unreadable, and any join or
    deduplication on the label silently keeps whichever row happened to sort
    last. That is not hypothetical -- it produced a wrong answer while
    checking whether ternary positions depend on the weighting.

    The suffix is added ONLY where a label is shared, so the 256 already-unique
    labels stay short.
    """
    from collections import defaultdict
    groups = defaultdict(list)
    for r in rows:
        groups[r["model_id"]].append(r)

    for label, group in groups.items():
        if len(group) < 2:
            continue
        # Distinct hyperparameters resolve it; identical ones cannot, and a
        # positional index would be a different and worse kind of label, so
        # those are left alone and reported.
        if len({r.get("hyperparam") for r in group}) == len(group):
            for r in group:
                r["model_id"] = f"{label} · {r['hyperparam']}"
        else:
            print(f"    NOTE: {len(group)} candidates share '{label}' and are "
                  f"not separated by hyperparam", flush=True)


def clean(value):
    if isinstance(value, (np.bool_, bool)):
        return bool(value)
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (float, np.floating)):
        return None if not np.isfinite(value) else round(float(value), 5)
    if isinstance(value, (list, tuple)):
        return [clean(v) for v in value]
    return value


def report_selection_bias(rows: list, label: str) -> None:
    """How much of the winner's score was the act of choosing it.

    Rank on select, then read the same model's test score. The drop is the
    optimism that ranking on the test set would have hidden -- and the gap
    between the winner's test score and the best test score available is what
    choosing on select cost, which is the price of an honest number.
    """
    scored = [r for r in rows
              if r.get("level_skill") is not None and np.isfinite(r["level_skill"])
              and r.get("holdout_level_skill") is not None
              and np.isfinite(r["holdout_level_skill"])]
    if not scored:
        print("   selection bias: no candidate scored on both partitions")
        return

    winner = max(scored, key=lambda r: r["level_skill"])
    best_on_test = max(scored, key=lambda r: r["holdout_level_skill"])
    sel, held = winner["level_skill"], winner["holdout_level_skill"]

    # The drop is TWO things and reporting it as one overstates selection
    # bias several-fold. The held-out window is a different, usually harder
    # stretch of record for every candidate; only the remainder is the
    # winner's curse. Measured on this bench, the winner's +0.198 drop is
    # +0.166 window and +0.032 selection -- so attributing all of it to
    # selection would have been wrong by a factor of six.
    #
    # Candidates clipped at zero skill never drop, so they drag the median
    # toward zero and make the window look easier than it is. The reference
    # drop is taken over candidates that actually scored.
    all_sel = np.array([r["level_skill"] for r in scored], dtype="float64")
    all_hold = np.array([r["holdout_level_skill"] for r in scored], dtype="float64")
    drops = all_sel - all_hold
    scoring = all_sel > 0
    window_drop = float(np.median(drops[scoring] if scoring.sum() >= 10 else drops))

    print(f"   selection bias ({label}, level_skill, {len(scored)} candidates)")
    print(f"     winner (chosen on select) : {winner['model_id']}")
    print(f"       select {sel:.4f}  ->  holdout {held:.4f}   "
          f"total drop {sel - held:+.4f}")
    print(f"         window difficulty (median over scoring candidates) "
          f"{window_drop:+.4f}")
    print(f"         selection                                          "
          f"{(sel - held) - window_drop:+.4f}")
    print(f"     best possible on holdout  : {best_on_test['model_id']}")
    print(f"       holdout {best_on_test['holdout_level_skill']:.4f}   "
          f"cost of honest selection {best_on_test['holdout_level_skill'] - held:+.4f}")
    if winner["model_id"] == best_on_test["model_id"]:
        print("     -- select chose the model that is also best on holdout")


#: Optional project manifest. When present it supplies the axes, the metric
#: list and every label the page shows, so nothing about one reservoir is
#: compiled into the framework. Absent, the module defaults apply and the
#: behaviour is exactly what it was -- which is what lets this land
#: incrementally rather than as a flag day.
MANIFEST_PATH = (Path(__file__).resolve().parents[1]
                 / "framework" / "examples" / "guntersville.yaml")


def _load_manifest():
    if not MANIFEST_PATH.exists():
        return None
    try:
        sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
        from rashomon import manifest as _mf
        man = _mf.load(MANIFEST_PATH)
        tx.configure(man)
        print(f"manifest: {man.name} -- axes {list(man.axis_names)}, "
              f"{len(man.metrics)} metrics", flush=True)
        return man
    except Exception as exc:                                  # noqa: BLE001
        # A manifest that cannot be read must not silently become different
        # defaults; say so and stop, rather than exporting a bench that is not
        # the one that was asked for.
        raise SystemExit(f"manifest {MANIFEST_PATH} failed to load: {exc}")


def main() -> None:
    t0 = time.time()
    man = _load_manifest()
    # target_join="left" keeps hours where the predictors exist but the gage
    # does not. add_ma_columns now rolls over a fixed DURATION rather than a
    # fixed row count, so a window never averages across one of those holes.
    raw = gdata.preprocess_extended(target_join="left")
    inventory = av.bfn_inventory()

    payload = {
        "generated": pd.Timestamp.utcnow().strftime("%Y-%m-%d %H:%M UTC"),
        "target": man.target if man else cfg.TARGET,
        # Everything the page prints about WHAT is being modelled comes from
        # here. The dashboard used to carry "Guntersville Taildeck · TVA /
        # Browns Ferry Nuclear" in its markup, which made a general tool look
        # like one reservoir's.
        "project": {
            "name": man.name if man else "",
            "title": man.title if man else "",
            "description": (man.raw.get("project", {}).get("description", "")
                            if man else ""),
            "units": man.units if man else "",
        },
        "axes": [
            {"name": a.name, "label": a.label, "weight": a.weight,
             "description": a.description}
            for a in (man.axes if man else ())
        ],
        "acceptance_mse": (man.evaluation.get("acceptance", cfg.MSE_ACCEPTANCE)
                           if man else cfg.MSE_ACCEPTANCE),
        # The bar a candidate must clear to be ranked at all. This page
        # computes its own eligibility on every slider move, so the floor has
        # to travel with the payload rather than be applied to it; absent, the
        # page assumes 0.0, and a bench that states it is a bench that can be
        # read without knowing which version wrote it.
        "accuracy_floor": ((man.evaluation or {}).get("accuracy_floor", 0.0)
                           if man else 0.0),
        "windows": {
            "train_end": SELECT_START.strftime("%Y-%m-%d"),
            "select_start": SELECT_START.strftime("%Y-%m-%d"),
            "select_end": TEST_START.strftime("%Y-%m-%d"),
            "test_start": TEST_START.strftime("%Y-%m-%d"),
            "test_end": TEST_END.strftime("%Y-%m-%d"),
            "common_rows": True,
            # Ranking happens on select; test is read once, afterwards.
            "ranked_on": "select",
            "reported_on": "test",
            "test_end_reason": (man.windows.test_end_reason if man else ""),
            "exclusions": [
                {"from": e.start, "to": e.end, "reason": e.reason}
                for e in (man.exclusions if man else ())
            ],
        },
        "metrics": [
            {"name": m.name, "axis": m.axis, "higher_is_better": m.higher_is_better,
             "native": m.native_unit_interval, "probabilistic_only": m.probabilistic_only,
             "description": m.description}
            for m in tx.METRICS
        ],
        "provenance": __import__("rashomon.provenance", fromlist=["x"]).stamp(seed=0),
        "uses": {},
    }

    # SIMULATION only. This script used to emit a FORECAST block too, and it
    # was the same trap script 13 already had to be cleaned of: data nothing
    # could use, sitting under a key something else owns.
    #
    # The forecast tab reads 19 fields this script cannot produce --
    # rmse_by_lead, coverage_by_lead, vs_leader, refit_every,
    # train_window_hours and the rest -- because they are rolling-origin
    # quantities that only the search in script 14 computes. What this script
    # put there was a single-fit, skill-shaped block wearing the forecast
    # label: not a cheap preview of the real thing, a different artifact with
    # the same name.
    #
    # The forecast half belongs to script 15. See the merge below for how it
    # survives a re-run of this one.
    for model_use in (tx.ModelUse.SIMULATION,):
        print(f"\n== {model_use.value} ==")
        rows, ceilings = build_candidates(raw, inventory, model_use)
        payload["uses"][model_use.value] = {
            "candidates": [{k: clean(v) for k, v in r.items()} for r in rows],
            "problems": ceilings,
        }
        print(f"   {len(rows)} candidates")
        report_selection_bias(rows, model_use.value)

    # One canonical location, which dashboard/build.py reads. Writing this
    # anywhere else is how the page and the export came apart before: the page
    # carried post-StandardScaler scores while outputs/dashboard_data.json was
    # still holding the pre-fix ones, and nothing flagged it.
    out = Path(__file__).resolve().parents[1] / "dashboard" / "data" / "bench.json"
    out.parent.mkdir(parents=True, exist_ok=True)

    # bench.json has FOUR writers and this one runs first. Writing the whole
    # file -- which is what it did until now -- silently reverted every later
    # script's work: script 15's forecast candidates, its forecast_provenance
    # and forecast_windows, and script 16's leader and distinguishability_top_n
    # nested inside them. Nothing failed. The page still rendered, with a
    # forecast half quietly rolled back to an older sweep.
    #
    # That cost three separate repair sessions before it was named, because the
    # damage is invisible where it happens: the script that overwrites the data
    # is not the script that reports it.
    #
    # So: merge. Keys this script owns are replaced, every other key present is
    # carried forward untouched. Ownership is declared rather than inferred,
    # because inferring it from shape is how this started.
    OWNED = {"generated", "target", "project", "axes", "acceptance_mse",
             "accuracy_floor", "windows", "metrics", "provenance"}
    merged = {}
    if out.exists():
        try:
            merged = json.loads(out.read_text(encoding="utf8"))
        except (OSError, json.JSONDecodeError) as e:
            print(f"   existing bench.json unreadable ({e}); writing a fresh one")
            merged = {}

    carried = sorted(set(merged) - OWNED - {"uses"})
    for k in OWNED:
        merged[k] = payload[k]
    merged.setdefault("uses", {})
    merged["uses"]["simulation"] = payload["uses"]["simulation"]

    fc = merged.get("uses", {}).get("forecast", {}).get("candidates")
    if fc:
        print(f"   kept the forecast half as script 15 left it "
              f"({len(fc)} candidates)")
        if carried:
            print(f"   carried forward: {', '.join(carried)}")
    else:
        print("   no forecast half present -- run 14_forecast_search.py then "
              "15_export_forecast_bench.py to build it")
    payload = merged

    out.write_text(json.dumps(payload, indent=1, ensure_ascii=False),
                   encoding="utf8")
    print(f"\nwrote {out}  ({out.stat().st_size / 1024:.0f} KB) "
          f"in {time.time() - t0:.0f}s")
    print("   rebuild the page with:  python dashboard/build.py")


if __name__ == "__main__":
    main()
