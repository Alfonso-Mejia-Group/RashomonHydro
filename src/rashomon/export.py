"""Turn a ranked run into the payload the dashboard reads.

The dashboard was built for one project and read a file that one script
wrote. That made it a Guntersville viewer with a generic-looking interface.
This writes the same file from any manifest, so the dashboard becomes what it
always looked like it was.

The schema is dashboard/data/bench.json, and it is a contract rather than a
dump: the page renders from these keys and nothing else, so a missing one is
a blank panel rather than an error. Every field the page reads is written
here, with a stated default where a manifest-driven run has nothing to say --
an explicit empty is debuggable, an absent key is not.

Ranked versus reported
----------------------
Candidates carry each metric twice: `level_skill` from the SELECT window,
which the ranking uses, and `holdout_level_skill` from the held-out window,
which is reported and never ranked on. The prefix is the whole safeguard.
Picking the best of N on a window and then quoting that window's score is
selection bias however honest each number is on its own, and a column name
that cannot be confused is cheaper than remembering not to confuse them.
"""
from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import pandas as pd

#: Feature-set labels gain a suffix when a transformation is applied, e.g.
#: "weather_schedule+ma24r". The dashboard shows window and alignment as
#: separate facets, so they are parsed back out rather than left in the name.
_MA_SUFFIX = re.compile(r"\+ma(\d+)([rc])$")

_ALIGN = {"r": "right", "c": "center"}


def _split_label(label: str) -> tuple[str, int, str]:
    """'weather_schedule+ma24r' -> ('weather_schedule', 24, 'right')."""
    m = _MA_SUFFIX.search(label)
    if not m:
        return label, 0, "none"
    return label[: m.start()], int(m.group(1)), _ALIGN.get(m.group(2), m.group(2))


def candidate_rows(ranked: pd.DataFrame, groups: dict[str, list[str]]) -> list[dict]:
    """The ranked frame as the dashboard's candidate records."""
    # How much of each axis was actually measured for this candidate,
    # carried so the page can qualify a score rather than present a
    # partially-measured axis as though it were whole.
    def clean(v: Any) -> Any:
        if isinstance(v, (pd.Timestamp,)):
            return str(v)
        if v is None:
            return None
        try:
            f = float(v)
        except (TypeError, ValueError):
            return v
        if f != f or f in (float("inf"), float("-inf")):   # NaN / inf
            return None
        return v.item() if hasattr(v, "item") else v

    out = []
    for _, r in ranked.iterrows():
        d = {k: clean(v) for k, v in r.items()}
        label = str(d.get("feature_set", ""))
        base, ma, align = _split_label(label)
        cols = groups.get(label, [])
        d.update({
            "feature_set": base,
            "ma": ma,
            "align": align,
            "inputs": list(cols),
            "n_features": int(d.get("n_features") or len(cols)),
            # Fields the page reads that a manifest-driven run has no value
            # for. Written explicitly: the page treats a missing key and an
            # empty one differently, and only one of them is debuggable.
            "hyperparam": d.get("hyperparam", ""),
            "tags": d.get("tags", []),
            "note": d.get("note", ""),
            "engineered": bool(ma),
            "in_shortlist": False,
            "ceiling_key": base,
            "inputs_available": True,
        })
        out.append(d)
    return out



def axis_coverage(man, taxonomy, ranked: pd.DataFrame) -> dict:
    """Which declared metrics a use could actually measure, per axis.

    An axis nothing can score does not fail the ranking: the scorer drops it
    and renormalises the remaining weights. That is reasonable arithmetic and
    a terrible silence -- the manifest says 25% and the ranking gives 0%,
    then prints a confident overall number under a corner still labelled 25%.

    Carried in the payload so the page can say it where the ranking is READ.
    A warning in the console that produced a number reaches whoever ran the
    job, which is rarely whoever has to act on it.
    """
    out = {}
    for axis in man.axis_names:
        declared = [m.name for m in man.metrics_for_axis(axis)]
        measured = [n for n in declared
                    if n in ranked.columns and ranked[n].notna().any()]
        out[axis] = {
            "declared": declared,
            "measured": measured,
            "missing": [n for n in declared if n not in measured],
            "weight": float(man.default_weights.get(axis, 0.0)),
            # The flag the page keys off: this axis contributes nothing here,
            # whatever its corner says.
            "inert": not measured,
        }
    return out


def _reference_label(man, spec: str) -> str:
    """A readable name for a reference plugin, for the page's footnote."""
    if not spec:
        return "a reference baseline"
    name = spec.split(":")[-1].replace("builtin:", "")
    pretty = {
        "hour_of_year_climatology": "an hour-of-year climatology",
        "persistence": "persistence (the last value before the forecast)",
        "climatology_baseline": "an hour-of-year climatology",
        "persistence_baseline": "persistence (the last value before the forecast)",
    }.get(name)
    if pretty:
        return pretty
    # A project's own reference: use its name rather than guess at its
    # meaning. Saying the wrong thing confidently is what this replaces.
    return name.replace("_", " ")

def build_payload(man, ranked: pd.DataFrame, groups: dict[str, list[str]],
                  taxonomy, describe: dict | None = None,
                  extra_uses: dict | None = None,
                  skill_floor: dict | None = None,
                  acceptance_report: dict | None = None) -> dict:
    """The whole bench.json, from a manifest and one ranked run."""
    windows = {
        "train_end": man.windows.train_end,
        "select_start": man.windows.train_end,
        "select_end": man.windows.select_end,
        "test_start": man.windows.select_end,
        "test_end": man.windows.test_end,
        "common_rows": bool((man.evaluation or {}).get("common_rows", True)),
        # Stated on the page so a reader does not have to infer it, because
        # inferring it wrongly is the single most consequential misreading
        # available: these are not the same window and the scores differ.
        "ranked_on": "select",
        "reported_on": "test",
        "test_end_reason": man.windows.test_end_reason,
        "exclusions": [
            {"from": e.start, "to": e.end, "reason": e.reason}
            for e in man.exclusions
        ],
    }

    from . import provenance as pv
    payload = {
        "generated": pd.Timestamp.utcnow().strftime("%Y-%m-%d %H:%M UTC"),
        "target": man.target,
        "project": {
            "name": man.name,
            "title": man.title,
            "description": (man.raw.get("project", {}) or {}).get("description", ""),
            "units": man.units,
        },
        "axes": [
            {"name": a.name, "label": a.label, "weight": a.weight,
             "description": a.description}
            for a in man.axes
        ],
        "acceptance_mse": (man.evaluation or {}).get("acceptance"),
        # What the threshold above actually DID, not just what it says.
        #
        # The page printed "acceptance 4900 MSE" in its header beside a table
        # of 132 candidates, every one of which missed it, because the number
        # travelled and the verdict did not. It now travels: `empty` true is
        # the page's instruction to say so above the table.
        #
        # The page re-ranks live, so -- exactly as with `accuracy_floor` --
        # the gate has to be reapplicable client-side rather than only
        # reported. `select_mse` rides on each candidate for that.
        "acceptance": acceptance_report or {},
        # The page re-ranks live as the sliders move, so it computes its own
        # eligibility and cannot read the one the exporter decided. The floor
        # therefore has to travel WITH the payload rather than only be applied
        # to it, or the gate exists in Python and nowhere a reader can see.
        "accuracy_floor": (man.evaluation or {}).get("accuracy_floor", 0.0),
        "windows": windows,
        "metrics": [
            # `weight` rides along for the same reason `accuracy_floor` and
            # `acceptance` do: the page recomputes the ranking on every
            # slider move, so a weight applied only in Python is undone by
            # the first drag. Without it the page seeded every metric at 1.0
            # and silently disagreed with the exporter it was rendering.
            {"name": m.name, "axis": m.axis, "weight": float(m.weight),
             "higher_is_better": m.higher_is_better,
             "native": m.native_unit_interval,
             "probabilistic_only": m.probabilistic_only,
             "description": m.description}
            for m in taxonomy.METRICS
        ],
        # What the skill scores are measured AGAINST, in words.
        #
        # The page used to assert "an hour-of-year climatology" in fixed
        # text. That is this project's choice; the building example scores
        # against the same hour last week and the appliances one against a
        # weekday-hour profile, so on two dashboards out of three the page
        # stated something false about every number on it. A reference is a
        # modelling decision with consequences for every score downstream,
        # which makes it the last thing that should be hardcoded.
        "reference_label": {
            "simulation": _reference_label(man, (man.reference or {}).get("plugin", "")),
            **({"forecast": _reference_label(
                man, man.forecast.reference
                or (man.reference or {}).get("plugin", ""))}
               if man.forecast else {}),
        },
        # What a trivial predictor scores against this bench's reference.
        # Carried so the page can calibrate every accuracy number it shows:
        # a skill score's zero is wherever the reference sits, and that is
        # not always zero.
        "skill_floor": skill_floor or {},
        "provenance": pv.stamp(seed=0),
        "uses": {
            "simulation": {
                "candidates": candidate_rows(ranked, groups),
                "problems": {},
                "coverage": axis_coverage(man, taxonomy, ranked),
            }
        },
    }
    # Further uses -- today that means the forecast half. Each is ranked on
    # its own terms before it arrives here, because a simulation score and a
    # forecast score are not the same quantity and one leaderboard across
    # both would invite exactly that reading.
    for use, frame in (extra_uses or {}).items():
        payload["uses"][use] = {
            "candidates": candidate_rows(frame, groups),
            "problems": {},
            "coverage": axis_coverage(man, taxonomy, frame),
        }

    if describe:
        payload["source"] = describe
    return payload


def write(path: str | Path, payload: dict) -> Path:
    """Write the payload, creating the directory if need be."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(payload, indent=1, ensure_ascii=False),
                 encoding="utf8")
    return p


# --------------------------------------------------------------------------- #
# Prediction traces
# --------------------------------------------------------------------------- #

#: Target points per window. The page draws a line a few hundred pixels wide,
#: so a point per pixel is already generous and a point per sample is mostly
#: payload. Guntersville's own export decimates to 3-hourly for the same
#: reason.
MAX_POINTS = 2200


def _decimate(n: int) -> int:
    """Stride that keeps a window under MAX_POINTS."""
    return max(1, int(n // MAX_POINTS) + (1 if n % MAX_POINTS else 0))


def build_series(man, ranked, traces: dict, frames_meta: dict,
                 top: int = 24) -> dict:
    """The predicted-vs-observed payload, for the top `top` candidates.

    `traces` maps a candidate's model_id to its predictions and the rows they
    were made on; `frames_meta` maps a feature-set label to the observed
    series for each window.

    Only the top candidates get traces, and that is a size decision rather
    than a judgement: every candidate's numbers are already in the bench
    payload, and nobody reads forty overlapping lines. The dashboard shows a
    handful at a time in any case.

    Keyed by the candidate's POSITION in the bench payload, because that is
    what the page uses to join a row to its trace.
    """
    out_frames: dict = {}
    out_series: dict = {}

    order = list(ranked.index)[:top]
    for pos, idx in enumerate(ranked.index):
        if idx not in order:
            continue
        row = ranked.loc[idx]
        mid = str(row.get("model_id", ""))
        tr = traces.get(mid)
        if not tr:
            continue
        label = str(row.get("feature_set_label") or row.get("feature_set", ""))
        meta = frames_meta.get(label)
        if not meta:
            continue

        if label not in out_frames:
            base, ma, align = _split_label(label)
            fr = {"ma": ma, "align": align,
                  "step_hours": meta.get("step_hours", 1)}
            for win in ("select", "holdout"):
                w = meta.get(win)
                if not w:
                    continue
                fr[win] = {"t": w["t"], "obs": w["obs"]}
            out_frames[label] = fr

        entry = {
            "frame": label,
            "model_id": mid,
            "family": str(row.get("family", "")),
            "feature_set": _split_label(label)[0],
            "hyperparam": str(row.get("hyperparam", "")),
            "n_features": int(row.get("n_features") or 0),
        }
        for win in ("select", "holdout"):
            if win in tr:
                entry[win] = tr[win]
        out_series[str(pos)] = entry

    return {
        "generated": pd.Timestamp.utcnow().strftime("%Y-%m-%d %H:%M UTC"),
        "target": man.target,
        "units": man.units,
        "note": (f"Predictions for the top {len(out_series)} candidates, "
                 f"decimated for the page. Every candidate's scores are in "
                 f"the bench payload; only the leaders carry a drawn line."),
        "frames": out_frames,
        "series": {"simulation": out_series},
    }


def decimated(times, values, stride: int):
    """(t as hours since the epoch, rounded values), every `stride`th row."""
    t = pd.DatetimeIndex(times)[::stride]
    hours = (t.view("int64") // 3_600_000_000_000).tolist()
    vals = [None if v is None or v != v else round(float(v), 3)
            for v in list(values)[::stride]]
    return hours, vals


#: Origins kept per window. The lead plot draws one issued trajectory at a
#: time with a stepper, so a handful spread across the window is what a
#: reader can actually move through; every origin would be megabytes nobody
#: pages past.
ORIGINS_PER_WINDOW = 6


def _pick(values: list, n: int) -> list:
    """`n` items spread evenly across `values`, ends included."""
    if len(values) <= n:
        return list(values)
    step = (len(values) - 1) / (n - 1)
    return [values[int(round(i * step))] for i in range(n)]


def build_forecast_series(man, ranked: pd.DataFrame, runs: dict,
                          select_end, top: int = 12) -> dict:
    """Issued trajectories for the lead plot, from the backtest rows.

    `runs` maps a candidate's model_id to the frame backtest returned: one
    row per (origin, lead) with `predicted` and `observed`. Those rows are
    already the thing the plot wants; they simply had nowhere to go, so the
    forecast view of a manifest-driven bench showed an empty panel telling
    the reader to run a script belonging to a different project.

    Origins are split at `select_end` into the window the ranking used and
    the held-out one, because the plot lets a reader switch between them --
    and seeing a forecast that looks fine on the ranked window and falls
    apart on the held-out one is most of the value of being able to look.
    """
    spec = man.forecast
    out_series = {}
    for pos, (_, row) in enumerate(ranked.iterrows()):
        if pos >= top:
            break
        mid = str(row.get("model_id", ""))
        res = runs.get(mid)
        if res is None or res.empty:
            continue
        entry = {"model_id": mid}
        for wname, mask in (
                ("select", res["origin"] < select_end),
                ("holdout", res["origin"] >= select_end)):
            part = res[mask]
            if part.empty:
                entry[wname] = []
                continue
            origins = sorted(pd.DatetimeIndex(part["origin"]).unique())
            blocks = []
            for o in _pick(origins, ORIGINS_PER_WINDOW):
                g = part[part["origin"] == o].sort_values("lead_hour")
                blocks.append({
                    "origin": pd.Timestamp(o).strftime("%Y-%m-%dT%H:%MZ"),
                    "lead": [int(v) for v in g["lead_hour"]],
                    "pred": [None if v != v else round(float(v), 3)
                             for v in g["predicted"]],
                    "obs": [None if v != v else round(float(v), 3)
                            for v in g["observed"]],
                })
            entry[wname] = blocks
        out_series[str(pos)] = entry

    return {
        "generated": pd.Timestamp.utcnow().strftime("%Y-%m-%d %H:%M UTC"),
        "horizon_hours": spec.horizon_hours,
        "windows": {
            "horizon_hours": spec.horizon_hours,
            "interim": False,
            "reason": man.windows.test_end_reason,
            "select_start": man.windows.train_end,
            "test_start": man.windows.select_end,
            "train_window_hours": spec.train_window_hours,
            "skipped_pairs": [],
        },
        "series": out_series,
    }
