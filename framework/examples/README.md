# Worked examples

Three projects, one framework. Run any of them:

```
python framework/run_manifest.py framework/examples/building/building.yaml
python framework/run_manifest.py framework/examples/guntersville.yaml

python framework/examples/appliances/fetch_data.py        # 11.4 MB, once
python framework/run_manifest.py framework/examples/appliances/appliances.yaml
```

Check they all still hold together, in seconds and without fitting anything:

```
python framework/verify_examples.py
```

No command above names a domain. `run_manifest.py` imports no example: it
reads a manifest, resolves whatever adapter, metrics and reference that
manifest names, and ranks what comes back.

## Why there are two

The framework claims to be general. A manifest schema, three protocols and a
plugin registry are claims. A repository that only ever runs on one reservoir
is not evidence for them, and a reader is right to be unmoved.

So the other two examples differ in every way the framework says it does not
care about:

| | `guntersville.yaml` | `building/building.yaml` | `appliances/appliances.yaml` |
|---|---|---|---|
| domain | reservoir water temperature | building demand | appliance energy use |
| units | °C | kW | Wh |
| timezone | `America/Chicago` | `America/New_York` | `Europe/Brussels` |
| step | hourly | hourly | **10 minutes** |
| **axis names** | accuracy / maintainability / interpretability | accuracy / **operating_cost** / **auditability** | accuracy / **sensor_burden** / **explainability** |
| axis weights | .333 / .333 / .333 | .40 / .35 / .25 | .40 / .35 / .25 |
| reference | hour-of-year climatology | same hour, last week | weekday-hour profile |
| a metric | all builtin | one by **import path** | all builtin |
| adapter | wraps existing loaders | protocol only | protocol only |
| data | real, 4 years, ours | synthetic, generated | **real, public, someone else's** |

The axis names matter most. Three examples, three different vocabularies: if
the axes were hardcoded anywhere, two of these manifests could not load. The
vocabulary a user brings is usually the first thing a framework takes away
from them. Three slots is structural; the words are the user's.

## What each example is for

**Guntersville** is the one that meets a real record: a gage that drifts
−2.2 °C and stops being usable, a three-month outage, hours where every
predictor is present and the target is not. It is the evidence that the
approach survives contact with data nobody designed.

**Building** is the one where the answer is known. The generating process is
written out in `building/sources.py`, so there is a fact of the matter about
which inputs are real, which are decoys, and which sensor changes meaning
partway through. That lets the example be checked rather than admired. It is
synthetic for three reasons: it ships (real building metering rarely may), it
runs in under a minute, and nothing else can give a known ground truth.

**Appliances** is the one a sceptic can reproduce without asking us for
anything. It is someone else's data, under CC BY 4.0, shaped by someone
else's choices — and it carries decoys its own authors planted. The dataset
page states two random variables were added "for testing the regression
models and to filter out non predictive attributes". The synthetic example
had to invent such channels so `dependency_surface` had something real to
penalise; here they come with the data, in a citable source.

Two things about it the documentation does not say, found by looking: `rv1`
and `rv2` are **identical in every row**, so the file carries one random
column duplicated rather than two independent ones; and the record has **no
missing values at all**, so this example does not exercise gap handling or
the embargo. Guntersville does that.

None of the three covers for the others.

## What the appliances example actually shows

Fitted on raw contemporaneous sensors, held-out window April 20 to May 27:

| | RMSE |
|---|---|
| weekday-hour reference | **89.6 Wh** |
| train mean (a dumber baseline) | 90.1 Wh |
| Ridge, 24 sensors | 96.1 Wh — skill **−0.149** |
| RandomForest, 24 sensors | 169.2 Wh — skill **−2.564** |

**Nothing beats a weekly average.** Every `level_skill` clips to zero, and
RandomForest is nearly three times worse than doing almost nothing. A
leaderboard ranking these models against *each other* would have put
`RandomForest - indoor_weather` on top and said nothing about that — which
is the case for scoring against a reference rather than a peer group.

Part of this is a real limitation and is named as such: `run_manifest.py`
**does not apply the manifest's `transformations`**, so there are no lagged
or smoothed inputs. The published work on this dataset uses them. See the
runner's docstring for why they are left undone rather than approximated —
briefly, moving averages are what size the embargo, and adding them without
it would buy better numbers by breaking the discipline.

The decoys still land. Adding `rv1` and `rv2` to the 24-sensor set:

| | accuracy | sensor_burden | overall |
|---|---|---|---|
| `RandomForest - indoor_weather` | 0.273 | 0.367 | **0.362** |
| `RandomForest - indoor_decoys` | 0.266 | 0.333 | 0.347 |

Two columns of documented noise: accuracy unchanged, burden down, overall
down. The framework declines them, which is the whole job.

## The result the building example is built to produce

Averaged over model families, on the held-out window:

| feature set | level_skill | peak_skill | drift | sensors | **overall** |
|---|---|---|---|---|---|
| `with_badge` | **0.318** | **0.592** | 0.379 | 5 | 0.440 |
| `weather_schedule` | 0.315 | 0.581 | 0.512 | 4 | 0.493 |
| `weather_only` | 0.127 | 0.153 | **0.900** | **3** | **0.498** |

`badge_count` is a door-badge reader that tracks occupancy closely until the
building switches to phone entry partway through the held-out window, after
which it reads about a fifth of its former value while occupancy is unchanged.
A model given it is even on accuracy with one that is not, and loses a third
of its drift score: accurate, and a liability to operate. That is the case
goal-directed selection exists for, and no accuracy leaderboard shows it.

The last row is the sharper one. `weather_only` is far the worst on accuracy
and wins overall, because three sensors and a drift score of 0.9 outweigh the
gap under these weights. Whether that is *right* depends on what the operator
is optimising — which is the point. The weights are an input, not a detail.

## Writing your own

1. **An adapter.** A class with `load()`, `feature_groups()` and `describe()`.
   See `framework/protocols.py` for the contract and
   `building/sources.py` for one that imports nothing from the framework —
   which is the check on whether the protocol is really self-contained.
2. **A manifest.** Copy either YAML. It is validated against
   `framework/manifest.schema.json` on load, and every fault is reported at
   once rather than one per run.
3. **Metrics.** Start with the builtins; `framework/registry.py` lists them.
   For anything the framework could not have anticipated — a demand charge
   window, a regulatory threshold — write a function and name it by import
   path, as `building.yaml` does for `peak_window_skill`. No packaging, no
   entry point, no installation step.

## What `run_manifest.py` does not do

It is the core loop: fit one model per (feature set, family), score on the
held-out window, rank. It does **not** run the hyperparameter search, the
bootstrap, the forecast half, or the dashboard export — those remain wired to
the reservoir example.

That boundary is drawn where it is on purpose. The core loop is the part that
has to be general for the framework's claim to mean anything, so it is the
part that is general first. The rest is work, not doubt.
