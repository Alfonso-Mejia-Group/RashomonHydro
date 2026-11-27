# Worked examples

Two projects, one framework. Run either:

```
python framework/run_manifest.py framework/examples/building/building.yaml
python framework/run_manifest.py framework/examples/guntersville.yaml
```

Neither command names a domain. `run_manifest.py` imports no example: it reads
a manifest, resolves whatever adapter, metrics and reference that manifest
names, and ranks what comes back.

## Why there are two

The framework claims to be general. A manifest schema, three protocols and a
plugin registry are claims. A repository that only ever runs on one reservoir
is not evidence for them, and a reader is right to be unmoved.

So the second example is built to differ in every way the framework says it
does not care about:

| | `guntersville.yaml` | `building/building.yaml` |
|---|---|---|
| domain | reservoir water temperature | commercial building demand |
| units | °C | kW |
| timezone | `America/Chicago` | `America/New_York` |
| **axis names** | accuracy / maintainability / **interpretability** | accuracy / **operating_cost** / **auditability** |
| axis weights | 0.333 / 0.333 / 0.333 | 0.40 / 0.35 / 0.25 |
| reference | hour-of-year climatology | same hour, last week |
| a metric | all builtin | one resolved by **import path** |
| adapter | wraps existing loaders | written against the protocol alone |
| data | real, 4 years, 1 station | synthetic, 2 years, generated |

The axis names matter most. If the three axes were really hardcoded to
accuracy, maintainability and interpretability, the second manifest could not
load — and the vocabulary a user brings is usually the first thing a framework
takes away from them. Three slots is structural; the words are the user's.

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

Neither covers for the other. Synthetic data shows the machinery runs and the
selection behaves; it does not show the approach survives a messy record. Real
data shows the opposite. **A third example, on a real public dataset from
neither domain, would strengthen the paper further and is the obvious next
thing to add.**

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
