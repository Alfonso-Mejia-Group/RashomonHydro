# Worked examples

Three projects, one framework. Run any of them:

```
python -m rashomon.cli framework/examples/building/building.yaml
python -m rashomon.cli framework/examples/guntersville.yaml

python framework/examples/appliances/fetch_data.py        # 11.4 MB, once
python -m rashomon.cli framework/examples/appliances/appliances.yaml
```

Check they all still hold together, in seconds and without fitting anything:

```
python framework/verify_examples.py
```

No command above names a domain. The runner -- `src/rashomon/cli.py`, which
is what every command above invokes -- imports no example: it reads a
manifest, resolves whatever adapter, metrics and reference that manifest
names, and ranks what comes back.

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
| reference | hour-of-year climatology | weekday-hour mean | weekday-hour mean (*same algorithm*) |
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
synthetic for three reasons: it ships (real building metering rarely may),
it is cheap enough to re-run, and nothing else can give a known ground truth.

"Cheap" is relative: the full building example took **1 h 57 min** measured
end to end on an ordinary laptop, not the "under a minute" this line claimed
for most of the project's life. The minute was the manifest CHECK
(`verify_examples.py`), which fits nothing; somebody read it as the example.
A reader who budgets a minute and meets two hours stops trusting the page,
so the number is now the measured one.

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

Held-out window April 20 to May 27, with the manifest's moving averages
applied and its embargo enforced. The headline is a negative result and is
reported as one.

> **Re-measured 2026-12-17**, on the run that followed the ranking fix.
> The figures below are from that run and no longer carry a pending notice.
>
> Two things are worth saying before the tables. The held-out RMSEs barely
> moved — the reference is 89.6 Wh in both the old numbers and the new —
> because the ranking fix changed which window the RANKING reads, not what
> the held-out window scores. The axis scores moved a great deal, because
> the metric repairs (H1, H2, H4, H5) and the eligibility rule landed
> between the two runs.
>
> The run also produced a result the earlier text could not: at the
> manifest's declared acceptance of 4,900 Wh², the best candidate reaches
> **9,172 Wh², 1.87× the requirement**, so the appliances example now has
> an **empty Rashomon set**. Every candidate below is ranked; none is
> endorsed.

| | RMSE on the held-out window |
|---|---|
| weekday-hour reference | **89.6 Wh** |
| Ridge, 24 raw sensors (`indoor_weather`) | 96.1 Wh — skill **−0.151** |
| RandomForest, 24 raw sensors | 168.7 Wh — skill **−2.550** |

The trivial predictors are checked separately and reported as a skill floor:
neither a constant train mean nor persistence beats the reference, which is
what makes it usable as one.

**Almost nothing beats a weekly average.** Smoothing helps a little —
**21 of 132 candidates** clear the reference on the selection window at all,
every one of them on a 1-hour-averaged sensor set, and the best reaches
skill **+0.045** — and that is the honest size of the effect. A
leaderboard ranking these models against *each other* would have crowned
RandomForest while it was three times worse than doing nearly nothing, which
is the case for scoring against a reference rather than a peer group.

### The decoys are declined, three times over

`rv1` and `rv2` are the dataset's own planted random columns. Each pair below
is the same feature set with and without them:

Each figure is the mean over the eleven learners fitted on that set.

| | accuracy | sensor_burden | overall |
|---|---|---|---|
| `indoor_weather` | 0.034 | 0.083 | 0.000 |
| `indoor_decoys` | 0.033 | 0.000 | 0.000 |
| `indoor_weather+ma24r` | 0.026 | 0.083 | 0.000 |
| `indoor_decoys+ma24r` | 0.031 | 0.000 | 0.000 |
| `indoor_weather+ma1r` | 0.038 | 0.083 | **0.208** |
| `indoor_decoys+ma1r` | 0.040 | 0.000 | 0.182 |

**Sensor burden falls every time** — 0.083 to 0.000, in all three pairs.
Overall falls where it can be seen at all, 0.208 to 0.182; on the other two
pairs both members score 0.000 because neither clears the skill floor, so
the comparison has nothing to separate.

Accuracy moves by at most 0.005 and **not always in the same direction** —
twice the decoy set scores marginally higher. That is the honest reading:
on accuracy alone two random columns are indistinguishable from noise in
either direction, which is precisely why the decision cannot rest on the
accuracy axis. It is the burden axis that declines them, every time.

### The most accurate candidate is not selected

`Ridge - indoor_decoys+ma1r` has the best accuracy score among the eligible
candidates at 0.016 and ranks **nineteenth of twenty-one**. The winner,
`Lasso - indoor_only+ma1r`, scores 0.010 on accuracy and wins on 36 inputs
instead of 52. Whether that trade is right
depends on what the building operator is optimising — which is the point.
The weights are an input, not a detail.

## Transformations and the embargo

`cli.py` applies each manifest's `moving_average_hours` and
`alignment`, expanding every feature set into one variant per combination
and keeping the untransformed original, because "no smoothing" is a real
candidate.

It applies the embargo at the same time, because the two are one decision. A
moving average is a window; a window near a split boundary reaches across
it; the embargo is the width of that reach. `framework/test_embargo.py`
measures it rather than asserting it — a step function goes through the
transform and any pre-boundary row that comes out non-zero has demonstrably
seen across the boundary:

```
centre ma=72    leak reaches back  36 h    embargo 36 h    0 h remain after
centre ma=336   leak reaches back 168 h    embargo 168 h   0 h remain after
right  ma=72    causal, no leak at all
```

Right-aligned windows are causal and need no embargo; interpolation is
bidirectional and adds its gap limit to every case regardless of alignment.

```
python framework/test_embargo.py
```

## Writing your own

1. **An adapter.** A class with `load()`, `feature_groups()` and `describe()`.
   See `src/rashomon/protocols.py` for the contract and
   `building/sources.py` for one that imports nothing from the framework —
   which is the check on whether the protocol is really self-contained.
2. **A manifest.** Copy either YAML. It is validated against
   `src/rashomon/manifest.schema.json` on load, and every fault is reported at
   once rather than one per run.
3. **Metrics.** Start with the builtins; `src/rashomon/registry.py` lists them.
   For anything the framework could not have anticipated — a demand charge
   window, a regulatory threshold — write a function and name it by import
   path, as `building.yaml` does for `peak_window_skill`. No packaging, no
   entry point, no installation step.

## What `cli.py` does not do

It is the core loop: fit one model per (feature set, family), **rank on the
selection window**, and report the held-out window as a verdict on that
choice.

It **does** run the bootstrap, the forecast half (for any adapter offering
`forecast_frame`), and the dashboard export (`--export`). It does **not** run
the hyperparameter search, which is still wired to the reservoir example.

This section used to claim the bootstrap, the forecast half and the export
were all reservoir-only, and that ranking happened on the held-out window.
All four claims were true once. None of them survived the code that followed
them, and nothing reread the paragraph.

That remaining boundary is drawn where it is on purpose. The core loop is the
part that has to be general for the framework's claim to mean anything, so it
is the part that is general first. The rest is work, not doubt.
