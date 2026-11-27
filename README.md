# rashomon-bench

Choosing a model when more than one is good enough.

Most model selection ranks candidates by error and takes the top of the
list. That works when error is the only thing you care about, and it quietly
fails when it is not — when the most accurate model depends on a sensor that
will be replaced next year, or cannot be explained to the person who has to
sign off on its output, or costs more to keep running than the accuracy is
worth.

This is a bench for the other case. It builds a **Rashomon set** — the
candidates that are all defensible on accuracy — and then scores them on
**three axes you define**, so the trade-off is a decision you make rather
than one the loss function makes for you.

```
pip install -e .
rashomon framework/examples/building/building.yaml
```

## The three axes are yours

The framework fixes that there are **three** axes. It does not fix what they
are called or what loads them. The three worked examples use three different
vocabularies:

| example | axis 1 | axis 2 | axis 3 |
|---|---|---|---|
| reservoir water temperature | accuracy | maintainability | interpretability |
| building electricity demand | accuracy | operating_cost | auditability |
| appliance energy use | accuracy | sensor_burden | explainability |

If the axes were hardcoded, two of those three manifests could not load.

Why three and not *n*: three is the largest number of competing concerns a
reader can hold in one picture — a simplex is readable, a 5-cube is not —
and the point of the exercise is a decision someone can defend, not a
weighted sum nobody can see inside.

## What a project supplies

A **manifest** (YAML, validated against a JSON schema on load, with every
fault reported at once rather than one per run) and an **adapter** (a class
with `load`, `feature_groups` and `describe`). That is the whole contract.

```yaml
target:   {column: kw, units: kW, timezone: America/New_York}
data:     {adapter: "my_package.sources:PlantSource"}
axes:
  accuracy:       {weight: 0.4}
  operating_cost: {weight: 0.35}
  auditability:   {weight: 0.25}
metrics:
  - {name: level_skill, axis: accuracy, plugin: builtin:skill_vs_reference}
  - {name: peak_window_skill, axis: accuracy,
     plugin: "my_package.metrics:peak_window_skill"}
```

Metrics and data sources resolve either by **import path**, needing no
packaging at all, or through **entry points** (`rashomon.metrics`,
`rashomon.models`, `rashomon.datasources`) for plugins meant to be shared.
The import-path route exists because making someone build and publish a
distribution before they can try their own metric is a barrier out of all
proportion to the task.

## What it will not let you do

A framework that bends to every request is not enforcing anything, and most
of what this one is for is enforcement:

- **Three axes.** Not two, not five.
- **The held-out window is read once.** Ranking happens on the selection
  partition; the test partition is reported from, never selected on.
- **The embargo is not optional.** Moving averages are windows, windows near
  a split boundary reach across it, and the embargo is the width of that
  reach — measured, not assumed. `framework/test_embargo.py` pushes a step
  function through the transform and counts the rows that saw across the
  boundary: 36 h at a 72-hour centred window, 168 h at 336, nothing left
  after the embargo.
- **Candidates are scored on the same rows.** Otherwise they are not being
  compared.

## Worked examples

Three, because "general" is a claim and one example is not evidence for it.
See [`framework/examples/`](framework/examples/) for all three and what each
is for.

- **reservoir water temperature** — real, messy, four years, one station: a
  gage that drifts −2.2 °C and stops being usable, a three-month outage,
  hours where every predictor is present and the target is not. This is the
  one that shows the approach survives data nobody designed.
- **building electricity demand** — synthetic, so the generating process is
  written down and there is a *correct answer* to check against. Built
  around a sensor that is accurate and a liability: it tracks occupancy
  until the building changes its entry system part-way through the held-out
  window.
- **appliance energy use** — real, public, CC BY 4.0, someone else's data
  and someone else's decoys. The UCI authors added two random columns on
  purpose, so the dependency-surface metric is tested against noise this
  project did not plant.

The third one produces a negative result and it is reported as one: nothing
beats a weekly average on that record. A leaderboard ranking those models
against each other would have crowned one that is three times worse than
doing almost nothing.

## Layout

```
src/rashomon/        the framework. Domain-free, and checked to be:
                     framework/test_layering.py fails if anything here
                     imports an example.
src/guntersville/    one worked example, named after its data
framework/examples/  manifests, adapters, and the other two examples
framework/*.py       verification scripts; see below
scripts/             the reservoir project's own pipeline
dashboard/           a single-file interactive build of a bench result
```

`src/guntersville/` keeps its name on purpose. It is the Guntersville
example, it reads Guntersville's gages, and calling it something neutral
would make the example dishonest about its own data. The *framework* is
`rashomon`; the example is allowed to be about somewhere.

## Checking it

```
python framework/verify_examples.py      # 3 examples, manifests + adapters + plugins
python framework/test_embargo.py         # the leak measurement
python framework/test_layering.py        # core imports no example
python framework/verify_equivalence.py   # manifest path == hardcoded path
```

All four run in seconds and fit no models.

## Status

Alpha, and honest about where the edges are. `rashomon.cli` runs the core
loop — fit per (feature set, family), score, rank. The hyperparameter
search, bootstrap, forecast half and dashboard export are still wired to the
reservoir example rather than driven from a manifest. The core loop is the
part that has to be general for the claim to mean anything, so it is the
part that is general first.

## Background

Rashomon sets, after Rudin: for many problems a large set of models performs
near-identically, and the choice among them is therefore free to be made on
something other than error. Semenova, Rudin and Parr (2022) on the Rashomon
ratio; Rudin (2019) on stopping explaining black boxes for high-stakes
decisions.

## Licence

MIT for the code. The examples' data is not ours and is not covered: see
each example's `describe()` for provenance and terms. The reservoir data in
particular is **not** redistributable as far as this repository is
concerned, which is why it is not committed.
