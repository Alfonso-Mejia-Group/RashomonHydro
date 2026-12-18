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

Two artefacts *do* name the reservoir's three, and both are reservoir-project
code rather than framework code: `src/rashomon/taxonomy_plot.py` draws the
simplex figure with `accuracy_score` / `maintainability_score` /
`interpretability_score` written into it, and `dashboard/tools/rank.js` emits
those three as its output columns for the Python-vs-JavaScript parity check.
Point either at the building or appliances manifest and it breaks. The
loader, the scoring, the ranking and the dashboard itself are generic; the
figure and the parity harness are not, and saying "never hard-coded" without
that sentence overclaimed by exactly two files.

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
  around a sensor that is accurate and a liability: a door badge counts the
  people a published schedule cannot see, then the building changes its
  entry system part-way through the **selection** window. It is the most
  accurate feature set on the window the ranking reads, its drift score
  falls by a quarter there, and its error doubles on the hold-out. The break
  sat in the held-out window until December 2026, where the ranking could
  not see it and the trap model won the bench built to reject it.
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

## Where the data lives

This repository holds **code**. It does not hold the records the code runs
on, and never has: the Guntersville gage series is someone else's data with
an unresolved redistribution question, the weather store is hundreds of
megabytes, and the thesis archive is several gigabytes. All of it is
gitignored.

If your data sits inside the checkout -- a fresh clone, CI, anyone
reproducing the paper -- **you need to do nothing**. Paths resolve relative
to the repository root, as they always did.

If code and data live in separate folders, point one variable at the folder
holding `Thesis/`, `GuntersvillePrediction/`, `data/` and `outputs/`:

```powershell
$env:RASHOMON_DATA_ROOT = "C:\path\to\your\data\folder"
```

To set it permanently for your account:

```powershell
[Environment]::SetEnvironmentVariable("RASHOMON_DATA_ROOT", "C:\path\to\your\data\folder", "User")
```

The variable is read in exactly one place, `rashomon.paths`. When data is
missing, the error names the variable and the folder it actually searched,
so a wrong value reads as a wrong value rather than as absent data.

The two `GFS_*` variables still override it where they are set; they predate
this and name a single directory each, which is finer-grained than a root.

## The dashboard

The bench ships an interactive page: the Rashomon set on a simplex, weight
sliders that re-rank live, predicted against observed, and the candidate
table. It is **one self-contained HTML file** — fonts embedded, no network,
no server — so it can be committed, emailed, or published on GitHub Pages.

It builds from any manifest, not just this project's:

```
python -m rashomon.cli framework/examples/building/building.yaml \
       --export dashboard/data/building.json
python dashboard/build.py --data dashboard/data/building.json \
       --out dashboard/dist/building.html
```

`--export` writes two files: the bench payload, and `<name>.series.json`
carrying observed-and-predicted for the leading candidates. The page reads
the axis names, units, windows and descriptions from the payload, so a
project's own vocabulary reaches the chart — the simplex corners read
SENSOR BURDEN and EXPLAINABILITY for the appliances example, because that
is what its manifest calls them.

Charts export as vector SVG, with fonts embedded and text left as text, for
figures that go in a paper.

## Has it been audited?

Yes, twice: adversarially from inside, and then by an outside reviewer who
ran every script on a synthetic stand-in for the record. Both sets of
findings are written down, in [docs/AUDIT.md](docs/AUDIT.md) and
[docs/PORTING_NOTES.md](docs/PORTING_NOTES.md), along with what remains
open.

The internal audit found no leak from the data into a model, and said so
too broadly: its probes could not see a pipeline reading the held-out block
to CHOOSE, which is what the review found twice. Shuffling the target
leaves that leak exactly where it was, because it is not in the data -- it
is in which number the code ranked on. Both are fixed, and `test_leakage.py`
now asks the question directly: run the same search against two different
hold-out blocks and require everything that decides to come out identical.

Two thirds of the compared candidates on the reference bench are
**statistically indistinguishable** from the leader once autocorrelation is
accounted for: 28 of 42, with an effective sample size between 8 and 35
drawn from 1,500 paired hours. That is the project's own premise, measured.

The figure was 43% while the leader was chosen on the window the verdicts
were then measured on. Choosing it on the selection window instead -- which
is what the rest of this page already claimed was happening -- raised it.
Testing a winner on the evidence that crowned it manufactures distinctions.

## Checking it

```
python -m pytest                         # 709 tests, ~2.5 min

python framework/verify_examples.py      # 3 examples, manifests + adapters + plugins
python framework/test_embargo.py         # the leak measurement
python framework/test_layering.py        # core imports no example
python framework/verify_equivalence.py   # manifest path == hardcoded path
```

The four scripts run in seconds and fit no models. The pytest suite takes
about two and a half minutes and does fit models -- small ones, on generated
frames, because several properties worth testing (what an architecture scores
when it ignores its learner, whether two references agree) cannot be checked
without fitting something.

This line read "267 tests, ~57s, fits no model" and all three were wrong:
measured, 709 collected and 153 s. Counting the suite is the sort of claim
that is true on the day it is written and never again, so it is quoted here
as a measurement rather than a promise -- run the command for the number
that is true today.

The pytest suite is the one to wire into CI; the four scripts print
human-readable reports of the same properties, which is what you want when
one of them fails.

Tests that need data an example does not ship **skip** rather than fail --
measured, not assumed: against an empty data root the suite reports 15 skips
and no failures. It did not hold until recently; one test read the real
appliances record through a helper that never checked the file was there,
and failed where its neighbours skipped. The
reservoir record is not committed (it is public, but large) and the
appliances CSV is fetched on demand, so neither is present on a fresh clone — and a red suite there would
only teach a contributor to ignore red suites.

## Status

Alpha, and specific about where the edges are.

**Manifest-driven:** the core loop (fit per feature set and family, apply the
declared transformations under an embargo, score on the selection window,
report from the held-out one, rank), the dashboard, and the prediction
traces behind it.

**Still wired to the reservoir example:** the hyperparameter search.

That list used to read "the hyperparameter search, the bootstrap confidence
intervals, and the forecast half — which is not in the manifest schema at
all". The bootstrap reads `evaluation.bootstrap` from the manifest; the
forecast half has a `forecast:` block in `manifest.schema.json` and runs for
any adapter offering `forecast_frame`, which the reservoir adapter now does;
and the dashboard export is `--export`. Three of the four claims had been
false for some time. A scope note is the first thing a reader believes and
the last thing anyone updates.

That boundary is where it is on purpose. The core loop had to be general for
the claim to mean anything, so it was made general first. The rest is work,
not doubt.

## Background

Rashomon sets, after Rudin: for many problems a large set of models performs
near-identically, and the choice among them is therefore free to be made on
something other than error. Semenova, Rudin and Parr (2022) on the Rashomon
ratio; Rudin (2019) on stopping explaining black boxes for high-stakes
decisions.

## Licence

MIT for the code, in [LICENSE](LICENSE). Copyright © 2026 Alfonso Mejia
Group.

The examples' data is not ours and the MIT grant does not reach it. Each
adapter's `describe()` carries its own provenance and terms, and the second
half of LICENSE summarises all three:

- **Guntersville / Browns Ferry gage record** — public data. Not committed
  here because it is large, and because a git repository is a poor
  distribution channel for somebody else's record. Not for any restriction.
  [`docs/DATA.md`](docs/DATA.md) is the contract: the four files, their
  columns and their units.
- **UCI Appliances Energy Prediction** — CC BY 4.0, fetched by its own
  script, attribution carried in the adapter and the fetcher.
- **Synthetic building demand** — generated; no third-party rights.

The prose documentation — this README, [AUDIT](docs/AUDIT.md),
[PORTING_NOTES](docs/PORTING_NOTES.md), [DATA](docs/DATA.md) and
[REVIEW_RESPONSE](docs/REVIEW_RESPONSE.md) — is CC BY 4.0, not MIT. An
MIT grant on prose is a category error that everyone politely ignores;
this one says what it means. Quote it with attribution.

The manuscript figures under `docs/manuscript/` are generated from the
payloads in `dashboard/data/` by `make_figures.py`, so the MIT grant
reaches them as code output, and regenerating one is better than copying
it. The versions printed in the paper are governed by the journal's
publication agreement instead — to reuse a figure as published, take it
from the paper and follow its terms.
