# Model Selection Bench

The interactive front end for the goal-directed selection framework: state what
the model is for, weight what matters, see which pipeline wins and what it costs
on the other axes.

## The file to open

    dashboard/dist/index.html

Standalone -- it inlines its data, so it opens straight off disk with no server.
It is NOT in version control (it is generated, 4 MB), so a fresh clone will not
have one. Build it first:

    python dashboard/build.py

There used to be a second `dashboard/index.html` one level up, and it WAS in
version control: a build committed at initialisation and never rebuilt, so a
clone offered a stale page and hid the current one. It has been deleted, and
.gitignore now keeps that path empty. If you are looking at a dashboard that
seems to be missing recent work, check you are opening `dist/`.

## Why this is a source tree and not one file

It used to be a single 540 KB `index.html` with the whole candidate ensemble
pasted into a `<script type="application/json">` tag. Two problems followed from
that, and both had already bitten:

- **It was undiffable.** A one-line CSS change showed up in review as a
  half-megabyte edit.
- **The data drifted.** The page's copy was generated at 19:18 and
  `outputs/dashboard_data.json` at 18:42, either side of the fix that put a
  `StandardScaler` in front of the scale-sensitive families. Ridge's
  `input_loss_robustness` reads `0.00` in one and `0.83` in the other. Nothing
  flagged the mismatch because nothing compared them.

The exporter now writes exactly one file, `data/bench.json`, and the build reads
it. There is no second copy to fall out of step.

## Layout

    src/index.html        markup; the parts the build swaps are marked
                          <!-- build:css -->, <!-- build:js -->, <!-- build:boot -->
    src/css/bench.css     styles
    src/js/*.js           modules, loaded in filename order
    data/bench.json       the candidate ensemble (written by
                          scripts/11_export_dashboard_data.py)
    build.py              assembles the above into dist/
    dist/index.html       standalone page; opens from disk, no server
    dist/index.artifact.html   the same page as a fragment, for publishing

Every module is an IIFE that hangs its exports on a shared `window.Bench`
namespace, so the files are independently valid JavaScript *and* safe to
concatenate. Load order matters only in that `00-config.js` creates the
namespace and `90-main.js` consumes it.

`90-main.js` exposes `Bench.boot(data)`. The built page calls it with a parsed
blob synchronously; the dev page fetches the JSON and calls it in a `.then`.
Both take the same path afterwards, so the two builds cannot diverge.

## Working on it

Rebuild after any source change:

    python dashboard/build.py

Live-editing loop, which serves the source so the page can fetch its data:

    python dashboard/build.py --serve

Opening `src/index.html` straight off disk will *not* work — the `fetch` fails
on CORS. That is what `dist/index.html` is for.

Regenerate the data after changing the framework, the repository, or the scoring:

    python scripts/11_export_dashboard_data.py
    python dashboard/build.py

## Prediction traces

`data/series.json` holds predicted-vs-observed traces, written by
`scripts/13_export_series.py` and inlined by the build. They are what the
"Predicted vs observed" panel draws.

Not every candidate is exported. Which ones can be compared depends on the
weights, and the weights move, so the exported set is the union of the top N
over the whole weight simplex -- sampled on a 10-step grid, 66 weightings per
output type. At `--top 5` that is 55 of 416 simulation candidates and 14 of 26
forecast ones: 69 traces rather than 442.

    python scripts/13_export_series.py                  # top 5, 3-hourly
    python scripts/13_export_series.py --top 8 --step 1  # more, at full rate

Two things in the renderer are load-bearing:

- **The x scale is time, not array position.** Candidates with different
  moving averages or alignments survive `dropna` and the embargo differently,
  so their series have different lengths *and* different timestamps. The
  current top five span three transformations (`ma336|right`, `ma336|center`,
  `ma72|center`), so indexing by position would shear them against each other
  with nothing on screen to show it.
- **Each trace's error is computed against its own frame's observed array**,
  for the same reason. Scoring a trace against another frame's observed record
  position-by-position pairs mismatched timestamps and reports misalignment as
  error.

The panel is absent, not broken, if `series.json` is missing -- the build says
so and the page renders without it.

## The duplicated ranking

`src/js/20-ranking.js` implements steps 7 to 9 of Algorithm 2 -- normalise,
aggregate within a category, aggregate across categories. So does
`taxonomy.score()` in `src/guntersville/taxonomy.py`. Two implementations of
one published algorithm is a hazard, so it is checked rather than trusted:

    python scripts/12_ranking_parity.py

That runs the *shipping* JavaScript under Node (`tools/rank.js` loads the real
modules with a bare `window` stand-in) and compares it to the Python across
both uses, both output types and six weight vectors -- 24 cases. It compares
every overall score, every axis score and the full ranking order including
tie-breaks, at `atol=1e-12`, and exits non-zero on any divergence.

Run it after touching either implementation. Three differences are known,
deliberate and currently dormant; the script prints them each time so they
stay visible.

Two findings from the first run are worth remembering, because both are the
kind of thing that hides:

- **Ties are real.** Four candidates share `0.4883333333333333` exactly.
  `Array.prototype.sort` is stable and pandas' default quicksort is not, so
  the two disagreed on their order. `taxonomy.score()` now sorts with
  `kind="stable"`. Had a tie landed at rank 1, the page and the paper would
  have recommended different models.
- **The top four are not tied**, despite all displaying `0.851`. They are
  `0.8512237 / 0.8512137 / 0.8511426 / 0.8510270`. The winner leads rank 4 by
  0.0002, which is the Rashomon point: the score is not what separates them.
