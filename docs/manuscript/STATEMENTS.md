# Draft statements for the manuscript

Not part of the paper. These are drafts for three places where the
repository knows something the text does not yet say, written to be lifted
and edited rather than used verbatim. Every figure in them resolves from
`numbers.tex`, so they stay correct when the payloads are regenerated.

---

## 1. Data and code availability

> The code supporting this study is archived at Zenodo under DOI
> `<DOI>`, and development history is available at
> `https://github.com/Alfonso-Mejia-Group/RashomonHydro`.
> The archive includes the model-selection framework, the three worked
> examples, and the scripts that generate every quoted value
> (`docs/manuscript/make_numbers.py`) and every figure
> (`docs/manuscript/make_figures.py`) from the exported result payloads, so
> that the numbers reported here can be regenerated rather than taken on
> trust.
>
> The reservoir record used in the Guntersville case study is not ours to
> distribute and is not included. The remaining two examples use public
> data. The test suite is written so that analyses requiring the restricted
> record are skipped rather than failed, so a reader without it obtains a
> complete run of everything that can be run.

*Note.* `make_numbers.py` and `make_figures.py` reading the same payloads is
worth one clause of emphasis: it is what distinguishes "the code is
available" from "the numbers are reproducible", and reviewers notice.

---

## 2. Methods — reproducing the original implementation

For the section establishing the R-to-Python correspondence. Three short
paragraphs; the middle one is the empirical justification and can be cut to
a sentence if space is tight, but not dropped, because without it the first
paragraph reads as a hypothetical.

> Both implementations standardise predictors before fitting. The original
> relies on `kernlab`'s internal scaling, which has a behaviour we reproduce
> rather than improve upon: when any predictor in the training window has
> zero variance, `kernlab` disables standardisation for every predictor and
> for the response, rather than for the affected column alone. The
> consequence is not cosmetic. A dot-product Gaussian process fitted on an
> uncentred response has no intercept, and the fixed noise variance of
> `gausspr` and the insensitive margin of `ksvm` then act on raw degrees
> Celsius rather than on standard deviations.
>
> This condition was met routinely. Spill discharge is zero for extended
> periods at both dams, and model selection proceeds over rolling
> \RsvHEightWindow-observation training windows (`trainControl(method =
> "timeslice", initialWindow = 360, fixedWindow = TRUE)`). Across the
> \RsvHEightFrameRows{} observations of the modelling frame,
> \RsvHEightFullPct\% of such windows contain no variation in the Wheeler
> spill series, which stays flat for as long as \RsvHEightFullDays
> consecutive days. The full predictor set carries that series, so the
> majority of fits on the full set met the condition. Expert selection drops
> it and retains the Guntersville series, constant over
> \RsvHEightExpertPct\% of windows and flat for up to
> \RsvHEightExpertDays days, so the expert-set fits met it far less often
> but not never.
>
> Our implementation reproduces this behaviour by default, and provides a
> mode that instead discards zero-variance columns and standardises the
> remainder. The latter is the better-specified estimator and does not
> reproduce the original results; we note which is in use wherever the
> comparison is drawn.

*A correction to my own first draft.* I had quoted 72.1% and 44.9%, measured
from the raw reservoir record. The models never train on that record: they
train on the target-joined modelling frame, which is what the window figures
must come from. The real numbers separate the two predictor sets instead of
blurring them, and the expert set turns out to be far less exposed than the
raw record implied.

*Why the middle paragraph earns its space.* Without it a reader cannot tell
whether the behaviour was ever triggered, and the first paragraph reads as a
caveat about something that might have happened. With it, the claim is that
it did happen, for most of the fits being reproduced.

*These figures resolve from `numbers.tex`* like every other number in the
paper, via `docs/manuscript/h8_windows.json`. That cache is committed, so the
macros still resolve in a checkout without the restricted record; where the
record is present `make_numbers.py` rewrites it, and drift appears as a diff
rather than as quietly stale prose.

---

## 3. Methods — how the distinguishability test should be read

For wherever the paired bootstrap is introduced. One paragraph.

> Candidates are compared against the selection leader by a block bootstrap
> over paired errors, with the block length taken from the integrated
> autocorrelation time of the squared residual series. We report the
> resulting interval rather than a significance decision, but one property
> of its calibration bears on how the counts below should be read: against a
> nominal 95% level, the rate at which genuinely tied candidates are
> declared distinguishable is approximately 10% on 4,000 paired hours rather
> than the nominal 5%. This is a small-sample property of the block
> bootstrap rather than a defect of the comparison, and its direction is the
> relevant point. The test separates candidates more readily than its
> nominal level implies, so our counts of candidates that cannot be
> distinguished from the leader are conservative, and the share of the field
> the evidence cannot order is at least as large as we report. We have not
> calibrated the level, because doing so would raise those counts and
> strengthen our own argument.

*The last sentence is the one to keep.* Leaving a test uncalibrated usually
invites the question of whether it was left that way because calibration was
inconvenient. Saying plainly that calibration would help us, and that we
declined it, answers that before it is asked.

---

## 4. Results — set membership read as an interval

Uses the macros added to `numbers.tex`. The point to carry is the empty
off-diagonal: the ranking never places a candidate on the wrong side of the
boundary, it overstates confidence.

> Of the \RsvIntervalN candidates, the bootstrapped selection interval
> places \RsvIntervalDecided (\RsvIntervalDecidedPct\%) definitively with
> respect to the acceptance boundary: \RsvIntervalInside inside,
> \RsvIntervalOutside outside, and \RsvIntervalStraddles whose interval
> spans it. Ranking on the point estimate alone would admit
> \RsvPointInside candidates; of these the interval confirms
> \RsvPointInIntervalIn, contradicts \RsvPointInIntervalOut, and leaves
> \RsvPointInStraddles undetermined. The point estimate therefore never
> places a candidate on the wrong side of the boundary, but overstates the
> confidence with which membership is established: the nearest undetermined
> candidate has a selection RMSE of \RsvStraddleNearestRMSE\ against a
> boundary at \RsvAcceptRMSE, a margin of \RsvStraddleNearestMarginPct\%
> that an interval of [\RsvStraddleNearestLo, \RsvStraddleNearestHi] does
> not support.

---

## 5. Before any public release — two decisions, not drafts

**History.** Every branch tip is clean of local filesystem paths, but 52
commits across 15 files still contain them (`RetrieveGFSForecastData.py`,
three PowerShell launchers, `scripts/18_model_info_sheet.py`, and ten files
under `raw/sources/`). Making the repository public exposes that history.
The author name and institutional e-mail are in every commit's metadata
regardless, so what this adds is machine layout rather than identity --
but it should be a decision rather than a discovery.

**Licensing.** `LICENSE` is MIT, which is right for the code and is the
wrong statement for `docs/manuscript/figures/*.pdf` if those are assigned to
the publisher. Zenodo accepts a different licence for the deposit than the
repository carries; state them separately.

**Deposit hygiene.** Build the archive with `git archive`, never by zipping
the working tree:

    git archive --format=zip -o rashomon-<version>.zip <tag>

Verified: this yields 219 entries and excludes `manuscript.tex`,
`manuscript.pdf`, `manuscript.docx`, `references.bib`, `highlights.*` and
`Barber_Thesis_Final.pdf`, all of which a manual zip of the folder would
include. The thesis is the author's own, so the issue there is not
third-party rights but the university's deposit terms and the fact that a
code archive is the wrong place for it; the manuscript files are likely
under publisher rights at submission.
