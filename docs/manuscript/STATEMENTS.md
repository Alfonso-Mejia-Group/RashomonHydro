# Draft statements for the manuscript

Not part of the paper. These are drafts for three places where the
repository knows something the text does not yet say, written to be lifted
and edited rather than used verbatim. Every figure in them resolves from
`numbers.tex`, so they stay correct when the payloads are regenerated.

---

## 1. Data and code availability

> The code supporting this study is archived at Zenodo under DOI
> `<DOI>`, and development history is available at
> `https://github.com/Alfonso-Mejia-Group/ML-Model-Selection-for-Time-Series-Prediction-Tasks`.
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

For wherever the R-to-Python correspondence is established.

> Reproducing the original results requires reproducing `kernlab`'s
> treatment of constant predictor columns. When any training column has
> zero variance, `kernlab` disables standardisation for every predictor and
> for the response, rather than for the offending column alone. The
> spill-discharge series is flat across a substantial fraction of the
> 360-observation rolling training windows used by the original study
> (72.1% of windows for the Wheeler series, 44.9% for the Guntersville
> series, with flat runs reaching 419 and 314 days), so this condition held
> for the majority of resamples and the originally published
> Gaussian-process and support-vector results were obtained from
> unstandardised fits. Our implementation reproduces this behaviour by
> default. A mode that instead discards constant columns and standardises
> the remainder is provided; it is the better-specified estimator and does
> not reproduce the original figures.

*Why this is worth the space.* Without it, a reader who re-runs these models
with a conventional scaler obtains different numbers and cannot tell whether
the discrepancy is theirs or ours.

---

## 3. Methods — how the distinguishability test should be read

> The paired bootstrap used to compare candidates against the leader
> separates more often than its nominal level implies: at a nominal 5% the
> measured rate is approximately 10% on 4,000 paired hours, a small-sample
> property of the block bootstrap. Reported counts of candidates that cannot
> be distinguished from the leader are therefore conservative, and the
> proportion of the field the evidence cannot order is at least as large as
> stated.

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
