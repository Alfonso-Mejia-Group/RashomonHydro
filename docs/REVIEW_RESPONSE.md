# Response to the independent code review

Review: `rashomon-bench_code_review_v2` — twenty-two findings plus a
documentation block.
Prepared 2026-12-16 on branch `review-response-2026-12`; merged to `main`
and kept current since. Last revised 2026-12-17.

Every finding is answered. Each is probed by a test rather than described in
prose, and every probe was checked against the broken code as well as the
fixed code, so a test that cannot fail is caught before it is trusted.

---

## 1. The six criticals

| | Defect | Resolution |
|---|---|---|
| **C1** | `cli.py` never imported `sets.py`. `acceptance` was printed in the page header as a filter applied to the table beneath it, and had been applied to nothing. | The runner now builds the Rashomon set it reports. |
| **C2** | `roll_within_origin` seeded each trajectory from the first row of the trajectory rather than from a value known at issue time. | Rebuilt from the anchor observation. Commits `b9a032d`, `2a17755`; PORTING_NOTES §42. |
| **C3** | The forecast half was never split: every candidate was ranked on all 2,839 origins — training span, selection window and hold-out, pooled — and the reference leaked. | Select / hold-out split, reference fitted only on what precedes the window. PORTING_NOTES §36. |
| **C4** | The building example's trap model won the bench built to reject it. `badge_count` was `180 * occupied + noise`, a noisy copy of a column in the same feature set, and its break was dated inside the **held-out** window while drift is measured on the window the ranking reads. Ranked drift was identical to five decimals and `ExtraTrees\|with_badge` won 132 candidates. | The trap is re-dated into the window drift is actually measured on. |
| **C5** | Verdicts measured on the wrong window, and the leader crowned on its own evidence. | Leader chosen on select, measured on the block it resamples. Commits `4adb084`, `ee2c7a6`; PORTING_NOTES §43. |
| **C6** | `framework.evaluate_candidates` wrote the **test** MSE into the field selection reads. | Selection reads the select MSE. PORTING_NOTES §44. |

## 2. The eight highs

- **H1** — Metrics returned `NaN` when a model *failed*, and the axis
  renormalised over what remained, so failure was converted into a reward.
- **H2** — The sensor-burden axis counted columns, not sensors:
  `with_badge+ma24r` was billed for ten sensors on a site that has five.
- **H3** — Eight manifest settings parsed and never read. Builtin metric
  `params:` had never matched a signature, so routing them through would have
  raised on all three examples: not ignored, never capable of working.
- **H4** — `interval_calibration` scored coverage at one nominal level. A band
  1000× too wide and one 2× too wide both scored 0.947, so the useless band
  beat the merely wrong one at 0.929. Nineteen levels now.
- **H5** — `structural_transparency` substituted 0.5 for an unmeasurable
  effective dof, which outscored any real model's thrift: every `SVR-linear`
  scored 0.80 against an OLS fit's 0.60. Not knowing outranked knowing.
- **H6** — `na_approx(rule=2, maxgap=)` masked then filled, where zoo fills
  then masks, so every depth column came back with zero `NaN` and flat runs up
  to 600 rows — a three-week outage delivered as a constant reading.
- **H7** — `predict_with_missing` reported an sd out by up to 80% against
  Monte Carlo. No score moves, because `input_loss_robustness` takes the mean
  and discards the sd — which is exactly why it survived.
- **H8** — kernlab stops scaling *every* column and `y` when any one is
  constant. The port skipped only the offending column, so 5 of 8 feature sets
  differed from R: GP by up to 0.25 °C, SVM by up to 1.0. Pinned twice — the
  behaviour the rule implies, and the numbers kernlab 0.9.33 under R 4.6.2
  actually produced. The review attached one question to this and judged it
  unanswerable without the original R logs, which are not here. **It is now
  answered, and the answer is yes** — see §7.

## 3. The eight mediums

- **M1** — `SystemExit` is not an `Exception`, so both guards written to make a
  dataless clone degrade gracefully let the exit through. A fresh clone opened
  with three red tests; `verify_examples` died on the first example while
  printing a message recommending the other two.
- **M2** — `docs/DATA.md` documented a four-digit year; the parser wanted two
  and coerced failures, so a file built to the page loaded 0 of 7,907 rows in
  silence. Format mismatches are reported now; nonexistent local times stay
  silent, because the R scripts rely on them.
- **M3** — Six broken scripts, pinned by the *class* of defect: imports must
  resolve, and every script writing to `OUTPUT_DIR` must create it.
- **M4** — Origins spaced by `hour % interval`, which is an even grid only when
  the interval divides 24; refits chosen by list position, so periodic dropouts
  stop them entirely — one fit covering all 164 remaining origins while the run
  still reported a four-origin cadence.
- **M5** — Three silent daylight-saving defects. The repeated autumn hour went
  the wrong way against lubridate; it also multiplies through three inner joins
  (4 rows in, 18 out), which is what the original analysis did and is now
  *reported* rather than quietly fixed.
- **M6** — An architecture that ignores its learner was filed once per card —
  eleven rows for one model, all scoring an identical 44.879.
- **M7** — The reservoir manifest had declared `forecast.inputs.source:
  adapter` since it was written, and no adapter had `forecast_frame()` — nor
  did the `DataSource` protocol, so there was no contract to satisfy. The
  forecast half scored 0 of 24 candidates for the life of the file while the
  manifest parsed, the schema validated and `verify_examples.py` passed.
- **M8** — Two acceptance thresholds: 1.5 in `cfg.MSE_ACCEPTANCE`, 1.0 in the
  manifest since the first commit. One record, two Rashomon sets, 166 against
  160.

## 4. Documentation

Thirteen claims that no longer held, four of them mechanical and now
machine-checked by `tests/test_documentation_claims.py`.

The sharpest: the building example's reference was called
`same_hour_last_week` and contains no lookback — it is line for line the
appliances `weekday_hour_profile`. Two examples were presented as independent
evidence while making the same decision.

## 5. How the answers are secured

**Twenty-one new test files** in `dc1c487` alone. The suite is now **38
files and 758 tests**, and runs clean in about 8 m 45 s — four times the
original 2 m 45 s, because the tests added since read the regenerated
payloads and re-run bootstraps against them rather than asserting on
fixtures.

**Reversion controls.** For M4, M6, M7 and the documentation block, a control
copies the tree, undoes each fix in turn by exact source substitution, and
requires that mechanism to produce a *distinct, non-empty* set of failures.
A mechanism whose probe set is empty means the test is vacuous. This caught
one vacuous test of mine, where a linear synthetic trend made a three-point
cell mean identical to a 168-hour lookback, so the assertion could not fail.
The M4 control's nine mechanisms all came back distinct and non-empty.

**Write-ups.** PORTING_NOTES §36, §41–53 and §54–57; AUDIT items 14–28.
These include
a coincidence named rather than left to mislead: 160 and 166 of 256 appear
twice for unrelated reasons, and an earlier draft cited one as corroboration
for the other.

## 6. The one item that outlived the commit

`dc1c487` shipped with the `comparison_set` docstring in
`guntersville/forecast.py` still quoting figures sourced from the ≤24-origin
slice that M4 describes — flagged in the commit as not to be quoted until a
proper search landed.

It has since landed. **120 candidates over 9 h 04 m on 237–238 origins
spanning 2021-10-04 to 2024-09-24**, and it reversed the repository's own
answer about the training window:

```
train window (horizons)     4      8     16     32    none
autoregressive          2.1879 1.2734 1.0609 1.0439 1.0403
single+anchor           2.1060 1.9986 1.8511 1.6544 1.6180
lead-as-feature+anchor  2.1169 1.9994 1.8510 1.6544 1.6179
per-lead-band-1h+anchor 2.3408 2.1395 2.0290 1.6952 1.6672
```

No cap wins for all eight architectures, and the 1536-hour window the code had
used was the *worst* of the five for all eight. `refit_every = 12` survived for
seven of eight. `TRAIN_WINDOW_HOURS` is now `None` (commit `e95cfa2`).

Three further claims did not survive the re-measurement and were rewritten
rather than quietly dropped:

- **Scheduled sampling corrects nothing on this archive.** Teacher forcing 1.0
  scores 1.040; 0.5 scores 6.348; 0.0 scores 6.842. Both variants are kept as
  the measured counter-example, not as the recommended design.
- **The 384-model design buys 0.02 °C.** All five anchored direct designs land
  between 1.618 and 1.668 against persistence at 1.687. Only `autoregressive`
  at 1.040 separates.
- **The damped-persistence diagnosis was incomplete.** Blaming the 1536-hour
  cap was wrong — with the cap gone the internal climatology still scores
  5.764. In the bench's own configuration, with an external climatology from
  258,965 rows, it scores select 1.264 / hold-out 1.091 against persistence's
  1.519 / 1.611.

## 7. What happened after this was written

The response above was prepared while the regeneration was still running.
It has since finished, and the work it uncovered is recorded here rather
than left to be inferred from the commit log.

**The regeneration completed.** Every published payload was rebuilt: the
bench, both series files, the appliances README tables, the M6 collapse and
the building `sources.py` table. Three findings came out of reading its
output, none of them in the original review:

- **Item 26 — a forecast design chosen from six days.** M4's fix invalidated
  the design decision M4's own slice had supported. Re-run properly, the
  1536-hour training window was the worst of five for all eight
  architectures, and `TRAIN_WINDOW_HOURS` is now `None`. Three further
  claims did not survive and were rewritten rather than dropped (§6 above).

- **Item 27 — a verdict that could only point one way.** Script 16 and the
  dashboard both printed *"worse than leader"* for any distinguishable
  candidate, regardless of the sign of the difference. The stored data was
  correct throughout, so no re-score was needed — but **five candidates
  across both halves beat the model the page ranks first, and none was
  marked.** The caption had been correct only while the leader was crowned
  on the block it was measured on; C5 and C6 ended that and the caption
  outlived them.

- **Item 28 — the pool was re-timed, and deliberately not re-pinned.** See
  below; this closes the limitation the previous version of this section
  carried forward.

**Set membership is now measured, not asserted.** AUDIT §5 had carried three
counts — candidates inside the acceptance boundary, outside it, straddling
it — under a note promising they would be recomputed by the next export.
Two exports later they had not been, because nothing anywhere compared an
interval to the threshold. A Rashomon set is *defined* by a threshold, so a
page reporting point estimates against one reports a decision it has not
shown the evidence can make.

The intervals already existed; `select_ci` has been in `series.json` all
along. What did not exist was the comparison, and the first version of it
asked the wrong population — the 47 candidates carrying a plottable trace,
which are the top-5 union across the simplex and therefore selected for
being good. It found nothing outside the boundary, which was the selection
showing through rather than a result. Separating the interval (~150 bytes)
from the trace (~30 KB) let every candidate be asked:

```
inside     232
outside    161      decided for 393 of 416, 94.5%
straddles   23
```

The point estimate alone puts 247 inside. The interval confirms 232, leaves
15 undecided and **refutes none** — it never places a candidate on the wrong
side of the line; it claims certainty it has not got. The nearest undecided
candidate has an RMSE of 1.008 against a boundary at 1.225, an 18% margin
that looks safe and is not. For an argument that the Rashomon set is large
and that choosing inside it needs a goal, **23 is the number that matters**.

Building that comparison also turned up a third copy of the block bootstrap.
`_act`'s docstring says *"both bootstraps below used to take it from the
LAG-1 correlation alone"* and names the two it fixed; there were three, and
script 13 held a second copy of the function so the correction reached
neither. The ACT-based block is nearly double the lag-1 one — median 180
rows against 93, intervals about 10% wider. **The counts do not move.** The
defect was real and on this record it did not reach the answer, which is
the direction that deserves writing down.

**The pinned pool: resolved by measuring, not by changing.** The previous
version of this section carried the pin forward as a known limitation, on
the estimate that the uncapped window costs "about 20% more per fit". That
estimate was wrong — on the expensive learners it is orders of magnitude.
SVR-linear and MLP do not finish a *two-origin* probe inside a 60-second
ceiling, having been cheap enough on 2026-12-02 to sit inside the bench.

Re-timed under the constants in force, a re-pin at the same four-minute
budget keeps **43 pairs where the pin keeps 53** — removing eleven, adding
one. Several of the eleven are analysed and cited in this document.
**43 is C2's own number:** C2 pinned the pool because an unpinned
regeneration returned 43 where the committed bench had 55, and
`taxonomy.py` min-max normalises against the pool in contention, so a
shrinking pool silently rescales every surviving candidate. A re-pin arrives
there by a different route and lands on the same harm.

It also buys nothing: `per-lead-band-1h+anchor` stays excluded for *every*
learner, the cheapest at ~804 s against a 240 s budget. What was stale was
the budget, not the pool. So the pool is **unchanged**, the published
55-candidate bench is intact, and the exclusion is now justified by a timing
taken under the current constants rather than by one taken under constants
that are gone. PORTING_NOTES §57, AUDIT item 28.

**One correction to this document's own earlier claim.** An interim version
of AUDIT §5 said the counts needed "a bootstrap that does not currently
exist". That was wrong — `series.json` already carried `select_ci` for every
traced candidate. The comparison was missing, not the interval, and the note
is corrected in place rather than quietly replaced.


**The H8 question is answered: the thesis's own figures came from the
unscaled model, for most of their resamples.** The review marked this open
and not a code defect, on the grounds that only the original R logs could
settle it. The logs are not here — but the question decomposes into three
things that are.

A spill column reaches the models: `GuntersvillePrediction.R:483` and
`:490` fit `svmLinear` and `gaussprLinear` as `TW ~ .`, so the full
predictor set carries both, and expert selection drops `WHLA1_QS` while
keeping `GVDA1_QS`. The slices are **rolling** 360-row windows, not
expanding ones (`PRED_BEST_FIXED_WINDOW = True`) — the detail that lets the
condition recur rather than clearing once and for all. And spill is flat
over a large share of those windows:

```
reservoir record 2009-12 -> 2022-06     GVDA1_QS 44.9%   WHLA1_QS 72.1%
  longest flat run                          314 days        419 days
```

against a 360-row window. So the rule fired, for roughly seven resamples in
ten on the full predictor set. Those were fitted with no scaling on X or on
`y`, which for a dot-product GP means no intercept.

Two carefuls. `gaussprLinear` is the clean case; `svmLinear` carries
caret's own `preProcess="scale"` and is exposed differently, so claiming
both were hit identically would overstate it. And the review's framing of
the data was slightly off without changing the conclusion: its H8 slide
says spill "is 0 during the whole training period", and notes on the same
slide that its Guntersville inputs were *synthetic*. On the real record
spill is episodic — flat for long stretches, then running. That is why the
answer is a large fraction rather than "always", and why it is not "never".

This is why `constant_columns="kernlab"` is the **default** in
`models.py` rather than an option: `"drop"` is the better model and the
worse reproduction. PORTING_NOTES §58, AUDIT item 21,
`tests/test_h8_thesis_exposure.py`.

## 8. Status — closed

**All twenty-two findings and the documentation block are answered, and
nothing in the audit is open.** Three further items (26, 27, 28) were found
by this response rather than by the review, and one question the review
raised and marked unanswerable (H8) was answered. All are closed.

- 758 tests across 38 files, no failures.
- Every published payload regenerated from the fixed code.
- `main` carries the work; the response branch is merged and deleted.
- Three stale "open" notes were found and closed by scanning for the
  markers. The pattern is worth stating: the audit strikes through its fixed
  items carefully and quietly accumulates *false outstanding* ones, because
  a note saying "open" is not re-read when the thing it describes closes.

**What carried into the paper.** Two results from this response changed what
the manuscript can claim, and both are now wired into it rather than left in
the audit:

- Set membership is read as an interval rather than as a point estimate.
  `docs/manuscript/make_numbers.py` had defined the Rashomon set as
  `sel_mse <= tau`, so the paper's central object was reported with a
  confidence its own numbers do not carry — the same defect this response
  kept finding in the code. It now reports \RsvIntervalInside inside,
  \RsvIntervalOutside outside and \RsvIntervalStraddles straddling, and
  the cross-tabulation against the point estimate whose off-diagonal is
  empty.
- H8's answer belongs in the methods section, because a reader who re-runs
  the Gaussian process with a conventional scaler will not otherwise be able
  to tell whose error the discrepancy is.

**One item is open, and it is not a defect.** Whether to re-derive the
forecast pool's four-minute budget now that the uncapped window has moved
what the designs cost (§7). It is a judgement about what the experiment is
willing to spend, documented where it bites, and deliberately not resolved
under a submission deadline.
