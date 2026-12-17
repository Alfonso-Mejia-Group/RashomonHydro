# Red-team audit

An adversarial pass over the framework: leakage, selection validity,
statistical validity, metric soundness, Rashomon construction and
reproducibility. Every number below was measured on the real 416-candidate
bench or on a probe designed to break something, and every one is
reproducible:

```
python framework/audit_selection.py     # selection and separability
python -m pytest tests/test_leakage.py  # the probes
python -m pytest tests/test_determinism.py
```

The headline, as this document first stated it: **no leak was found, the
statistics are sound, and the two real defects were both the same mistake**
— a plausible number standing in for a missing one.

The first clause did not survive. An independent review in December 2026
found a leak this audit had looked straight past: the forecast half's
learned reference was fitted on rows it then scored, and one of the bench's
two baselines is built from that same table (item 9 below, PORTING_NOTES
36.2). The probes were sound and the conclusion drawn from them was too
broad, for the second time in this document — see the note at the end.

The second clause has held so far. The third has broadened: the same
mistake — a plausible number standing in for a missing one — accounts for
four of the defects now recorded here, not two.

---

## 1. Leakage — nothing found in the data, two defects in the selection

This heading read "nothing found" until an external review found two
defects it could not have seen. The probes described below were sound; the
conclusion drawn from them was too broad. See "the larger blind spot".

Scalers fit inside pipelines on training rows only. The target is never
moving-averaged into a feature (`MA_SOURCE_COLS` is four predictors and
excludes `TW`). Forecast history stops strictly before each origin. A
forecast frame carries no future inputs unless the manifest asks.

Verified adversarially rather than by reading: a model fitted on **shuffled
labels** must score no better than a constant against the same reference.
It does.

**The probe was then tested against planted leaks**, because a probe nobody
has tried to fool is a ritual:

| planted leak | skill | floor | |
|---|---|---|---|
| none | 0.2956 | 0.2965 | clean |
| target copied into a feature | 1.0000 | 0.2965 | detected |
| noisy copy (sd 2) | 0.9282 | 0.2965 | detected |
| centred moving average of the target | 0.3348 | 0.2965 | detected |
| target shifted from the future | 0.3221 | 0.3231 | **missed** |

**The permutation probe cannot see lookahead**, because shuffling destroys
the time ordering that makes lookahead a leak. That is covered instead by
the step-function embargo measurement in `test_transforms.py`, which pushes
a marker across a split boundary and counts the rows that saw it. Neither
test subsumes the other.

**Nor can it see a pipeline reading the held-out block to CHOOSE.** This is
the larger blind spot, and the heading above -- "nothing found" -- stood for
two months while two such defects were in the tree. Shuffling the target
leaves that kind of leak exactly where it was, because the leak is not in
the data: it is in which number the code ranked on. An external review
found both (C3, C6). The reservoir pipeline wrote the TEST mse into the
column the Rashomon set and every goal read, and the forecast half ranked
on a single pool of training, selection and hold-out origins while printing
that the test block was never used for any choice.

Asked directly, both are visible at once. Run the same search twice against
two DIFFERENT hold-out blocks and require every column that decides
anything to come out bit-identical; a control asserts the reported columns
DO move, without which the probe would pass on an empty frame. Both probes
live in `test_leakage.py` and both fail when the old code is put back.

### A metric property worth knowing

A model with **no predictive power scored 0.296 skill** on a synthetic
fixture, because a constant predictor scores 0.296 against that reference.
Skill is a ratio: where the reference is weaker than the training mean,
predicting the mean beats it while knowing nothing. **The floor of a skill
score is not zero in general.**

On the real record it is zero — the hour-of-year climatology reaches 1.991
MSE against a constant's 65.527, so a constant scores exactly 0.0000. The
seasonal reference is doing its job here. Nothing in the framework
**checks** that, though, and a project bringing a weak reference would get
inflated skill with no warning.

---

## 2. Selection validity

### The winner's drop is mostly not selection bias

`report_selection_bias` reported the whole select→holdout drop as
"optimism", attributing all of it to having chosen that candidate. It is
two effects:

```
winner's total drop          +0.1980
  window difficulty          +0.1657   hits every candidate
  selection (winner's curse) +0.0323
```

Stable across thresholds. Reporting it as one **overstated selection bias
six-fold**. Now decomposed. Note that 161 of 416 candidates are clipped at
zero skill and never "drop", so window difficulty has to be measured over
candidates that actually scored.

### The select-winner ranks 96th of 416 on holdout

The best available there scores 0.0617 higher. That is what the winner's
curse looks like in a dense field — worth stating in the paper rather than
leaving for a reviewer.

### Half the field is statistically tied

```
n = 4,501  ->  n_eff = 85     (acf1 = 0.963, a 53x reduction)
PAIRED test:  26 of 50 candidates NOT distinguishable from the leader (52%)
```

**An earlier version of this audit said 78%.** That used overlap between
marginal intervals — the blunt instrument. Two models scored on the same
hours share most of what makes an hour hard; the paired test differences
the error series first and cancels it. 78% was a 26-point overstatement.

52% still supports the project's premise: half the field is not separable,
which is the Rashomon claim. The dashboard now marks it.

---

## 3. Statistical validity

**The forecast bootstrap is correct.** It resamples blocks of *whole
origins* and reassembles trajectories, with block length from the
autocorrelation of per-origin RMSE. That is the right unit — origins six
hours apart over a 384-hour horizon overlap almost completely, and
resampling their rows would treat one forecast as hundreds of independent
observations. This was the prime suspect and the suspicion was wrong.

**`evaluation.bootstrap` was read by nothing.** `draws`, `unit` and `seed`
were declared in every manifest and consumed nowhere. Inert configuration
is worse than absent because it looks like a control. Now wired.

**Calibration: median fine, range not.** The nominal 95% band covers 96.1%
on select and 92.7% on holdout at the median — and ranges from **46.5% to
100%**. A candidate whose band covers 46% is reporting intervals about half
the width they should be, and the median hides it.

**Closed.** This said `coverage` meant two different things in one payload —
interval calibration in the simulation half, row completeness in the
forecast half. It was fixed in `649578c` and the note outlived the defect by
a fortnight. The payload now carries `measured_coverage` on the simulation
half and `rows_verified` on the forecast half, which no longer differ by a
prefix alone.

---

## 4. Metric soundness — a real defect, now fixed

The ranking filled any missing metric with **0.5 "neutral"**. It is not
neutral; it is a claim of *average*, shown as a measurement:

| metric | fabricated for |
|---|---|
| `drift_robustness` | 193 of 416 (46%) |
| `input_loss_robustness` | 161 (39%) |
| **both** | **161 (39%)** — ⅔ of their maintainability score invented |

`crps_skill` looked worse at 23% and is fine: `probabilistic_only`,
excluded from the deterministic ranking, and all 96 probabilistic
candidates have it.

Both implementations now renormalise each axis over the metrics a candidate
actually has. Nothing is dropped — what the 0.5 was protecting against,
solved in the wrong place — and nothing is invented.

**Effect on the published ranking: none.** Winner unchanged, top 20
unchanged in membership and order, and the winner's maintainability was
measured on 100% of its declared weight. It was never leaning on fabricated
values; 39% of the field was.

**Pool sensitivity, checked:** 9 of 10 metrics are native `[0,1]` and carry
their own scale, so dropping the worst 20% of the pool moves no score at
all. Only `dependency_surface` is min-maxed against the pool; narrowing the
sensor range moves scores by ≤0.019 — enough to reorder 7 of the top 20,
which matters only because that top is densely packed.


28. **The pool was re-timed, and deliberately not re-pinned.**
   Not a review finding -- the last open item from one. C2 pinned the
   forecast candidate pool; section 54.5 then noted the pin rested on
   timings taken under a training window the repository had since retired,
   which is a provenance defect whatever the exclusions are.

   Re-measured under the current constants, a re-pin at the same four-minute
   budget would keep 43 pairs where the pin keeps 53 -- removing eleven,
   adding one. Several of the eleven are analysed and cited in this
   response: `SVR-linear/autoregressive`, both of Huber's per-lead-band
   variants.

   **43 is C2's own number.** C2 pinned the pool because an unpinned
   regeneration returned 43 where the committed bench had 55, and
   `taxonomy.py` min-max normalises against the pool in contention, so a
   shrinking pool silently rescales every surviving candidate. Re-pinning
   reaches 43 by a different route -- a changed window rather than a busier
   machine -- and lands on the same harm.

   It also buys nothing. `per-lead-band-1h+anchor`, the 384-model design the
   argument needed, stays excluded for every learner; the cheapest projects
   to ~804 s against a 240 s budget.

   RESOLVED BY MEASUREMENT, NOT BY CHANGE. `forecast_pool.json` is
   untouched, the published 55-candidate bench is intact, and the exclusion
   is now justified by a timing taken under the constants in force rather
   than by one taken under constants that are gone. What was stale was the
   budget, not the pool: uncapping the window did not cost 20% as section
   54.5 estimated but orders of magnitude on the expensive learners, and
   holding the budget fixed while the costs moved would have let the pool
   absorb the entire change. Written up in PORTING_NOTES 57.

---

## 5. Rashomon construction — sound on the reservoir bench, absent elsewhere

This heading read "sound" without qualification until an external review
found that the general manifest runner was not constructing a Rashomon set
at all (item 12 below). Everything measured below is still true, and it was
measured on the Guntersville bench, whose exporter does apply the
criterion. The audit checked the object and never asked whether the runner
called it — the same shape of error as section 1's leakage probes.

The acceptance criterion is MSE ≤ 1.5 °C² (RMSE ≤ 1.22) — the study's own,
cited from the R original in `guntersville.config`.

**This section stated 1.0, and the counts below were measured at 1.0.** The
manifest said 1.0 while `cfg.MSE_ACCEPTANCE` said 1.5, so the scripts and the
manifest runner built two different Rashomon sets from the same record and
this audit read the narrower one (review finding M8). On the 256-candidate
assimilation sweep the two differ by six candidates: 160 inside at 1.0,
166 at 1.5, a ratio of 0.625 against 0.648.

The 160/166 split is confirmed against the regenerated sweep: of the 256
candidates in `rashomon_assimilation.csv`, 160 have a select MSE at or below
1.0 (ratio 0.625) and 166 at or below 1.5 (ratio 0.648).

**Measured, by `scripts/20_acceptance_intervals.py`, over the whole field.**
The three counts are no longer pending. Every one of the 416 simulation
candidates now carries a bootstrapped interval on the select window, and at
acceptance 1.5:

| | |
|---|---|
| inside the boundary | **232** |
| outside it | **161** |
| straddling it | **23** |

Set membership is decided for **393 of 416, 94.5%** — not the ~98% this
section used to claim, and the claim is corrected rather than the figure
rounded towards it.

**What the interval adds over the point estimate.** Ranking on the point
estimate alone puts 247 candidates inside. The interval confirms 232 of
them, leaves 15 undecided, and **refutes none**:

| | inside | outside | straddles |
|---|---|---|---|
| point estimate says inside | 232 | 0 | 15 |
| point estimate says outside | 0 | 161 | 8 |

That empty off-diagonal is the useful result. The point estimate never
places a candidate on the wrong side of the boundary; what it does is claim
certainty it has not got, for 15 candidates whose interval crosses the line.
The nearest of them has an RMSE of 1.008 against a boundary at 1.225 — a 18%
margin on the point estimate, and still undecided once the interval is read.
That is the specific thing a Rashomon set reported without intervals gets
wrong: not the membership, the confidence.

Three things about the measurement are worth stating rather than leaving to
be inferred.

*It does not reproduce the old 40 / 11 / 1, and cannot.* Those were measured
on 51 candidates at acceptance 1.0. Finding M8 moved the threshold, and
until this was built, the population carrying intervals was the top-5 union
across the simplex — 47 candidates selected for being good, among which
nothing was outside at either threshold. Fitting all 416 is what makes the
161 outside visible at all; the old counts were a different question asked
of a different set.

*The interval it reads was itself wrong until this was built.*
`block_bootstrap` kept the lag-1 block length that `_act` replaced
elsewhere, and script 13 held a second copy of the function so the
correction reached neither. On the traced candidates the ACT-based block is
nearly double the lag-1 one, median 180 rows against 93, and the intervals
are about 10% wider. On the 47 that could be compared before and after, the
counts did not move — which is the honest outcome to report: the defect was
real, and on that subset it did not reach the answer.

*416 of 416, against 47 before.* Nothing is now excluded for want of an
exported trace. The trace and the interval were separated precisely because
they were never the same thing: the trace is 30 KB and exists for the plot,
the interval is 150 bytes and is what the acceptance criterion needs. The
160 / 166 counts earlier in this section are point estimates over a
different, 256-candidate sweep and are not comparable to these.

---

## 6. Reproducibility — sound

Two full runs of an example differ in **exactly two fields**:
`runtime_seconds` and `holdout_runtime_seconds`, wall-clock timings that
cannot be deterministic and are not scored. Every quantity entering a
ranking was bit-identical.

Provenance stamps commit, **dirty flag**, python, platform, library
versions and seed. The dirty flag matters as much as the hash: a commit
identifies the code only if the working tree matched it.

`tests/test_determinism.py` guards all of this, including that
`runtime_seconds` never becomes a scored metric.

---

## What remains

1. ~~No skill-floor check.~~ **Done.** `rashomon.scoring.skill_floor`
   reports what a trivial predictor scores against the chosen reference,
   the runner warns when it is above 0.05, and the page says so in the
   footnote that names the reference. All three example benches measure a
   floor of exactly **0.000** -- every reference beats both a constant and
   persistence, so no published skill number is inflated.
2. ~~Interval calibration varies 46%-100%.~~ **Measurable now.**
   `builtin:interval_calibration` scores how closely a band's measured
   coverage matches its nominal level, penalising both directions. On the
   GPR noise grid it runs 0.276 (band covers 26%) to 0.996 (95%), so a
   manifest can rank on it.

   Two things found in the process. The band the simulation panel DREW was
   the latent one, so that is what the metric measured. And the PREDICTIVE
   band was unusable: its sd ran from 2.1 to 65.5 degC against a mean
   absolute error near 0.6 and an observed spread of 7.3, so it was 3x to
   115x wider than the errors it described, and every candidate scored
   identically when the metric first measured it.
3. ~~The GP's predictive band is unusable.~~ **Fixed.** `var` was never the
   noise variance; it is the RATIO of noise to prior amplitude, and the
   amplitude was pinned at 1 and never fitted. Pointing the metric at the
   latent band had treated the symptom -- a latent band describes the mean
   function and never made a 95% claim about an observation, so measuring
   its coverage marked honest models down.

   The amplitude is now fitted by marginal likelihood and calibrated on
   held-out training rows. **The posterior mean does not depend on the
   amplitude**, so this moved no prediction, no point metric and no R
   parity -- verified bitwise, and all 96 parity checks still pass -- and
   moved every variance, which was the defect. `interval_calibration` on
   the predictive band now reads 0.87 / 0.66 / 0.37 across the published
   noise grid, where it read 0.947 for everything.

   The measurement that settled it is worth keeping. By COVERAGE alone the
   broken band scored 100%: five points from nominal, and the best of the
   three options. CRPS and the log score both ranked it last. Coverage
   punishes only the narrow failure, so it is not a calibration metric on
   its own -- which is what made this defect survive an audit that was
   already looking at calibration.

   It is a partial fix and the tests say so. 82.1% coverage is still short
   of 95%, because the held-out window is 2.21x harder than the training
   record and no block of the training period contains that information.
4. ~~**`coverage` is overloaded** across the two halves.~~ **Renamed.**
   `measured_coverage` on the simulation half is the fraction of
   observations falling inside a nominal 95% band. The forecast half's bare
   `coverage` was the fraction of (origin, lead) rows that had a verifying
   observation at all -- a different question, under a name differing from
   the other only by a prefix. A forecast row reading "coverage 0.84" looks
   like a badly calibrated interval and means a sixth of the horizon had
   nothing to be scored against.

   It is `rows_verified` now, with `rows_verified_by_lead` and the
   `holdout_` variants, through `forecasting.backtest`, both Guntersville
   producers and the lead plot's ribbon. The published `bench.json` was
   migrated in place rather than regenerated: a pure key rename, checked
   field by field -- **20,970 identical, 0 differences** -- because the
   numbers were never in question and re-running script 15 to change a
   spelling would have been theatre.

   The generic forecast half now carries `rows_verified` as well, which it
   never did. The figure existed only in the Guntersville exporter, so a
   manifest-driven project could not tell a model scored on 90% of its
   leads from one scored on all of them.

   ONE SENSE IS DELIBERATELY LEFT. `uses[<use>].coverage` records which
   declared metrics an axis could measure. It is keyed on a USE rather than
   a candidate, its only reader is called `axisCoverage`, and nothing reads
   `use.coverage.accuracy.inert` as an interval. Renaming it would also have
   desynced an example export that was running at the time -- a bad reason
   to rename something and a good reason to say so rather than leave it
   unmentioned.
5. ~~Simulation `vs_leader` is computed but not in the published
   `bench.json`.~~ **Wired.** `scripts/19_simulation_distinguishability.py`
   reads the held-out traces from `series.json`, runs the paired
   bootstrap and merges the verdict into the simulation half. The page
   now marks **28 of 42** compared candidates as not distinguishable from
   the leader (67%), with the effective sample size in the tooltip -- 8 to
   35 independent observations from 1,500 paired hours.

   That read **27 of 63 (43%)** until the leader stopped being chosen on
   the window the verdicts are measured on (review finding C5). Testing a
   winner on the evidence that crowned it manufactures distinctions, and
   the published 43% understated how much of the field is tied.

   Note this was never a re-run of script 11, as this list previously
   said — script 11 does not compute the verdict and never did. The claim
   went in unchecked and stood until someone tried it.

   The exported trace is decimated (every third hour), so the test runs
   on ~1,500 paired rows of 4,501. Checked rather than assumed: thinning
   it further flips 1 verdict of 62 at x2 and 2 of 63 at x3, the leader
   never changes, and **every flip runs distinguishable → tied**. Losing
   rows widens an interval, so decimation can call two models tied that
   the full record would separate; it cannot manufacture a distinction.
   That is the conservative direction for a claim that the evidence does
   not support an ordering.

6. ~~A manifest-driven project gets no forecast verdict.~~ **Wired.** The
   simulation half of `rashomon <manifest>` has marked ties since item 5;
   the forecast half had none, because only the Guntersville-specific
   `scripts/16_distinguishability.py` ever computed them. Any project
   using the framework's own runner got ties on one half and a bare
   ranking on the other -- and on the half whose effective sample size is
   by far the smaller, which is exactly where an unsupported ordering is
   likeliest (PORTING_NOTES 32: 240 issued forecasts carried about 18
   origins' worth of independent evidence).

   `uncertainty.leader_verdicts_by_origin` resamples WHOLE ORIGINS, with
   all their leads attached. Every lead in one issued forecast comes from
   a single fitted model reading a single state of the world, so one bad
   issue is one mistake and not sixty-one. Measured on a synthetic bench
   where 15% of issues go wrong across their whole horizon, grouping
   widens the interval **3.0x** against resampling leads independently;
   that factor is the finding, and it is the same one section 32 reports
   on the real record.

   Rows are PAIRED on (origin, valid_time) before anything is resampled,
   because the generic backtest lets each architecture drop the rows it
   personally cannot use. On the building example 2,839 of 2,856 origins
   survive the pairing, and the other 17 would have compared one model's
   hours against another's.

   The statistic is the pooled RMSE difference, which is what the
   forecast table beside it reports, rather than the simulation half's
   mean squared-error difference. Checked rather than argued: across 300
   synthetic benches straddling the tied/distinguishable boundary the two
   statistics never once disagreed on a verdict.

   `scripts/16` is left alone. It refits the top 20 Guntersville
   candidates from scratch rather than reading runs already in memory,
   and re-pointing it at the shared function would move published numbers
   that nothing has asked to move.

   Found while wiring it: `run_forecast` returned a bare `[]` on four
   paths while its caller unpacked two values. Three of those four are
   reachable, so a manifest whose record was too short for its horizon --
   or whose adapter declared a forecast archive it did not supply --
   crashed on `not enough values to unpack` instead of printing the
   message written for exactly that case.

7. ~~**The forecast half cannot score `auditability` at all.**~~ **Two of
   the three now measured.** The axis is no longer inert on the building
   example: `measured: [structural_transparency, reproducibility]`,
   `missing: [feature_attribution]`, and the 25% weight stays where the
   manifest put it instead of being redistributed.

   Neither of the two needed a fit. `protocols.ModelMetric` already provides
   for this -- a metric may declare `assigned_per_family` and be supplied as
   a constant per model card -- and both are judgements about the estimator
   family rather than measurements of a fitted object.

   AN ARCHITECTURE THAT FITS NOTHING GETS NOTHING FROM ITS CARD, and that
   restraint is the substance of the change rather than a caveat on it. The
   runner crossed every architecture with every learner, so
   `Ridge/persistence` and `Huber/persistence` both existed and were the same
   model: persistence ignores the learner, and on the building example all
   eleven such rows scored an identical 44.879 RMSE. Reading the card would
   have given one model eleven different auditability scores and credited a
   zero-parameter rule with Ridge's transparency. `n_models == 0` is the
   architecture saying it fits nothing; it may then DECLARE its own
   constants, and the example's `Persistence` does -- 1.0 and 1.0, a rule
   with no parameters to be opaque about and no randomness to reproduce.

   THE ELEVEN ROWS THEMSELVES ARE GONE (review finding M6). Blanking
   the axis stopped one model collecting eleven different auditability
   scores; it left one model collecting eleven ROWS, which is the same error
   one step earlier and the more expensive one, because the size of a
   Rashomon set is the quantity this method turns on.

   `feature_attribution` is still blank, on purpose. It needs a fitted model
   and a background sample, and a rolling-origin backtest has one fitted
   model per refit rather than one to interrogate. The last is a defensible
   choice and so is none; inventing a number is how an unmeasured quantity
   becomes a ranked one. `effective_dof` is unavailable for the same reason,
   so `structural_transparency` falls back to its own neutral thrift term
   and reflects the family alone -- comparable across the forecast half,
   which is where it is normalised, and not across halves.

   CORRECTION to this entry's first draft, which said Guntersville's
   `scripts/15` had the same gap and was being left alone. It does not and
   never did: all 64 published forecast candidates carry all three metrics.
   The gap was in the generic manifest path only. What script 15 has is a
   THIRD set of formulas for the same quantities, which is a drift problem
   rather than a missing one, and the claim went in unchecked because the
   generic path's silence looked like the whole story.

   One of its formulas was better than the framework's and has been moved
   there rather than flattened: transparency discounted by `n_models`,
   because an exactly-attributable learner replicated 384 times is not
   transparent in operation and nobody audits 384 fits.

8. ~~A model with no skill over the reference can win the ranking.~~
   **Gated.** Skill is clipped at zero upstream, so a candidate reading
   0.000 is not level with the reference -- it is no better, and possibly
   very much worse, and nothing downstream can tell those apart. The
   weighted score then ranks such a model on the strength of the axes it
   DOES score, and a zero-parameter baseline sweeps them: free to run, no
   dependencies, perfectly transparent.

   That is not hypothetical. Plain `Persistence` was the top row of the
   published forecast bench at 0.000 skill on both windows, and the
   appliances example opened with eight candidates at 0.000.

   `evaluation.accuracy_floor` is the bar a candidate must EXCEED, judged
   on the hold-out -- the same window the leader verdict is anchored on, so
   "eligible" and "tied with the leader" rest on the same evidence. The
   forecast half has no `holdout_` prefix and needs none: a rolling-origin
   backtest is out of sample at every origin. Default 0.0, the weakest bar
   that still means anything. Excluded candidates stay in the payload with
   `eligible` false, so their standing remains visible.

       bench                     pool   ranked   floored
       Guntersville simulation    416      235       181
       Guntersville forecast       64        6        58
       building simulation        132       75        57
       building forecast           22       11        11
       appliances simulation      132       24       108

   THE GATE HAD TO EXIST TWICE. The page re-ranks on every slider move and
   computes its own eligibility, ignoring the exporter's; Guntersville's
   `bench.json` carries no `overall_score` at all. A floor applied only in
   Python would have been undone by the first drag of a weight, and on the
   one bench that matters most it would never have applied.

   It was called `skill_floor` first. That name was already taken in the
   same payload by the REFERENCE's floor report from item 1 -- a different
   question entirely, and an object rather than a number. `Number({by,
   floor, scores, verdict})` is NaN, every comparison against NaN is false,
   and all 416 candidates were excluded without a word. The page rendered
   an empty table rather than raising, which is the failure mode worth
   remembering: a collision between two honest names cost nothing to write
   and would have cost a reader the whole bench.

   What the floor does not do is manufacture a good model. The appliances
   bench still tops out at 0.010 hold-out skill, and the honest reading of
   that page is that its weekday-hour reference is very hard to beat on
   this record.

9. ~~**The forecast half is not split, and its reference leaks.**~~
   **Both fixed.** Review finding C3, and the one that cost this audit its
   first clause.

   Every forecast candidate was ranked on all 2,839 origins -- training,
   selection and hold-out pooled -- and the best of 55 was then reported.
   The defence, held here and in the Guntersville scripts, was that a
   rolling-origin backtest is already out of sample at every origin. True,
   and beside the point: that protects ONE candidate's number and says
   nothing about taking the maximum of 55 noisy draws. Section 17 made this
   exact argument for the simulation half in September and the forecast
   half never inherited it.

   `forecasting.split_origins` now requires an origin's WHOLE horizon to
   verify inside its window, so the two windows share no observation. At a
   384 h horizon, membership by issue time alone let the last sixteen days
   of selection origins verify into the hold-out. It also gives the
   hold-out the upper bound it never had: origins were being scored to
   2024-09-27, past the 2024-09-15 date at which this project's own
   documentation calls the gage unusable.

   THE LEAK IS THE LARGER HALF. The learned reference was built from
   `analysis_time < SELECT_START`. A row's `analysis_time` is when the
   forecast was issued; its `valid_time` is the hour it verifies against,
   up to 384 h later. The table was therefore fitted on the first fortnight
   of the window it scored. The archive starts 2021-07-15 and the gage is
   out 2022-07 to 2022-10, so an early-July hour-of-year key had exactly
   ONE contributing year -- the leaked one:

       reference vs observation, first 384 h of the selection window
         filtered on analysis_time    RMSE 0.0138 degC
         filtered on valid_time       RMSE 0.4754 degC

   Skill is `1 - MSE/MSE_ref`, so a reference with no error deflates skill
   for every candidate alike -- wrong but even-handed. `DampedPersistence`
   is BUILT from the same callable, so on those rows one of the bench's two
   baselines was being handed the observation. A leak in the scale is a
   bias; a leak in a candidate is a result.

   What the correction did NOT do is overturn the paper's awkward finding.
   The leader's margin over damped persistence moved from 0.005 to 0.274
   degC -- a factor of fifty, in the baseline's disfavour -- and the paired
   bootstrap still cannot separate them: `+0.111 [-0.072, +0.301]`,
   INDISTINGUISHABLE, with 16 of 19 compared candidates tied. Flat
   persistence remains separable at `+0.500 [+0.297, +0.658]`. The point
   estimate moved fiftyfold and the verdict did not, which is the argument
   for reporting the interval rather than the margin (PORTING_NOTES 36).

10. ~~**"Not measured" and "measured at nothing" are the same value.**~~
   **Separated.** Review finding H1. Both maintainability ratio metrics
   returned NaN when their denominator was not positive, and NaN is an
   abstention: the axis average renormalises over the metrics a candidate
   carries, so the score is redistributed onto whatever is left. A model
   that failed completely was handed that redistribution as a reward.

       NaN  =  we did not look
       0.0  =  we looked, and the answer is none

   The threshold is `MIN_INITIAL_SKILL = 0.05`, not zero. A sign check
   alone left the appliances bench's entire top eight untouched -- every
   one had a first-month skill fractionally above zero and a drift score
   fractionally below one. A denominator of 0.004 does not make a ratio
   meaningful, it makes it loud. The sign guard stays separate and is not
   reachable by a caller; they are different checks, and
   `min_initial_skill=-1.0` used to raise ZeroDivisionError.

   A THIRD PATH THE FINDING DID NOT NAME. `drift_robustness` built its own
   hour-of-year climatology while every accuracy metric on the same
   candidate scored against the manifest's declared reference. Two axes,
   two baselines, documented nowhere. On the appliances bench the top
   candidate held `level_skill` 0.001 against the declared weekday-hour
   profile and `drift_robustness` exactly 1.000 against the climatology
   built inside the metric. Four and a half months is not enough year for
   an hour-of-year key, so beating it was easy, retaining that was easy,
   and the maintainability axis paid for both. The metric now takes
   `ref_fn`; `scripts/11` was not passing it and was silently relying on
   the fallback, which is how the reservoir bench acquired the defect
   without anyone choosing it.

   MEASURED ON THE PUBLISHED RESERVOIR BENCH, regenerated against the
   payload it replaced:

       simulation half, 416 candidates   NaN before   NaN after
       drift_robustness                     193            0
       input_loss_robustness                161            0

   Every one of the 193 new values is exactly 0.0000, and every one of the
   161 likewise -- min, median and max all zero on both metrics. Forty-six
   per cent of the field was abstaining from a metric whose honest answer
   was the worst score available. Accuracy is identical for all 416
   candidates to the stored precision, which is the control.

   IT MOVED THE RESERVOIR RANKING ALMOST NOT AT ALL, and that is the part
   worth recording. Top ten identical, same order, same scores to four
   decimals; 220 of 255 ranked candidates unmoved; every mover below rank
   216. Of the 193 newly measured, 161 were ALREADY excluded by item 8's
   accuracy floor and only 32 reach the ranking. The two gates overlap by
   luck, not design -- one asks "is it better than the reference?" and the
   other "does it stay that way?" -- and on the appliances bench they do
   not overlap, which is where the finding bites. A defect can be real,
   large and measurable in the payload while leaving the headline
   unchanged; regenerating and diffing is the only way to learn which kind
   you have.

11. ~~**The sensor-burden axis counts columns, not sensors.**~~ **Fixed.**
   Review finding H2: every moving-average variant was charged double, so
   `with_badge+ma24r` was billed ten sensors for five. The finding names
   two causes; there were three, and fixing either named one alone would
   have changed nothing.

   First, the registry described a protocol the plugin does not satisfy.
   `distinct_sensors` was declared `kind: "model"` -- `f(model, X, y, ref)`
   -- and it has never seen a model. Nothing could call it generically and
   nothing did. All three shipped manifests declare it; none ever ran it. A
   calling convention nothing honours is a comment. There is now a fifth
   kind, `features`, and third-party plugins get the same door.

   Second, the fold was aimed at a name nothing carries. It stripped a bare
   `_ma`; the transform has written `_ma24r`, `_ma168r` for as long as it
   has existed. Wired up exactly as it was, it would have folded nothing on
   any bench here.

   Third, there was no record of provenance. `expand` knows which column it
   computed from which sensor and discarded it; it now records
   `feature_origins`, and the runner offers that map to any `features`
   metric that asks for it by name.

   A RECORD AND A NAMING CONVENTION ARE NOT THE SAME EVIDENCE. Passing
   `origins` -- even an EMPTY map -- switches the name rule off entirely. A
   site may genuinely own a sensor called `pump_ma12r`, and folding it into
   a `pump` that does not exist invents a saving on the axis an operator
   reads as money. Where a record exists it is authoritative because it is
   a fact about what this code did; where none exists the convention is a
   guess, labelled as one.

       building, with_badge+ma24r      10 -> 5   (the reviewer's example)
       building, all+ma*               14 -> 7
       appliances, indoor_decoys+ma*   52 -> 26
       appliances, indoor_only+ma*     36 -> 18

   Eight of twelve feature sets change on each example bench; the four
   unsmoothed sets are untouched, as they should be. The reservoir and
   forecast halves do not move at all -- 0 of 416 and 0 of 55 -- because no
   reservoir column name matches the fold, which is what made it safe to
   land while a regeneration was running.

   `dependency_surface` is the only metric here normalised against the pool
   rather than a native [0,1] scale, so halving a count does not halve a
   score; it rescales every candidate's burden. Ranking consequences are
   recorded with the example benches.

   FOUND BY THE FIX, NOT BY THE REVIEW: the tuple of valid metric kinds
   lived in three places -- the resolver, `tests/test_manifests.py` and
   `framework/verify_examples.py`. Adding one kind broke the two nobody was
   looking at. It is `registry.METRIC_KINDS` now and all three read it.

12. ~~**The runner never builds a Rashomon set.**~~ **Built.** Review
   finding C1, and the one this document should be most uncomfortable
   about: section 5 above is titled "Rashomon construction — sound", and
   the general runner was not constructing one at all.

   `cli.py` did not import `rashomon.sets`. Every candidate was fitted,
   every candidate was ranked, and `evaluation.acceptance` travelled
   straight to the export payload and the page header, where it rendered as
   a requirement that had been applied. On the shipped appliances manifest
   no candidate came within reach of the declared 4,900 Wh^2 -- the best is
   about 8,300 -- and all 132 were ranked beneath a header announcing the
   threshold every one of them missed. A number shown beside a leaderboard
   it did not filter is worse than an absent one; the reader cannot tell
   which it is.

   Section 5 was not wrong about what it examined. `sets.rashomon_set`
   anchors to the best model in the pool, `R = { f : L(f) <= L(f_hat) +
   eps }`, and that function is correct and tested. What nothing examined
   was whether the runner called it. The audit checked the object and not
   its use, which is the same shape of error as the leakage probes in
   section 1.

   `sets.acceptance_set` is the operational form -- anchored to the DOMAIN
   requirement, which is what a manifest declares and what this project's
   own module docstring argues for. The distinction bites exactly when the
   pool is bad: a pool-anchored tolerance always returns a non-empty set
   however poor the best model is, and a domain-anchored one can return
   nothing. On the appliances bench nothing is the correct answer.

   AN EMPTY SET IS REPORTED, NOT ENFORCED. When no candidate meets the
   threshold the report says so loudly and nothing is marked ineligible,
   because excluding all 132 rows leaves an empty table that reads as a
   broken page rather than as the finding. `|R(F)|/|F|` goes in the report
   whenever the gate applies -- the quantity the whole selection argument
   turns on, and one the general runner had never computed.

   Like item 8's floor, the gate had to exist twice: the page recomputes
   eligibility on every slider move, so a Python-only gate is undone by the
   first drag of a weight. The page honours the exporter's `applied` flag
   rather than re-deciding the empty case.

   ONE THRESHOLD WAS LOWERED, AND IT WAS A JUDGEMENT CALL. The building
   example declared `acceptance: 64.0`, set when its synthetic load was
   fully explained by weather and a fixed weekly schedule. It is not any
   more -- headcount now departs from the published schedule day by day and
   only the door badge measures that. Of 132 candidates, 64.0 admits six,
   and all six carry `badge_count`: switching the gate on at that level
   would hand the bench to the trap model by arithmetic and leave the three
   axes nothing to decide, which is the opposite of the example's purpose.
   It is now 100.0, the smallest round value the best badge-free candidate
   clears, which still rejects 112 of 132 and the entire `weather_only`
   family. Recorded here rather than buried in a YAML comment because it is
   the only number in this response that moved on account of what it would
   otherwise have shown.

13. ~~**Thirteen documentation claims that no longer hold.**~~ **Fixed.**
   Review's documentation block. Individually small, and the reviewer
   graded them low; together they are the part of the project a reader
   meets first.

   They split cleanly in two.

   MOST WERE PROSE THAT OUTLIVED ITS CODE. The README and the CLI both
   carried a scope note saying the bootstrap, the forecast half and the
   dashboard export were reservoir-only and that the forecast half "is not
   in the manifest schema at all". All three run from the manifest; the
   schema has had a `forecast:` block for some time. The same note said the
   runner ranks on the held-out window, which is the defect item 8 fixed.
   Four claims in two sentences, each true when written. A scope note is
   the first thing a reader believes and the last thing anyone updates.

   Likewise: the runner was named `run_manifest.py` in four places and has
   never existed under that name (it is `src/rashomon/cli.py`); the
   building example was advertised as running "in under a minute" against
   **1 h 57 min** measured, the minute being the manifest check that fits
   nothing; and the README's "the axes are never hard-coded" was true of
   the loader, the scoring, the ranking and the page, and false of exactly
   two reservoir-project artefacts -- `taxonomy_plot.py` and
   `dashboard/tools/rank.js`, which both name `accuracy` /
   `maintainability` / `interpretability` outright.

   TWO WERE A CLAIM ABOUT METHOD, WHICH IS WORSE THAN A STALE NUMBER. The
   building example's reference was called `same_hour_last_week` and
   documented as "this hour, one week ago". It contains no lookback and
   never has: it keys on `dayofweek * 24 + hour` and averages every
   training row in the cell. That is, line for line, the appliances
   example's `weekday_hour_profile` -- and the examples README's comparison
   table listed the two side by side as different reference choices, in the
   row whose whole purpose is to show the manifest making that choice
   explicit. Two examples were presented as independent evidence while
   making the same decision. It is now `weekday_hour_mean` in both places,
   and a test fails if they ever diverge without the docs following.

   Separately, `scoring.crps_skill` said its baseline used "the training
   residual spread" and measured it on the scored window. The reference
   gets an in-sample fit the model is denied, so CRPS skill reported here
   is CONSERVATIVE -- the bias runs against the model and cannot flatter a
   candidate -- and a probe found it moved no published number. The comment
   now says what the code does. Making the reference out-of-sample would
   move every CRPS figure in the paper and is a decision to take on
   purpose, not a comment to quietly correct in the other direction.

   FOUR WERE MECHANICAL, and a machine would have caught each the day it
   broke. `tests/test_documentation_claims.py` now does.

   The sharpest: `dashboard/src/index.html` lists its JavaScript modules by
   hand and had drifted **four behind** the directory --
   `55-ternary.js`, `56-series.js`, `57-leadplot.js`, `58-export.js`.
   `build.py` globs the directory, so the BUILT page was always correct and
   only the page a developer looks at was broken. A defect that cannot
   reach the published artefact is one nobody is forced to fix.

   Also: `fetch_data.py` was headed "Checked rather than trusted" above a
   SHA-256 it computed, printed and discarded -- a substituted file of the
   same length passed, since only the byte and row counts were ever
   compared. The digest is now declared and checked. And script 12's
   `KNOWN_DIFFERENCES` described two Python/JavaScript divergences that the
   "not measured" fix (item 10) had already resolved on both sides; a list
   of known differences that is not reread is worse than no list, because
   it is believed.

   FIXED 2026-12-17. The appliances example's two result tables predated
   the ranking fix and carried a notice saying so rather than being deleted
   or refreshed from a run that had not happened. That run has happened.
   The held-out RMSEs barely moved -- the reference is 89.6 Wh in both --
   because the ranking fix changed which window the RANKING reads, not what
   the held-out window scores. The axis scores moved a great deal, because
   the metric repairs landed between the two runs. Both tables are now the
   measured ones, and the run added a result the old text could not carry:
   at the declared acceptance of 4,900 Wh the best candidate reaches 9,172,
   so that example's Rashomon set is EMPTY.

   The R originals' own assumptions -- three mutually incompatible
   `setwd` paths under the author's home, and `num_var <- ncol(train_sim)-3`
   with the comment "maximum value without errors in any resamples", a
   constant tuned to one dataset -- are now recorded in PORTING_NOTES
   section 40. They are not defects in the study's results. They are
   defects in its reproducibility, which is the property a port exists to
   supply.

14. ~~**A declared branch that no adapter could answer.**~~ **Fixed.**
   Review finding M7, and the second defect in this response whose defining
   property is that nothing failed.

   The reservoir manifest has declared `forecast.inputs.source: adapter`
   since the first commit carrying a forecast block. That tells the runner
   to call `forecast_frame()` on the datasource. `TaildeckSource` had no
   such method, and -- the part that let it survive -- neither did the
   `DataSource` protocol, so there was no contract for an adapter author to
   satisfy and no conforming adapter that could have answered. The runner
   printed one line and returned. The forecast half of the shipped
   reservoir manifest scored **0 of 24 candidates** for the life of the
   file, while the manifest parsed, the schema validated it and
   `verify_examples.py` reported all three examples holding together.

   Section 6 called reproducibility sound, and was not wrong about what it
   examined: the runs it checked were runs that happened. It did not ask
   whether a declared half of a manifest produced any run at all. That is
   the same shape of error as item 12 -- checking an object and not its use.

   THREE FURTHER DEFECTS SAT BETWEEN THE MANIFEST AND THE FIRST SCORED ROW,
   none of them the review's finding.

   `describe()` returned the literal `synthetic: False` -- a claim about
   the contents of four configured paths that the adapter never reads. A
   plausible stand-in written to those filenames loads identically and
   would have been published as the TVA gage record. It is now whatever the
   caller declared, `None` when nobody did, with a SHA-256 per file beside
   it. The digest proves nothing about authenticity and is not meant to; it
   makes a substitution visible afterwards, which is what separates a claim
   from a checkable one.

   `adapter_params: {root: data/}` was passed by the manifest, stored and
   ignored, beneath a comment promising that an unhonourable root would be
   reported rather than quietly dropped. It was not reported and not
   recorded -- `describe()` never mentioned it. Every path comes from
   `RASHOMON_DATA_ROOT`, read once at import, so there was no root to
   honour; one is now fatal rather than ornamental.

   `cli.run_forecast` never passed `score_columns` to `backtest`, so each
   architecture was scored on the rows it personally could use. `backtest`'s
   docstring records the cost it was written to warn about: the recursive
   family scored 9% more rows than the anchored one, those rows were
   easier, and the common set moved its RMSE from 1.555 to 1.594 while
   every anchored model stayed put. Scripts 15 and 16 pass it; the runner
   every manifest goes through did not. It moves no shipped number, because
   both examples declare identical `needs_columns` -- it decides the next
   manifest that mixes two that do not, which is the only moment the defect
   was ever visible.

   `tests/test_adapter_forecast_contract.py` probes all four. A reversion
   control over ten mechanisms failed a distinct non-empty probe set for
   each; full detail in PORTING_NOTES section 41.

15. ~~**A recursive forecast seeded from after its own issue time.**~~ **Fixed.**
   Review finding C2. `roll_within_origin` started each trajectory from the
   first issued row's observed target. `RW` is undefined at lead 0, so those
   rows are dropped and the smallest surviving lead is 3: the seed was the
   truth three hours AFTER issue. The review's probe is decisive -- +5 degC
   on the lead-3 observation alone moved autoregressive forecasts by up to
   3.3 degC and persistence not at all; lead-3 RMSE was 0.078 with the leak
   and 0.282 without.

   The seed is now `anchor_obs`, the reading at the origin's own
   `analysis_time`, which four other architectures already used. Fixed at the
   root rather than by passing `initial=`, because the bias corrector also
   predicts recursively across many origins, where one scalar cannot serve.

   23 of 55 candidates move and every one is recursive; across 25 scored
   fields no non-recursive candidate changes at all. Neither leader changes.
   The leader's lead-3 RMSE goes 0.1304 -> 0.1477 and is bought back beyond
   lead 24.

   The leakage probe could not have found this: permutation destroys the
   ordering that makes a look-ahead leak one, and `test_leakage.py` already
   said so in a test named for the blind spot. The regression tests sit
   directly beneath it.

16. ~~**Verdicts were over-confident, and the leader was tested on the
   evidence that crowned it.**~~ **Fixed.** Review finding C5. Item 5 above
   records the headline consequence -- 43% tied became 67% once the leader
   stopped being chosen on the hold-out. Three mechanisms sat underneath it.

   Selection and inference on one sample ran at **36% false
   "distinguishable" against a nominal 5%** on a null of thirty equal
   candidates; pre-specifying the leader gives 7%.

   `level_skill` is clipped at zero, so on a bench beaten by its own
   reference every candidate scored 0 and `idxmax` returned the first row --
   a leader chosen by table order. It is picked by raw RMSE now.

   The review prescribed a block-length floor of 10. Measured against the
   null that floor is inert (10.0% at floors 1, 2, 3 and 5; 10.6% at 10), so
   it was not the defect. The lag-1 block estimator was: `-1/log|a1|` assumes
   AR(1) decay, the difference of two error series has a slower tail, and the
   forecast half ran at a block of 2.5 against a correlation time of 5.1.
   Geyer's integrated autocorrelation time takes it from **48% to 10%**
   alone. A prescribed fix that measurement does not support is not applied
   here on the grounds that it is harmless -- applied to row-level
   resampling that floor would have quietly repaired a framing the bench
   exists to contrast against.

   NOT FIXED, STATED. These intervals run at about 10% on 4,000 paired hours
   rather than 5%. That is a small-sample property of the block bootstrap,
   not a second defect, and a reader taking a "tied" verdict off this bench
   should know the interval behaves like a 90% one.

   **Which way it leans, since "behaves like a 90% one" does not say.** A
   test running at 10% against a nominal 5% separates candidates MORE often
   than it should. So every count of the form "22 of 35 are not
   distinguishable from the leader" is an UNDERSTATEMENT: the true tied
   fraction is higher than the one reported. The error runs against this
   work's own claim, which is the only direction a residual one should run
   in an argument that the evidence does not support an ordering. It is
   left uncalibrated deliberately -- tuning the nominal level until the
   empirical rate hit 5% would make every such count larger, and a reader
   can accept these numbers without having to trust that tuning.

17. ~~**Three reservoir paths selected on the test set.**~~ **Fixed.**
   Review finding C6, and the deepest of the selection defects.
   `framework.evaluate_candidates` wrote TEST MSE into `loss` -- the column
   `rashomon_set`, `pareto_front`, `rashomon_curve` and `apply_goals` all
   read. Rashomon membership, the moving-average window, the feature set and
   the ranking were all decided on the block the winner was reported on, and
   `autosearch.py` printed "test block never used for any choice" while doing
   it. Script 03 repeated it in its own code, 04/06/07 inherited it, and
   script 10 had no select block at all.

   `loss` is the select loss everywhere now; the test block enters once, as
   `holdout_mse`. Trailing edges are embargoed per transformation, sized by a
   step function plus `INTERP_MAXGAP` since `na_approx` interpolates
   bidirectionally; leading edges are left alone, because looking back into
   the previous partition is what a deployed model does.

   THE COST, MEASURED. The Rashomon set goes 160 -> 166 of 256, the
   recommendation changes model, and reported test RMSE goes **0.7251 ->
   0.7803 degC**. Of the winner's +0.393 select-to-test rise, the median
   candidate rises +0.292, so only **+0.101 is the winner's curse** --
   reporting the whole rise as selection bias would overstate it nearly
   fourfold. The three standard goals used to choose one model and now choose
   three: `loss` carries 25-70% of every goal's weight, and a test-set argmin
   dominates every other axis.

   TWO PUBLISHED RESULTS DID NOT SURVIVE. The parsimony headline -- ten depth
   temperatures beating the 23-variable expert set 0.725 to 0.765 -- was an
   artefact; on select the expert set wins by 0.096 and on hold-out they tie
   to three decimals. GPR is not the Pareto sweet spot; PCR is simpler and
   better on select, and GPR won only where it was not judged. What survives:
   the depth string is necessary and the reservoir variables buy nothing.

   Permutation could not see this either -- the leak is not in the data but
   in which number was ranked on -- so the probe runs the same search against
   two different test blocks and requires every deciding column to come out
   bit-identical.

18. ~~**The building example's trap model won the bench built to reject
   it.**~~ **Fixed.** Review finding C4. The example exists to show that the
   most accurate model is sometimes the wrong one, and two things had to hold
   for the demonstration to mean anything. Neither did.

   `badge_count` was `180 * occupied + noise`, a noisy copy of a column in
   the same feature set, so it added no information and the 0.318-against-
   0.315 accuracy gap was noise read as a result. And its break was dated
   2023-10-01, inside the HELD-OUT window, while `drift_robustness` is
   measured on the window the ranking reads. Every ranked row saw an intact
   sensor, drift was identical to five decimals (0.99655 both ways), and
   `ExtraTrees - with_badge` won 132 candidates -- doubling its error on
   hold-out, 5.61 against 2.87 kW RMSE.

   The example's prose asserted both properties confidently, which is why
   this needed measuring rather than reading. `tests/test_building_example.py`
   now measures both. The `sources.py` result table matched the run only as
   hold-out family means while the ranking reads selection, so it is restated
   from an actual run; the acceptance threshold that moved with it is
   recorded in PORTING_NOTES 39.4 as a judgement call.

19. ~~**Eight manifest settings that were parsed and never read.**~~ **Fixed.**
   Review finding H3. Metric `weight:`, builtin metric `params:`,
   `common_rows`, `valid_range`, `gap_policy`, `bootstrap.unit`, a top-level
   `reference:` whose `builtin:` prefix silently became climatology, and a
   window order compared as date STRINGS.

   Inert configuration is worse than absent configuration, because it looks
   like a control that has been used: set `weight: 2.0` on a metric, watch
   the run finish, and nothing says the weight did not apply.

   One is sharper than the rest. Builtin `params:` had never matched a
   signature, so routing them through unchanged would have raised on all
   three shipped examples -- the setting was not merely ignored, it had never
   been capable of working, which is only possible if nobody had tried it.
   `shape_skill window_hours: 24` ran as 168 rows.

20. ~~**Three axis scores invented for quantities nobody measured.**~~
   **Fixed.** Review findings H4, H5 and H7 -- item 10's disease, recurring
   three times after item 10 was fixed.

   `interval_calibration` scored coverage at ONE nominal level, which cannot
   see past the point where a band covers everything. A band 2x too wide and
   one 1000x too wide both scored **0.947**, because the whole over-wide
   failure mode had to fit in the 0.05 above a nominal 0.95 -- so a band
   1000x too wide beat one 20% too narrow at 0.929. The useless band
   outranked the merely wrong one. It is now the mean absolute distance
   between the coverage curve and the diagonal across nineteen levels.

   `structural_transparency` substituted 0.5 when effective dof was
   unavailable, which was worth more than any thrift a real model could earn:
   **every SVR-linear scored 0.80 against an OLS fit's 0.60.** Not knowing
   outranked knowing, on the axis that measures legibility. The linear GP's
   dof also omitted the intercept, and reading the declared `var` instead of
   the fitted `var_` crashed a maximum-likelihood GP outright.

   `predict_with_missing` reported an sd out by up to **80%** against Monte
   Carlo -- five times too narrow marginalising over the prior, half again
   too wide marginalising conditionally -- through three independent errors,
   all in the variance. No published score moves, because
   `input_loss_robustness` takes the mean and discards the sd. That is
   precisely why it survived: the only consumer looked at the part that was
   right.

21. ~~**Two R-parity defects in the layer that exists to not diverge.**~~
   **Fixed.** Review findings H6 and H8.

   `na_approx(rule=2, maxgap=...)` masked and then filled, where zoo fills
   and then masks. `rule=2` does not "only extend the ends" as the comment
   claimed; it fills every remaining NA, so the long interior runs `maxgap`
   had just protected were refilled with the last value held flat. On the
   real record every depth column came back with **zero NaN and flat runs up
   to 600 rows** -- a three-week sensor outage delivered as a constant
   temperature indistinguishable from a reading.

   kernlab, when ANY training column is constant, stops scaling every column
   and y: `scale <- rep(FALSE, ncol(x))`. The port read the rule as skipping
   the offending column. So the GP lost its intercept and the SVR's epsilon
   and C acted on raw degC, and **5 of 8 feature sets differed from R** -- GP
   test RMSE by up to 0.25 degC, SVM by up to 1.0 degC. Pinned twice: the
   behaviour the rule implies, and the numbers kernlab 0.9.33 actually
   produced under R 4.6.2.

   **The open question attached to this is now answered: yes.** The review
   asked whether the original R run met the rule -- in which case the
   thesis's own figures came from the unscaled model -- and judged it
   unanswerable without the R logs, which are not here. It decomposes into
   three things that are. A spill column reaches the predictors
   (`TW ~ .` at `GuntersvillePrediction.R:483` and `:490`; expert selection
   drops `WHLA1_QS` and keeps `GVDA1_QS`). The slices are ROLLING 360-row
   windows, not expanding ones (`PRED_BEST_FIXED_WINDOW = True`), which is
   what lets the condition recur. And spill is constant over **72.1%** of
   those windows for `WHLA1_QS` and **44.9%** for `GVDA1_QS` on the
   thesis-era record, with flat runs of 419 and 314 days against a 360-row
   window. So the rule fired, for most resamples on the full predictor set.
   `gaussprLinear` is the clean case; `svmLinear` carries caret's own
   `preProcess="scale"` and is exposed differently. PORTING_NOTES 58,
   `tests/test_h8_thesis_exposure.py`.

22. ~~**A fresh clone could not run the tests, the documented date format
   loaded nothing, and six scripts were broken.**~~ **Fixed.** Review
   findings M1, M2 and M3. None changes a result; all three decide whether
   anyone else can run this.

   `SystemExit` derives from `BaseException`, not `Exception` -- precisely so
   `except Exception` cannot swallow a process exit. Both guards written to
   make a dataless clone degrade gracefully used `except Exception`, so a
   fresh clone opened with three red tests and `verify_examples.py` died on
   the first example while printing a message recommending the other two.

   `docs/DATA.md` documented `M/D/YYYY H:MM`; the parser wanted a two-digit
   year and coerced failures, so a file built to the page loaded **0 of 7,907
   rows** silently. The code was right about the record; the page was wrong,
   and `errors="coerce"` made the two indistinguishable. Format mismatches are
   reported now; nonexistent local times stay silent, because the R scripts
   rely on them.

   Of six broken scripts, three were already fixed; `tune.py` imported a
   module deleted months earlier and survived only as a stale `.pyc`,
   `check_preprocess_parity.py` printed MISMATCH and exited 0, and script
   18's template was swallowed by `*.docx` in `.gitignore` and never
   committed -- fixed with an exception to the rule AND by making the
   script run without a template it cannot ship, since the document
   belongs to someone else. These are pinned by CLASS -- imports must resolve, every script
   writing to `OUTPUT_DIR` must create it -- which is what would have caught
   all three.

23. ~~**Forecast mechanics: an uneven grid, skipped refits, and a design
   chosen from one month.**~~ **Fixed.** Review finding M4. Three defects of
   one shape: a quantity the caller asked for, quietly delivered as something
   else, and reported back as the asked-for value.

   Origins were spaced by `t.hour % interval == 0`, which restarts at
   midnight -- an even grid only when the interval divides 24. A 7-hour
   cadence ran with a 3-hour gap once a day; every interval above 24 h
   collapsed to daily. Refits were chosen by POSITION, so a refit due at an
   origin that dropped out waited for the next multiple: with periodic
   dropouts they stop entirely, measured at **one fit covering all 164
   remaining origins** while the result still reported a four-origin cadence.

   And script 14 chose the forecast design from `origins[:cap]`, the earliest
   origins -- **120 of 943 eligible, 29 days of one season** against 235 days
   available. The published design and the figures quoted for it rest on that
   slice; re-measuring on the full archive is in progress and the
   `comparison_set` docstring is not to be quoted until it lands.

24. ~~**Three silent daylight-saving defects.**~~ **Fixed, or reported where
   fixing would change the study.** Review finding M5.

   `rcompat.mdy_hm` took the FIRST pass through the repeated autumn hour and
   its docstring asserted that was lubridate's choice. It is the second,
   verified against lubridate 1.9.5: one hour, one row per autumn, inside the
   one module whose job is to not diverge.

   A repeated hour then multiplies through `merge_sources`' three inner
   joins -- 2 -> 4 -> 8 -> 16 rows at one timestamp, verified in R as 4 rows
   in and 18 out. That is what the original analysis did, so it is kept and
   reported rather than quietly corrected.

   The appliances spring-forward hour was stacked rather than dropped: six
   nonexistent labels mapped onto 03:00 where a real row already sat, giving
   19,735 rows across 19,729 timestamps under a docstring calling the
   ten-minute step unbroken. The zone was checked rather than assumed -- a
   24-hour harmonic moves the daily temperature peak by 0.32 h across the
   transition under Europe/Brussels, against 0.69 h under a fixed UTC+1.
   The sun does not move an hour in a day.

25. ~~**Two acceptance thresholds, so two Rashomon sets.**~~ **Fixed.**
   Review finding M8. `cfg.MSE_ACCEPTANCE` is 1.5 degC^2, the study's own
   criterion and the one the R original filters on; the manifest said 1.0,
   and had since the first commit. Six scripts read the constant and the
   manifest runner read the manifest, so one record produced two Rashomon
   sets -- **166 of 256 candidates against 160** -- and the dashboard
   published the narrower one. Neither number was wrong anywhere it was read,
   which is the characteristic cost of writing a constant twice.

   YAML cannot read a Python constant, so the two declarations cannot be
   collapsed; a test holds them together and also forbids any script
   re-typing the value as a literal.

   A COINCIDENCE WORTH NAMING. 160 and 166 of 256 appear twice in this
   response for unrelated reasons: item 17 moves 160 -> 166 by ranking on
   select with the threshold held at 1.5 throughout, and this item moves
   160 -> 166 by changing the threshold from 1.0 to 1.5 on one ranking. An
   earlier draft cited the first as corroboration for the second. It is not;
   the agreement is arithmetic coincidence, and treating it as confirmation
   would have been exactly the kind of false check this response keeps
   finding. Section 5's dependent counts were measured at 1.0 and were
   marked pending rather than rescaled, which was the right call: re-measured
   at 1.5 they are 44 / 0 / 3 of 47, and rescaling the old 40 / 11 / 1 would
   have produced neither those numbers nor an honest account of why.

26. ~~**A forecast design chosen from six days, and a correction that
   corrected nothing.**~~ **Fixed, and one claim retracted.**
   Not a review finding -- a consequence of fixing one. M4 showed script 14
   took the EARLIEST origins, so the shipped training window and retraining
   cadence came from at most 24 origins at the front of the archive. Re-run
   on **237 origins spread 2021-10-04 to 2024-09-24, 120 cells, 9 h 04 m**,
   the window answer reverses: 1536 h was not "best for every architecture,
   by a wide margin", it was the **worst of the five windows tried, for every
   architecture**. `TRAIN_WINDOW_HOURS` moves 1536 -> None; `autoregressive`
   goes 2.188 -> 1.040 degC, `single+anchor` 2.106 -> 1.618. The cadence
   held: `refit_every` 12 beats 36 and 108 for seven of eight architectures,
   so that constant is unchanged but is now measured rather than assumed.

   Two docstring claims re-sourced on the same origins. The anchor is worth
   **4.59 -> 1.62 degC** like for like, not "2.60 -> 0.71", against a 0.05
   degC spread across designs differing by 384x in model count.
   `OriginAnchored` and `single+anchor` agree to **0.000e+00** in RMSE, MAE
   and bias over 28,725 rows -- a structural identity, where the old evidence
   ("both scored 0.706") was three digits on 24 origins.

   ONE CLAIM RETRACTED. `AutoregressiveSampled` presented scheduled sampling
   as the correction for exposure bias. It degrades monotonically in the
   schedule (teacher forcing 1.0 / 0.5 / 0.0 -> RMSE 1.040 / 6.348 / 6.842)
   and is worse at **every** lead, not on average: 0.496 against 4.905 at 24
   hours. The sampled models go nearly flat with a +1.2 to +1.5 degC standing
   bias, which is a model that has stopped using the lag rather than one that
   has learned to absorb its own error. Both variants stay, relabelled as the
   measured counter-example. The premise fails before the method does --
   teacher forcing is not a liability on a series with 0.998 lag correlation
   at 24 hours.

   A SECOND DIAGNOSIS WITHDRAWN. `DampedPersistence` blamed its internal
   climatology on the 1536-hour cap giving "roughly one sample per
   day-of-year". With the cap gone it still scores 5.764 against
   persistence's 1.687, so the explanation was incomplete. The docstring now
   reports the measurement and says the root cause is not established,
   instead of repeating a cause the measurement contradicts.

   WHAT IT COSTS TO BELIEVE. Lead resolution -- the axis this bench exists to
   sweep -- is the choice that does not matter. Five anchored direct designs
   spanning 384x in model count land inside 0.05 degC of each other and
   within 0.07 degC of holding the gage flat. What moves the number is the
   anchor (2.98), recursion (0.58) and the refit cadence (0.71 to 3.96).
   PORTING_NOTES section 54 has the full tables; 54.6 checks the three
   predictions section 21.5 made from synthetic data, two of which survived.

27. ~~**A leader comparison that could only point one way.**~~ **Fixed.**
   Found in the regeneration's output rather than looked for.

   Script 16 and the page both captioned any candidate the interval
   separated from the leader as *worse* than it. `delta_vs_leader` is
   candidate minus leader in both halves, so the sign was always there;
   neither renderer read it. The caption was correct for as long as the
   leader was crowned on the block it was then measured on, where nothing
   could come out ahead -- review findings C5 and C6 ended that, and the
   caption outlived the condition that made it true.

   The regenerated forecast half is the case: the leader by select RMSE is
   `Huber/autoregressive` at 0.628, and on the hold-out three candidates
   beat it **0.8924 against 1.0919, a delta of -0.199 with a 95% interval of
   [-0.266, -0.164]**. All three printed as "worse than leader". On the page
   they got no badge at all, under a comment reading *"clearly behind; the
   RMSE says so"* -- and the RMSE column is ordered on the select window,
   so it does not say so.

   The simulation half carries it as well, which no printed output showed
   because script 19 captions nothing: two of its thirty-six compared
   candidates are ahead of the leader, by 0.097 and 0.100. Five candidates
   across the two halves beat the model the page ranks first, and the page
   marked none of them.

   **No stored number moves.** `vs_leader` already carried the right delta,
   interval and flag; the defect was entirely in how two renderers read a
   field that was correct. The bench was not re-scored.

   What the corrected reading says is worth stating plainly, because it is
   the thesis's own argument arriving unprompted: of nineteen candidates
   compared with the leader, **three are ahead of it, one is
   indistinguishable from it -- `DampedPersistence`, which fits nothing --
   and fifteen are behind.** Honest selection picked a leader the hold-out
   then contradicted. That is the selection rule working on a record whose
   effective sample size is a small fraction of its row count, not a defect
   in it.

## A note on the audit itself

Four of the findings above were corrections to work done earlier in this
same effort, and two were corrections to the audit's own first answers. The
78% figure, the leakage probe that could not detect a planted leak, a fix
applied one layer above where the value was invented, and the exporter and
dashboard ranking the same candidates differently — each looked right until
it was measured. That is the argument for measuring rather than reading.
