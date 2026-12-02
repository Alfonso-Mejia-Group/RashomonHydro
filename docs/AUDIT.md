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

The headline: **no leak was found, the statistics are sound, and the two
real defects were both the same mistake** — a plausible number standing in
for a missing one.

---

## 1. Leakage — nothing found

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

**Open, not fixed:** `coverage` means two different things in one payload —
interval calibration in the simulation half, row completeness in the
forecast half.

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

---

## 5. Rashomon construction — sound

The acceptance criterion is MSE ≤ 1.0 °C² (RMSE ≤ 1.0). Of 51 candidates
carrying intervals, 40 are inside, 11 outside, and **1 straddles the
threshold**. Set membership is determined for 98% of the field: the
boundary sits well clear of the mass of candidates and is not an artifact
of where it was drawn.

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
   now marks **27 of 63** compared candidates as not distinguishable from
   the leader (43%), with the effective sample size in the tooltip.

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
   runner crosses every architecture with every learner, so
   `Ridge/persistence` and `Huber/persistence` both exist and are the same
   model: persistence ignores the learner, and on the building example all
   eleven such rows scored an identical 44.879 RMSE. Reading the card would
   have given one model eleven different auditability scores and credited a
   zero-parameter rule with Ridge's transparency. `n_models == 0` is the
   architecture saying it fits nothing; it may then DECLARE its own
   constants, and the example's `Persistence` does -- 1.0 and 1.0, a rule
   with no parameters to be opaque about and no randomness to reproduce.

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

## A note on the audit itself

Four of the findings above were corrections to work done earlier in this
same effort, and two were corrections to the audit's own first answers. The
78% figure, the leakage probe that could not detect a planted leak, a fix
applied one layer above where the value was invented, and the exporter and
dashboard ranking the same candidates differently — each looked right until
it was measured. That is the argument for measuring rather than reading.
