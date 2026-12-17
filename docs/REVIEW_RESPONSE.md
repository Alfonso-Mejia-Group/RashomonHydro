# Response to the independent code review

Review: `rashomon-bench_code_review_v2` — twenty-two findings plus a
documentation block.
Prepared 2026-12-16 on branch `review-response-2026-12`.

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
  differed from R: GP by up to 0.25 °C, SVM by up to 1.0.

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

**Twenty-one new test files** in `dc1c487` alone (35 in the suite now), plus
edits to five existing ones. The full suite runs clean in about 2 m 45 s.

**Reversion controls.** For M4, M6, M7 and the documentation block, a control
copies the tree, undoes each fix in turn by exact source substitution, and
requires that mechanism to produce a *distinct, non-empty* set of failures.
A mechanism whose probe set is empty means the test is vacuous. This caught
one vacuous test of mine, where a linear synthetic trend made a three-point
cell mean identical to a 168-hour lookback, so the assertion could not fail.
The M4 control's nine mechanisms all came back distinct and non-empty.

**Write-ups.** PORTING_NOTES §36 and §41–53; AUDIT items 14–25. These include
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

## 7. Status

- Regeneration of every published payload is **in progress** (script 15 of the
  chain, roughly a fifth through its 53 pooled candidates). It refreshes
  `bench.json` and `series.json`, the appliances README tables, AUDIT §5's
  counts, the M6 collapse and the building `sources.py` table.
- PORTING_NOTES §54 and AUDIT item 26, which write up the search above, are
  drafted and land with that run.
- **Known limitation to carry forward:** the forecast candidate pool is pinned
  by `forecast_pool.json` to timings measured 2026-12-02 at a 4-minute budget,
  under the 1536-hour window. The uncapped window costs about 20% more per fit,
  so those 43 exclusions were judged against a budget that no longer matches
  what the surviving designs cost. The pin is frozen deliberately, for
  determinism — but it means `bench.json`'s forecast half will not contain the
  `per-lead-band-1h+anchor` design. The Rashomon argument above is sourced from
  the search and the anchor probe, not from the bench, so it stands; the note
  says so explicitly.
