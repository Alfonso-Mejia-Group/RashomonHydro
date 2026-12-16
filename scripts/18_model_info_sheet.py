"""Fill the REFORMS model info sheet from what the audit established.

Answers that only the author can supply (names, DOI, licence, email) are left as
explicit TO BE COMPLETED markers rather than invented -- a plausible-looking
placeholder in a leakage disclosure is worse than a blank.
"""
from pathlib import Path
import copy
import docx
from docx.shared import Pt, RGBColor

_ROOT = Path(__file__).resolve().parents[1]  # repo root (this script lives in scripts/)
SRC = _ROOT / "model-info-sheet-template.docx"
OUT = _ROOT / "docs" / "model_info_sheet.docx"

TODO = "[TO BE COMPLETED BY AUTHOR]"

A = {
1: TODO + " — author name(s).",

2: "Goal-directed model selection under data sparsity: Rashomon sets for "
   "reservoir water-temperature prediction at Browns Ferry (Guntersville "
   "Taildeck). " + TODO + " — confirm final title.",

3: TODO + " — DOI or preprint link; none assigned at time of writing.",

4: TODO + " — licence for code and derived data. Note the GFS archive is "
   "redistributable (NOAA public domain) but the TVA/BFN gage series may not "
   "be; confirm before release.",

5: TODO + " — corresponding author email.",

6: "Yes. Two claims.\n"
   "Claim 1: For this reservoir, a water-temperature model of minimal "
   "operational complexity attains predictive skill statistically "
   "indistinguishable from the best model in a 416-candidate pool spanning 12 "
   "learner families and 8 feature sets — i.e. the Rashomon set is wide, so "
   "selection may be made on maintainability and interpretability rather than "
   "accuracy.\n"
   "Claim 2: For forecasting at 1–16 day lead from NWP forcing, no fitted "
   "model in a 62-candidate pool can be distinguished from a zero-parameter "
   "damped-persistence baseline (paired bootstrap, 95% CI [-0.307, +0.183]). "
   "Both, however, are distinguishable from flat persistence.",

7: "Partly, and the limitation is material.\n"
   "Claim 1 & 2: the population is hourly water temperature at the Browns "
   "Ferry Taildeck station on Guntersville Reservoir. We sample from it "
   "directly (2021–2024 instrumented record), so the claim is about a "
   "distribution we can sample.\n"
   "We do NOT claim generalisation to other reservoirs, other stations on this "
   "reservoir, or other climate regimes. One station, one reservoir, four "
   "years. Any cross-site claim would require data we do not have.",

8: "Yes, three restrictions.\n"
   "(a) Evaluation stops at 2024-09-15, where the Taildeck gage steps by "
   "-2.2 degC and ceases to be a usable reference. Claims do not extend past "
   "that date.\n"
   "(b) The forecast claim is conditioned on GFS forcing at 3-hourly "
   "resolution to 384 h; it says nothing about skill under a different NWP "
   "source.\n"
   "(c) Forecast hold-out coverage is 0.839–0.915 because the gage recorded "
   "only 194 of ~744 hours in August 2024. Origins issued from mid-July onward "
   "verify into that hole, so late-summer evidence is materially thinner than "
   "the origin count suggests.",

9: "Separate, contiguous, chronologically ordered train / select / test sets — "
   "not cross-validation, which would break temporal ordering.\n"
   "  train   < 2023-07-01   fit only\n"
   "  select  2023-07-01 to 2024-02-01   all ranking and model choice\n"
   "  test    2024-02-01 to 2024-09-15   read once, after selection is settled\n"
   "A third partition exists specifically so that ranking never touches the "
   "reported set: ranking every candidate on the data used to report the "
   "winner returns a maximum, not a measurement.\n"
   "Forecast half: identical window boundaries, but the unit is an issued "
   "forecast (rolling origin, 6-hourly) rather than an hour, training on "
   "every row before the origin (no rolling-window cap) and refitting "
   "every 12 origins.",

10: "No exact duplicate rows. Two near-duplicate structures were identified "
    "and handled.\n"
    "(a) The lead-resolved forecast frame is a PANEL, not a series: it holds "
    "~63 rows per valid_time, one per analysis cycle forecasting that instant. "
    "An early implementation built an autoregressive lag with "
    "sort_values('valid_time').shift(1), which drew 98.4% of its 'lags' from "
    "the same instant under a different origin, making the lag a copy of the "
    "target (corr 1.0000). Fixed: lags are now taken within one origin along "
    "lead_hour.\n"
    "(b) Near-duplicate candidates: 128 model_id labels were shared by 2–3 "
    "candidates differing only in hyperparameter. Labels now carry the "
    "hyperparameter where shared, so every candidate is uniquely identified.",

11: "Yes — serial dependence, addressed at three points.\n"
    "(a) Partition boundaries carry an embargo, sized per transformation: "
    "ma/2 for a centred moving average (a centred window at t spans t±ma/2 and "
    "would otherwise read across the boundary) plus INTERP_MAXGAP=12 h, "
    "because gap interpolation is bidirectional and can fill a pre-boundary "
    "gap from a post-boundary reading. Only TRAILING edges are embargoed; a "
    "leading edge looks into the previous partition, which is past data and "
    "legitimate at deployment.\n"
    "(b) Uncertainty is quantified with a moving-BLOCK bootstrap, never an "
    "ordinary one. Residual lag-1 autocorrelation is 0.94–0.97, so resampling "
    "rows independently would report intervals roughly nine times too narrow.\n"
    "(c) For the forecast half the resampling unit is a BLOCK OF ORIGINS, "
    "because errors are correlated both within a trajectory (128 leads of one "
    "forecast) and between neighbouring origins (26 h apart, each verifying "
    "over 384 h). Origin-level lag-1 acf is 0.839, giving an effective sample "
    "size near 18 against a nominal 240.",

12: "Pre-processing steps, in order:\n"
    "1. Unit conversion and column harmonisation of raw sensor exports.\n"
    "2. Gap interpolation of inputs, linear, capped at INTERP_MAXGAP = 12 h.\n"
    "3. Moving-average feature construction over {72, 336} hours x "
    "{right, centre} alignment.\n"
    "4. Row filtering: rows missing any PREDICTOR are dropped; rows missing "
    "only the target are retained (predictable but not scorable).\n"
    "5. Restriction to the common evaluable date set across all four "
    "transformations (see Q13).\n"
    "6. Partitioning into train / select / test with the per-transformation "
    "embargo of Q11.\n"
    "No imputation of the target. No normalisation applied globally: models "
    "tagged scale-sensitive are wrapped in a StandardScaler INSIDE the "
    "pipeline, so scaling is fitted on training folds only.",

13: "1. Unit conversion — row-wise, no cross-row information, split-safe.\n"
    "2. Interpolation — bidirectional and therefore a leakage channel; "
    "neutralised by adding INTERP_MAXGAP to the embargo rather than by "
    "restricting interpolation.\n"
    "3. Moving averages — computed before splitting (they must be, to exist at "
    "deployment), with the embargo sized to the window so no partition "
    "contains a value computed from another's rows. Measured directly with a "
    "step-function marker series: exactly ma/2 rows before a boundary carried "
    "post-boundary values without the embargo.\n"
    "4. Row filtering — row-wise, split-safe.\n"
    "5. Common-date restriction — computed from PREDICTOR availability only, "
    "identical for every candidate, and independent of the target and of any "
    "model. It removes rows from all three partitions symmetrically.\n"
    "6. Partitioning — chronological, no shuffling.\n"
    "Scaling: fitted within each pipeline on its training data, never on the "
    "full frame.",

14: "Modelling steps:\n"
    "1. Feature-set definition (8 fixed sets, declared a priori from sensor "
    "groupings, not searched).\n"
    "2. Repository construction: 12 learner families with fixed hyperparameter "
    "grids.\n"
    "3. Feasibility screening (rows-per-feature floor per learner).\n"
    "4. Flexibility-ceiling probe (how much skill a deliberately flexible "
    "model can reach).\n"
    "5. Meta-feature computation and diversity-aware shortlisting.\n"
    "6. Fitting every feasible (learner x feature set x transformation x "
    "hyperparameter) combination — 416 candidates.\n"
    "7. Ranking on the selection window under user-supplied axis weights.",

15: "1. Feature sets — fixed before any data was examined; no selection "
    "signal.\n"
    "2. Repository — fixed; no data involvement.\n"
    "3. Feasibility screening — uses row COUNTS of the training partition "
    "only.\n"
    "4. Flexibility ceiling — fitted on train, evaluated on SELECT. Never "
    "touches test. (An earlier version computed it on test; this was found and "
    "removed, and is recorded in the porting notes.)\n"
    "5. Meta-features and shortlisting — computed from the TRAIN partition "
    "only.\n"
    "6. Fitting — train only.\n"
    "7. Ranking — SELECT only. Verified mechanically: the ranking module "
    "contains no reference to any holdout field.\n"
    "The test partition is read at exactly one point: scoring the already-"
    "selected candidate for the confirmation block.",

16: "Evaluation steps:\n"
    "1. Scoring on the selection window (ranking).\n"
    "2. Scoring on the test window (reporting), once.\n"
    "3. Selection-bias quantification: the gap between the selected "
    "candidate's test score and the best achievable test score.\n"
    "4. Moving-block bootstrap intervals on RMSE and skill.\n"
    "5. Paired moving-block bootstrap over origins, to establish which "
    "candidates are distinguishable from the leader.\n"
    "6. Skill resolved against lead time for the forecast half.",

17: "1. Selection scoring — select partition only.\n"
    "2. Test scoring — test partition, read after ranking is settled; the "
    "ranking cannot consume it (Q15.7).\n"
    "3. Selection bias — deliberately compares the two, and is REPORTED as the "
    "cost of honest selection rather than used to choose.\n"
    "4–5. Bootstrap — resamples within whichever partition is being described; "
    "never pools partitions.\n"
    "6. Lead-resolved skill — test partition only.\n"
    "All candidates are scored on an IDENTICAL row set. This was a defect "
    "found in audit and fixed: previously each candidate dropped only the rows "
    "it personally could not use, so the test sets differed by up to 7.5% "
    "(simulation) and 9% (forecast) between candidates, and candidates ranked "
    "on different evidence are not ranked at all.",

18: "The test window (2024-02-01 to 2024-09-15) is a contiguous, unseen seven "
    "months of the same instrumented record, covering spring warming through "
    "late summer — the regimes an operational model would meet.\n"
    "Two honest limitations. It is a SINGLE season, so seasonal-regime "
    "variation between years is not sampled; and it is harder than the "
    "selection window, which spans winter. Skill therefore drops from "
    "selection to test for reasons of regime, not only of generalisation, and "
    "we do not interpret the drop as overfitting.",

19: "The test window was fixed a priori as the final contiguous period before "
    "the gage drift of 2024-09-15, chosen by DATE and by instrument condition, "
    "never by model performance. It was not resampled, not re-cut after seeing "
    "results, and not chosen from among candidate windows.\n"
    "The one place a test property influenced construction has been removed: a "
    "size check previously required >= 500 test rows for a configuration to be "
    "built, letting the test partition's size decide which candidates existed. "
    "Gating is now on the train and select partitions only.",

20: "Yes, strictly, and verified mechanically rather than by inspection.\n"
    "Simulation: partitions are chronological and non-overlapping, with the "
    "embargo of Q11 ensuring no training row's transformed value depends on a "
    "later partition.\n"
    "Forecast: at every origin the model sees only rows with "
    "valid_time < origin, with no rolling-window cap. Instrumented over "
    "40 consecutive origins, 0 training frames contained data at or after "
    "their origin. The anchor feature equals the gage observation at exactly "
    "the issue time — confirmed exactly, not approximately.\n"
    "One earlier violation is recorded: the anchor was briefly read from the "
    "lowest surviving lead, which is 3 h AFTER issue (the radiation flux is "
    "undefined at lead 0, so those rows were dropped). Detected because the "
    "persistence baseline scored a lead-3 error of exactly 0.000 — a perfect "
    "score as the symptom of a leak. Fixed by resolving the anchor against the "
    "observation record at the analysis time.",

21: "Forecast model features, all available at issue time:\n"
    "- TA, TD (air temperature, dewpoint, GFS forecast valid at the target "
    "hour): legitimate. These are FORECASTS produced before issue, and carry "
    "their own error growing with lead — which is the point. Using observed "
    "meteorology here would be the classic leak and is not done.\n"
    "- RW (downward shortwave radiation, GFS, de-accumulated): legitimate, "
    "same argument. De-accumulation uses only leads within the same forecast.\n"
    "- anchor_obs (gage water temperature at issue time): legitimate — the "
    "gage reports up to the moment a forecast is issued. Verified to equal the "
    "observation at exactly t0.\n"
    "- lead_hour: legitimate, known by construction.\n"
    "Simulation model features:\n"
    "- 10 in-situ water-temperature sensors at depth, contemporaneous with the "
    "target: legitimate FOR THE SIMULATION TASK, which is reconstruction of a "
    "completed record (gap-filling), not forecasting. They would be available "
    "when that model is deployed. They would NOT be legitimate for the "
    "forecast task and are not used there.\n"
    "This distinction is the reason the two halves are reported separately and "
    "are NOT presented as a model comparison: simulation reads nine other "
    "depths at the same instant, forecast has no water sensor after t0. Their "
    "skill figures (0.803 and 0.375) sit on one scale but answer different "
    "questions, and are reported as a value-of-information contrast.\n"
    "Features deliberately EXCLUDED as illegitimate: any observed meteorology "
    "at the valid time for the forecast task; any water-temperature reading "
    "after t0 for the forecast task; climatology computed over the full record "
    "(the reference is fitted on the training partition only).",
}


def main() -> int:
    # `*.docx` in .gitignore (line 23) swallowed the template, so it was
    # never committed and this script could not run for anyone who had not
    # downloaded the REFORMS sheet themselves (review M3). The ignore rule
    # now has an exception for this one path, but a checkout made before
    # that still will not have the file -- and the REFORMS sheet is someone
    # else's document, so falling back to our own answers is better than
    # failing.
    if not SRC.exists():
        print(f"  template not found: {SRC}")
        print("   writing the answers on their own instead. For the filled")
        print("   REFORMS sheet, put the template at the path above.")
        return _standalone()

    doc = docx.Document(str(SRC))
    import re
    filled = 0
    paras = list(doc.paragraphs)
    for i, p in enumerate(paras):
        m = re.match(r"^(\d+)\)", p.text.strip())
        if not m:
            continue
        n = int(m.group(1))
        if n not in A:
            continue
        # Insert the answer as a new paragraph directly after the question.
        new_p = copy.deepcopy(p._p)
        p._p.addnext(new_p)
        ans = docx.text.paragraph.Paragraph(new_p, p._parent)
        for r in list(ans.runs):
            r._r.getparent().remove(r._r)
        run = ans.add_run("ANSWER: " + A[n])
        run.font.size = Pt(10)
        if TODO in A[n]:
            run.font.color.rgb = RGBColor(0xB4, 0x53, 0x09)
        filled += 1

    OUT.parent.mkdir(parents=True, exist_ok=True)
    doc.save(str(OUT))
    todo = sum(1 for v in A.values() if TODO in v)
    print(f"answered {filled} of 21 questions")
    print(f"{todo} contain author-only placeholders: "
          f"{sorted(k for k, v in A.items() if TODO in v)}")
    print(f"wrote {OUT}")
    return 0


def _standalone() -> int:
    """Emit the answers without the REFORMS template.

    The questions are the standard's, not ours, and are not reproduced; the
    answers are what this project wrote, and they carry their question
    numbers so the sheet can be followed alongside.
    """
    doc = docx.Document()
    doc.add_heading("REFORMS model info sheet -- answers", level=1)
    p = doc.add_paragraph(
        "Answers only. The numbered questions are from the REFORMS "
        "reporting standard and are not reproduced here; read this beside "
        "the sheet itself.")
    p.runs[0].font.size = Pt(9)
    for n in sorted(A):
        h = doc.add_paragraph()
        r = h.add_run(f"{n})")
        r.bold = True
        r.font.size = Pt(10)
        ans = doc.add_paragraph()
        run = ans.add_run(A[n])
        run.font.size = Pt(10)
        if TODO in A[n]:
            run.font.color.rgb = RGBColor(0xB4, 0x53, 0x09)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    doc.save(str(OUT))
    todo = sum(1 for v in A.values() if TODO in v)
    print(f"wrote {len(A)} answers to {OUT}")
    print(f"{todo} contain author-only placeholders: "
          f"{sorted(k for k, v in A.items() if TODO in v)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
