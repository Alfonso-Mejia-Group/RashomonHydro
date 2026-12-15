// Part of the Model Selection Bench. Assembled by dashboard/build.py.
(function (B) {
  "use strict";

  B.activeMetrics = function activeMetrics() {
    return B.DATA.metrics.filter(m => B.state.out === "probabilistic" ? true : !m.probabilistic_only);
  }

  B.scoreAll = function scoreAll() {
    const pool = B.DATA.uses[B.state.use].candidates;
    const metrics = B.activeMetrics();

    // The accuracy floor. Skill is CLIPPED at zero upstream, so a candidate
    // reading 0.000 is not level with the reference -- it is no better, and
    // possibly very much worse, and nothing downstream can tell those apart.
    //
    // Without this the weighted score ranks such a model first on the
    // strength of the axes it DOES score: a zero-parameter baseline is free
    // to run, has no dependencies and is perfectly transparent, so it sweeps
    // every axis but the one that matters. That is how plain Persistence came
    // to top the forecast bench, and how eight candidates at 0.000 came to
    // top the appliances table.
    //
    // It lives here as well as in the exporter because this page re-ranks on
    // every slider move and computes its own eligibility; a floor applied
    // only in Python would be undone by the first drag of a weight.
    const floor = B.accuracyFloor();
    const skilled = c => {
      if (floor === null) return true;
      // The SELECTION window, because that is the window this page ranks on:
      // no holdout_ metric appears in DATA.metrics, so the hold-out is read
      // once for the confirmation block and never for the score.
      //
      // Reading the hold-out here instead let the gate and the ranking rest
      // on two different windows. On the appliances bench that put three
      // candidates at the top of the table with level_skill of exactly 0.000
      // -- last on the normalised accuracy axis -- because they scraped over
      // the floor on a hold-out the ranking never looks at. A forecast half
      // is out of sample at every origin, so level_skill is already a
      // held-out number there and this costs nothing; the fallback is for a
      // bench that reports only the holdout_ column.
      const v = c.level_skill !== undefined && c.level_skill !== null
        ? c.level_skill : c.holdout_level_skill;
      // Never measured is not the same as measured at zero. Excluding on a
      // missing value would punish a candidate for a gap in the bench.
      if (v === undefined || v === null || !isFinite(v)) return true;
      return v > floor;
    };

    // The manifest's acceptance threshold -- the Rashomon set.
    //
    // Here for the same reason the floor is: the page re-ranks on every
    // slider move and recomputes its own eligibility, so a gate applied only
    // in Python is undone by the first drag of a weight.
    //
    // `applied` is false when nothing met the threshold. The exporter made
    // that call once, against the whole field, and the page honours it
    // rather than re-deciding -- excluding all 132 rows would render an
    // empty table, which reads as a broken page rather than as the finding
    // it is. 90-main.js says so above the table instead.
    const acc = (B.DATA.acceptance || {});
    const meets = c => {
      if (!acc.applied || acc.acceptance === null
          || acc.acceptance === undefined) return true;
      const v = c[acc.loss_col || "select_mse"];
      // Never measured is not a failure, matching the floor above and
      // `sets.acceptance_set`.
      if (v === undefined || v === null || !isFinite(v)) return true;
      return v <= acc.acceptance;
    };

    const eligible = pool.filter(c =>
      (B.state.out === "probabilistic" ? c.is_probabilistic === true : true)
      && skilled(c) && meets(c));
    const basis = eligible.length ? eligible : pool;

    // Per-metric normalisation. Skill scores keep their native scale; counts are
    // min-maxed against this pool. Undefined scores neutral rather than dropping
    // the candidate.
    const scored = new Map();
    metrics.forEach(m => {
      const vals = basis.map(c => c[m.name]).filter(v => v !== null && isFinite(v));
      let lo = Math.min.apply(null, vals), hi = Math.max.apply(null, vals);
      // A metric NO candidate in the pool has is not missing for one of
      // them -- it was not measured on this view at all, and there is a real
      // difference between the two.
      //
      // Scoring an absent value 0.5 "neutral" is defensible when some
      // candidates have it: the one that does not is neither rewarded nor
      // punished. It is fabrication when nobody has it. On the forecast half
      // nothing measures auditability, so every candidate scored 0.5 on it,
      // the axis averaged 0.5, and the page printed that beside a 25% weight
      // as though a quarter of the ranking had been measured. Identical for
      // all of them, so it changed no order -- and told the reader something
      // untrue about what the number meant.
      const unmeasured = vals.length === 0;
      pool.forEach(c => {
        const raw = c[m.name];
        let s;
        // Missing is missing, whether nobody has it or only this candidate
        // does. 0.5 is not neutral, it is a claim of "average": a candidate
        // that would have scored 0.9 is penalised by it and one that would
        // have scored 0.1 is rewarded, neither for any reason. When this
        // was written drift_robustness was unavailable for 46% of the
        // reservoir field, so the number it replaced was most of an axis
        // for most of the bench. It is now 0%: review finding H1 showed
        // that most of those were not missing at all, they were models
        // that retained no skill and said nothing rather than zero
        // (PORTING_NOTES 37). The guard stays -- a metric genuinely
        // unmeasurable for one candidate is still the common case on a
        // bench that mixes probabilistic and point models.
        //
        // The axis average below renormalises over the metrics a candidate
        // actually has, so nothing is dropped -- which is what the 0.5 was
        // protecting against -- and nothing is invented.
        if (unmeasured) s = undefined;
        else if (raw === null || raw === undefined || !isFinite(raw)) s = undefined;
        else if (m.native) s = Math.min(1, Math.max(0, m.higher_is_better ? raw : 1 - raw));
        else if (!vals.length || Math.abs(hi - lo) < 1e-12) s = 1;
        else { const t = (raw - lo) / (hi - lo); s = m.higher_is_better ? t : 1 - t; }
        if (!scored.has(c)) scored.set(c, {});
        scored.get(c)[m.name] = s;
      });
    });

    const aw = B.normWeights(B.state.axis, B.AXES);
    const rows = pool.map(c => {
      const ms = scored.get(c) || {};
      const axisScores = {};
      B.AXES.forEach(ax => {
        const inAxis = metrics.filter(m => m.axis === ax).map(m => m.name);
        const w = B.normWeights(
          Object.fromEntries(inAxis.map(n => [n, B.state.metric[n] === undefined ? 1 : B.state.metric[n]])),
          inAxis);
        let sum = 0, used = 0;
        inAxis.forEach(n => {
          if (ms[n] === undefined) return;
          sum += w[n] * ms[n]; used += w[n];
        });
        // null, not 0.5, when nothing in this axis could be measured.
        //
        // It WAS 0.5: a made-up midpoint, then carried into the overall at
        // the axis's full weight. So on a view where an axis cannot be
        // scored -- the forecast half, where nothing measures auditability
        // -- every candidate received an invented quarter of its ranking,
        // identical for all of them, and the page showed "0.50" beside it as
        // though it had been measured.
        //
        // It also disagreed with the exporter, which drops an unmeasurable
        // axis and renormalises. Two rankings of the same candidates, by the
        // same declared weights, differing silently.
        axisScores[ax] = used > 0 ? sum / used : null;
      });
      // Renormalise over the axes that have a score, matching the exporter.
      // Dropping an axis changes what the remaining weights MEAN, which is
      // why the sliders and the simplex now say so rather than leaving the
      // reader to infer it from a number that looks fine.
      let wsum = 0, acc = 0;
      B.AXES.forEach(ax => {
        if (axisScores[ax] === null) return;
        acc += aw[ax] * axisScores[ax];
        wsum += aw[ax];
      });
      const overall = wsum > 0 ? acc / wsum : null;
      // No measurable axis at all means no ranking is possible, so the
      // candidate is held out rather than given a null the renderers would
      // have to each remember to guard -- a forgotten guard throws, and a
      // throw inside render() blanks every panel below it.
      const hasSkill = skilled(c);
      const emitsRequired = B.state.out === "probabilistic"
        ? c.is_probabilistic === true : true;
      const inSet = meets(c);
      const ok = emitsRequired && hasSkill && inSet && overall !== null;
      return {
        c, ms, axisScores,
        overall: ok ? overall : null,
        eligible: ok,
        // Every exclusion names its own cause. The probabilistic branch was
        // missing while it was the ONLY cause there could be, so the summary
        // line could hard-code it and still be true. The accuracy floor ended
        // that: the counts are now a mixture, and a row excluded for emitting
        // no distribution was carrying an empty string.
        ineligible_reason: !emitsRequired
          ? "emit no predictive distribution"
          : !hasSkill
            ? ("score no better than the reference (" + B.fmt(floor, 2) + " floor)")
            : !inSet
              ? ("miss the declared acceptance (" + B.fmt(acc.acceptance, 1) + ")")
              : overall === null
                ? "have no declared metric that could be measured" : ""
      };
    });

    rows.sort((a, b) => (b.overall === null) - (a.overall === null) || (b.overall - a.overall));
    return { rows, metrics, aw, nExcluded: pool.length - eligible.length, poolSize: pool.length };
  }
})(window.Bench);
