// Part of the Model Selection Bench. Assembled by dashboard/build.py.
(function (B) {
  "use strict";

  B.activeMetrics = function activeMetrics() {
    return B.DATA.metrics.filter(m => B.state.out === "probabilistic" ? true : !m.probabilistic_only);
  }

  B.scoreAll = function scoreAll() {
    const pool = B.DATA.uses[B.state.use].candidates;
    const metrics = B.activeMetrics();

    const eligible = pool.filter(c =>
      B.state.out === "probabilistic" ? c.is_probabilistic === true : true);
    const basis = eligible.length ? eligible : pool;

    // Per-metric normalisation. Skill scores keep their native scale; counts are
    // min-maxed against this pool. Undefined scores neutral rather than dropping
    // the candidate.
    const scored = new Map();
    metrics.forEach(m => {
      const vals = basis.map(c => c[m.name]).filter(v => v !== null && isFinite(v));
      let lo = Math.min.apply(null, vals), hi = Math.max.apply(null, vals);
      pool.forEach(c => {
        const raw = c[m.name];
        let s;
        if (raw === null || raw === undefined || !isFinite(raw)) s = 0.5;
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
        axisScores[ax] = used > 0 ? sum / used : 0.5;
      });
      const overall = B.AXES.reduce((a, ax) => a + aw[ax] * axisScores[ax], 0);
      const ok = B.state.out === "probabilistic" ? c.is_probabilistic === true : true;
      return { c, ms, axisScores, overall: ok ? overall : null, eligible: ok };
    });

    rows.sort((a, b) => (b.overall === null) - (a.overall === null) || (b.overall - a.overall));
    return { rows, metrics, aw, nExcluded: pool.length - eligible.length, poolSize: pool.length };
  }
})(window.Bench);
