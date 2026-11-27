// Part of the Model Selection Bench. Assembled by dashboard/build.py.
//
// Entry point. Everything here needs the data, so it lives inside boot()
// rather than running at load: the built page hands over a parsed blob
// synchronously, the dev page fetches it. Both call boot() exactly once, so
// the two paths cannot drift in behaviour.
(function (B) {
  "use strict";

  B.state = {
    use: "simulation",
    out: "deterministic",
    chart: "ternary",
    // Opens on the SELECTION window. The ranking never reads a holdout score
    // -- 20-ranking.js has no reference to one -- so the fit/select/report
    // discipline holds in the pipeline. But the panel used to open on the
    // hold-out, which put per-forecast hold-out error on the chips before
    // anything was clicked, and a reader can slide the weights while watching
    // it. That is selection on the test set by eye. Viewing the hold-out is
    // still one click away; it is now a deliberate act rather than the default.
    window: "select",
    origin: 0,       // the honest window, so it is what opens
    traces: null,            // null = follow the ranking; a Set = explicit picks
    axis: { accuracy: 1, maintainability: 1, interpretability: 1 },
    metric: {}
  };

  B.boot = function (data, series, fcseries) {
    B.DATA = data;

    // Family order fixes colour assignment, and only eight families can have a
    // hue, so the order decides who gets one.
    //
    // Alphabetical was tried and is wrong: it handed prime slots to ExtraTrees
    // and MLP, which never place, and pushed Ridge, GPR-linear and SVR-linear
    // into grey -- families that appear in the top results constantly. Order
    // by the best score each family reaches ANYWHERE in the pool instead, so
    // the hues go to the families a reader actually looks at.
    //
    // Computed once from the whole pool, never from the current ranking, so it
    // does not change when weights or filters change: colour follows the
    // entity, never its rank.
    const bestByFamily = {};
    Object.keys(B.DATA.uses || {}).forEach(u => {
      (B.DATA.uses[u].candidates || []).forEach(c => {
        const v = c.holdout_level_skill;
        if (v === null || v === undefined || !isFinite(v)) return;
        if (!(c.family in bestByFamily) || v > bestByFamily[c.family]) {
          bestByFamily[c.family] = v;
        }
      });
    });
    B.FAMILY_ORDER = Object.keys(bestByFamily)
      .filter(f => !B.BASELINE_COLOUR[f])
      .sort((a, b) => (bestByFamily[b] - bestByFamily[a]) || a.localeCompare(b));

    // The axes are a property of the PROJECT, not of this page. Adopting them
    // here is what lets the same build serve a different domain with different
    // names for the three concerns.
    if (Array.isArray(data.axes) && data.axes.length === 3) {
      B.AXES = data.axes.map(a => a.name);
      B.state.axis = {};
      data.axes.forEach(a => { B.state.axis[a.name] = a.weight * 3; });
    }
    B.SERIES = series || null;
    B.FCSERIES = fcseries || null;

    // series.json is keyed by a candidate's position in its array, so stamp
    // that position onto the candidate. Doing it here means nothing downstream
    // has to carry an index alongside the object it belongs to.
    Object.keys(B.DATA.uses).forEach(function (use) {
      B.DATA.uses[use].candidates.forEach(function (c, i) { c._series_index = i; });
    });

    /* ---------- wiring ---------- */
    // Candidate indices are per-use, and the eligible pool changes with the
    // output type, so a trace selection made in one mode is meaningless in
    // another -- carried over, it silently resolved to nothing and the plot
    // showed the observed line alone. null means "follow the ranking again".
    document.getElementById("use-seg").addEventListener("click", e => {
      const b = e.target.closest("button"); if (!b) return;
      B.state.use = b.dataset.use; B.state.traces = null; B.state.origin = 0; B.render();
    });
    document.getElementById("window-seg").addEventListener("click", e => {
      const b = e.target.closest("button"); if (!b) return;
      B.state.window = b.dataset.window; B.render();
    });
    document.getElementById("series-legend").addEventListener("click", e => {
      const b = e.target.closest("button.chip"); if (!b || b.classList.contains("disabled")) return;
      if (b.dataset.origin !== undefined) {      // the issued-forecast stepper
        B.state.origin = Number(b.dataset.origin); B.render(); return;
      }
      const i = Number(b.dataset.idx);
      if (B.state.traces.has(i)) B.state.traces.delete(i); else B.state.traces.add(i);
      B.render();
    });
    document.getElementById("chart-seg").addEventListener("click", e => {
      const b = e.target.closest("button"); if (!b) return;
      B.state.chart = b.dataset.chart; B.render();
    });
    document.getElementById("out-seg").addEventListener("click", e => {
      const b = e.target.closest("button"); if (!b) return;
      B.state.out = b.dataset.out; B.state.traces = null; B.render();
    });
    document.getElementById("reset").addEventListener("click", () => {
      B.AXES.forEach(a => { B.state.axis[a] = 1; document.getElementById("w-" + a).value = 1; });
      B.state.metric = {};
      B.state.traces = null;
      B.DATA.metrics.forEach(m => { const n = document.getElementById("m-" + m.name); if (n) n.value = 1; });
      B.render();
    });

    const w = B.DATA.windows;
    const eb = document.getElementById("project-eyebrow");
    if (eb) {
      const pr = B.DATA.project || {};
      eb.textContent = pr.title || pr.name || "";
    }

    document.getElementById("provenance").innerHTML =
      "<span><b>generated</b> " + B.esc(B.DATA.generated) + "</span>" +
      "<span><b>fit</b> → " + B.esc(w.train_end) + "</span>" +
      "<span><b>ranked on</b> " + B.esc(w.select_start || w.train_end) + " → " + B.esc(w.select_end || w.test_start) + "</span>" +
      "<span><b>held out</b> " + B.esc(w.test_start) + " → " + B.esc(w.test_end) + "</span>" +
      "<span><b>acceptance</b> " + B.DATA.acceptance_mse + " MSE</span>";

    document.getElementById("footer").innerHTML =
      "Every metric is a skill score against an hour-of-year climatology baseline built from the training window " +
      "only. The scores shown, and the ranking, are measured on the <b>selection</b> window; the held-out window " +
      "is read once afterwards and appears as the confirmation block on the recommendation. Keeping them apart " +
      "is the point — ranking every candidate on the same data used to report the winner returns a maximum, not " +
      "a measurement. Evaluation stops at " + B.esc(w.test_end) +
      (w.test_end_reason ? " — " + B.esc(w.test_end_reason) : "") +
      " Scores are relative to the candidates shown: 1 means best in this pool, " +
      "not good in absolute terms. Weighting re-ranks; it never refits.";

    B.buildAxisWeights();
    B.buildMetricWeights();
    B.render();
  };
})(window.Bench);
