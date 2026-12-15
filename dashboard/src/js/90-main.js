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

  // A function, not a one-off at boot: the reference a bench scores
  // against can differ between its two halves -- a climatology suits a
  // seasonal quantity and persistence suits a forecast -- so a footnote
  // written once would name the wrong one after a single click.
  B.renderFooter = function renderFooter() {
    const w = B.DATA.windows || {};
    document.getElementById("footer").innerHTML =
      // The reference comes from the payload. Asserting a particular one in
      // fixed text made the footnote false on any bench that chose another,
      // which is most of them.
      "Every metric is a skill score against " +
      B.esc(((B.DATA.reference_label || {})[B.state.use])
            || (B.DATA.reference_label || {}).simulation
            || "a reference baseline") +
      ", built from the training window " +
      // A skill score's zero is wherever the reference sits, which is not
      // always zero. Where a trivial predictor already beats the reference,
      // every number on this page carries that much free head start, and a
      // reader has no way to know without being told.
      ((B.DATA.skill_floor && B.DATA.skill_floor.verdict === "weak")
        ? "<b> — but a " + B.esc(B.DATA.skill_floor.by) + " already scores "
          + B.DATA.skill_floor.floor.toFixed(3)
          + " against it, so every skill number here is inflated by about "
          + "that much and zero does not mean no skill.</b> "
        : (B.DATA.skill_floor && B.DATA.skill_floor.floor !== undefined
           ? " (a trivial predictor scores "
             + B.DATA.skill_floor.floor.toFixed(3) + " against it, so zero "
             + "means no skill) "
           : "")) +
      "only. The scores shown, and the ranking, are measured on the <b>selection</b> window; the held-out window " +
      "is read once afterwards and appears as the confirmation block on the recommendation. Keeping them apart " +
      "is the point — ranking every candidate on the same data used to report the winner returns a maximum, not " +
      "a measurement. Evaluation stops at " + B.esc(w.test_end) +
      (w.test_end_reason ? " — " + B.esc(w.test_end_reason) : "") +
      " Scores are relative to the candidates shown: 1 means best in this pool, " +
      "not good in absolute terms. Weighting re-ranks; it never refits.";
  };

  B.boot = function (data, series, fcseries) {
    B.DATA = data;

    // Family order fixes colour assignment, and the ramp holds eight, so the
    // order decides who gets a hue and who falls to grey.
    //
    // Three rules were tried. Alphabetical gave prime slots to ExtraTrees and
    // MLP, which never place. Best raw score across both uses looked more
    // principled and was worse: it greyed HUBER, which leads the forecast half
    // outright, while giving PCR a hue although PCR ranks last of twelve
    // there -- the scales are not comparable, simulation skill topping out
    // near 0.80 against forecast near 0.33, so a max across both halves is
    // only the simulation ranking in disguise.
    //
    // Ranking per use and taking each family's best rank fixed Huber and was
    // still wrong, for a reason only the rendered legend showed: the two
    // halves share twelve families against eight slots, so the simulation
    // half -- which has exactly eight -- lost two of them to grey. Lasso and
    // RandomForest came out identical in one legend.
    //
    // So the order is per use. Each half ranks its own families by its own
    // metric and fills the ramp from the top. Simulation's eight all get a
    // hue; forecast has twelve and greys its worst four, which is forced by
    // the ramp and not by the rule.
    //
    // Each order is computed once from the whole pool, never from the current
    // ranking, so weights and filters never repaint: colour follows the
    // entity, never its rank.
    // Offer only the uses the payload actually carries.
    //
    // The two buttons are in the markup because this project has both halves.
    // A manifest-driven bench has one, and clicking Forecast then produced a
    // page with every panel blank -- a control that silently does nothing is
    // worse than no control, because the reader assumes they broke it. When
    // only one use exists the whole step goes, since a choice of one is not
    // a choice.
    (function pruneUses() {
      const have = Object.keys(B.DATA.uses || {});
      document.querySelectorAll("[data-use]").forEach(btn => {
        if (have.indexOf(btn.dataset.use) === -1) btn.style.display = "none";
      });
      if (have.length < 2) {
        const seg = document.getElementById("use-seg");
        const step = seg && seg.closest(".step");
        if (step) step.style.display = "none";
      }
      if (have.indexOf(B.state.use) === -1 && have.length) B.state.use = have[0];
    })();

    B.FAMILY_ORDER_BY_USE = {};
    Object.keys(B.DATA.uses || {}).forEach(use => {
      const cands = (B.DATA.uses[use] || {}).candidates || [];
      // Each half is scored on its own terms: forecast candidates carry
      // holdout_rmse (lower is better), simulation candidates do not.
      const lower = cands.some(c => c.holdout_rmse !== null &&
                                    c.holdout_rmse !== undefined);
      const key = lower ? "holdout_rmse" : "holdout_level_skill";
      const best = {};
      cands.forEach(c => {
        const v = c[key];
        if (v === null || v === undefined || !isFinite(v)) return;
        if (B.BASELINE_COLOUR[c.family]) return;  // baselines have fixed colours
        if (!(c.family in best)) { best[c.family] = v; return; }
        best[c.family] = lower ? Math.min(best[c.family], v)
                               : Math.max(best[c.family], v);
      });
      B.FAMILY_ORDER_BY_USE[use] = Object.keys(best).sort(
        (a, b) => (lower ? best[a] - best[b] : best[b] - best[a])
                  || a.localeCompare(b));
    });

    // Fallback for any lookup made before a use is selected, or for a family
    // absent from the active half.
    B.FAMILY_ORDER = B.FAMILY_ORDER_BY_USE[B.state.use]
                  || Object.values(B.FAMILY_ORDER_BY_USE)[0] || [];

    // The axes are a property of the PROJECT, not of this page. Adopting them
    // here is what lets the same build serve a different domain with different
    // names for the three concerns.
    if (Array.isArray(data.axes) && data.axes.length === 3) {
      B.AXES = data.axes.map(a => a.name);
      B.state.axis = {};
      data.axes.forEach(a => { B.state.axis[a.name] = a.weight * 3; });
    }

    // The manifest's own weights, kept so "reset" can return to them.
    //
    // Reset set every axis to 1 and cleared the metric weights, which is the
    // manifest's position only when the manifest declares three equal axes
    // and no metric weight. All three shipped examples do, so the two
    // agreed by coincidence; a project weighting accuracy at 0.5 would have
    // had "reset" move it somewhere it never asked for and call that the
    // default.
    B.DEFAULT_AXIS_W = Object.assign({}, B.state.axis);

    // Per-metric weights, declared in the manifest and until now discarded.
    //
    // The page seeded every metric at 1.0 while the exporter ranked with the
    // declared weight, so the two disagreed about the same candidates under
    // the same stated preferences -- and neither looked wrong on its own.
    // The building example declares `peak_window_skill` at 2.0 for a reason
    // it states: the demand charge is set in that window. Review finding H3.
    B.DEFAULT_METRIC_W = {};
    (B.DATA.metrics || []).forEach(m => {
      const w = Number(m.weight);
      B.DEFAULT_METRIC_W[m.name] = isFinite(w) && w > 0 ? w : 1;
    });
    B.state.metric = Object.assign({}, B.DEFAULT_METRIC_W);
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
      B.state.use = b.dataset.use; B.state.traces = null; B.state.origin = 0;
      // The axis and metric panels are rebuilt, not just re-rendered. Which
      // metrics a use can measure differs between the two halves, and the
      // coverage note under each slider is written when the row is built --
      // so without this the forecast view kept the simulation view's notes
      // and silently claimed an axis was scored when it was not.
      B.buildAxisWeights();
      B.buildMetricWeights();
      B.renderFooter();
      B.render();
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
    // Reset returns to what the MANIFEST declared, not to a flat 1.0.
    document.getElementById("reset").addEventListener("click", () => {
      B.AXES.forEach(a => {
        const w = (B.DEFAULT_AXIS_W || {})[a];
        B.state.axis[a] = w === undefined ? 1 : w;
        const n = document.getElementById("w-" + a); if (n) n.value = B.state.axis[a];
      });
      B.state.metric = Object.assign({}, B.DEFAULT_METRIC_W || {});
      B.state.traces = null;
      B.DATA.metrics.forEach(m => {
        const n = document.getElementById("m-" + m.name);
        if (n) n.value = B.state.metric[m.name] === undefined ? 1 : B.state.metric[m.name];
      });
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
      acceptanceChip();

    // What the acceptance threshold DID, not only what it says.
    //
    // This chip read "acceptance 4900 MSE" beside a table of 132 candidates,
    // none of which met it, because the exporter shipped the number and
    // nothing else. A reader had no way to tell the difference between a
    // requirement that had filtered the field and one that had been printed
    // at it. Now the chip names the outcome: how many models are in the
    // Rashomon set, or that the set is empty.
    function acceptanceChip() {
      const a = B.DATA.acceptance || {};
      const v = B.DATA.acceptance_mse;
      if (v === null || v === undefined) return "";
      if (a.empty) {
        return "<span class=\"warn\"><b>acceptance</b> " + B.esc(String(v)) +
          " MSE &mdash; NO candidate meets it (best " +
          B.fmt(a.best_loss, 1) + ")</span>";
      }
      if (!a.applied) {
        return "<span><b>acceptance</b> " + B.esc(String(v)) +
          " MSE <i>(not applied: " + B.esc(a.reason || "no measured loss") +
          ")</i></span>";
      }
      return "<span><b>acceptance</b> " + B.esc(String(v)) + " MSE &mdash; " +
        a.n_members + " of " + a.n_measured + " in the Rashomon set (" +
        B.fmt(a.ratio, 2) + ")</span>";
    }

    B.renderFooter();

    B.buildAxisWeights();
    B.buildMetricWeights();
    B.render();
  };
})(window.Bench);
