// Part of the Model Selection Bench. Assembled by dashboard/build.py.
(function (B) {
  "use strict";

  B.render = function render() {
    B.syncSegs();
    // Idempotent, and cheap: the charts are torn down and rebuilt on every
    // render, so the control has to be re-checked rather than attached once.
    if (B.attachExportButtons) B.attachExportButtons();
    const { rows, metrics, aw, poolSize } = B.scoreAll();
    const ranked = rows.filter(r => r.eligible);

    B.AXES.forEach(ax => {
      document.getElementById("pct-" + ax).textContent = Math.round(aw[ax] * 100) + "%";
    });
    B.DATA.metrics.forEach(m => {
      const n = document.getElementById("mv-" + m.name);
      if (n) n.textContent = (B.state.metric[m.name] === undefined ? 1 : B.state.metric[m.name]).toFixed(1);
    });

    // The summary used to read "N emit no distribution" for every exclusion,
    // which was true for exactly as long as that was the only way to be
    // excluded. Once the accuracy floor landed, the same sentence reported
    // 181 floored simulation candidates as models without a predictive
    // distribution -- a wrong statement carried by a right number, which is
    // the hardest kind to notice. It is built from the reasons now.
    const why = new Map();
    rows.filter(r => !r.eligible).forEach(r => {
      const k = r.ineligible_reason || "excluded";
      why.set(k, (why.get(k) || 0) + 1);
    });
    const parts = [...why.entries()]
      .sort((a, b) => b[1] - a[1])
      .map(([k, n]) => n + " " + k);
    document.getElementById("pool-meta").textContent =
      ranked.length + " of " + poolSize + " candidates ranked" +
      (parts.length ? " · " + parts.join(" · ") : "");

    B.renderRecommendation(ranked, metrics, aw);
    B.renderRunners(ranked);
    if (B.state.chart === "scatter") {
      B.renderChart(rows, aw);
      const order = B.AXES.slice().sort((a, b) => aw[b] - aw[a]);
      document.getElementById("chart-meta").textContent =
        "the two categories you weighted most, with " + order[2] + " as marker size";
    } else {
      B.renderTernary(rows, aw);
      document.getElementById("chart-meta").textContent =
        "all three categories at once — position is the balance between them, "
        + "size is the weighted score the ranking sorts on. A model strong on "
        + "all three sits at the centre whatever your weights are.";
    }
    // A forecast is read out along its horizon, not along the calendar, so
    // the two uses get different axes rather than one compromise.
    if (B.state.use === "forecast") B.renderLeadPlot(ranked);
    else B.renderSeries(ranked);
    B.renderProblem(ranked[0]);
    B.renderTable(ranked, metrics);
  }
})(window.Bench);
