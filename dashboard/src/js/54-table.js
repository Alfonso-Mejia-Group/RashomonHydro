// Part of the Model Selection Bench. Assembled by dashboard/build.py.
(function (B) {
  "use strict";

  B.renderTable = function renderTable(ranked, metrics) {
    const t = document.getElementById("table");
    t.textContent = "";
    const thead = document.createElement("thead");
    const hr = document.createElement("tr");
    hr.appendChild(B.el("th", null, "Candidate"));
    hr.appendChild(B.el("th", null, "Overall"));
    B.AXES.forEach(a => hr.appendChild(B.el("th", null, B.esc(a.slice(0, 6)))));
    metrics.forEach(m => {
      const th = B.el("th", null, B.esc(m.name.replace(/_/g, " ").replace(/ (skill|robustness|surface|attribution|transparency)/, "<br>$1")));
      th.title = m.description;
      hr.appendChild(th);
    });
    thead.appendChild(hr); t.appendChild(thead);

    // Which candidates are currently drawn. Only meaningful on the series
    // panel; elsewhere nothing is highlighted rather than everything.
    const plotted = (B.state.chart === "series" && B.state.traces)
      ? B.state.traces : new Set();

    const tb = document.createElement("tbody");
    ranked.slice(0, 40).forEach((r, i) => {
      const tr = document.createElement("tr");
      const cls = [];
      if (i === 0) cls.push("top1");
      // Whatever is drawn above is highlighted here, so a trace can be found in
      // the table without reading labels off against each other.
      if (plotted.has(r.c._series_index)) cls.push("plotted");
      if (B.isBaseline(r.c)) cls.push("baseline-row");
      if (cls.length) tr.className = cls.join(" ");

      let cell = B.candidateLabelHTML(r.c);
      if (B.isBaseline(r.c)) cell += " <span class='tag-base'>baseline</span>";
      tr.appendChild(B.el("td", null, cell));
      tr.appendChild(B.el("td", null, "<strong>" + r.overall.toFixed(3) + "</strong>"));
      B.AXES.forEach(a => {
        const v = r.axisScores[a];
        tr.appendChild(B.el("td", null,
          "<span class='cellbar' style='width:" + (v * 26).toFixed(0) + "px'></span>" + v.toFixed(2)));
      });
      metrics.forEach(m => {
        const s = r.ms[m.name];
        const raw = r.c[m.name];
        const td = B.el("td", (raw === null || raw === undefined) ? "dim" : null,
          s === undefined ? "—" : s.toFixed(2));
        if (raw !== null && raw !== undefined && isFinite(raw)) td.title = m.name + " raw: " + Number(raw).toPrecision(4);
        tr.appendChild(td);
      });
      tb.appendChild(tr);
    });
    t.appendChild(tb);
  }
})(window.Bench);
