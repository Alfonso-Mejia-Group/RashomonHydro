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

    // Which candidates are currently drawn in the Predicted vs Observed panel.
    //
    // No guard on B.state.chart. That state selects the UPPER chart and only
    // ever holds "ternary" or "scatter"; the series panel renders
    // unconditionally beneath it. Testing it against "series" -- a value it can
    // never hold -- left this set permanently empty, so nothing ever
    // highlighted. It passed every check because the checks set that
    // unreachable state themselves.
    const plotted = B.state.traces || new Set();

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
      const verdict = B.leaderVerdict(r.c);
      if (verdict) {
        cell += " <span class='tag-tied tag-" + verdict.kind + "'"
             + (verdict.title ? " title='" + B.esc(verdict.title) + "'" : "")
             + ">" + verdict.text + "</span>";
      }

      // A plotted row is marked in its TRACE's colour, not a generic
      // highlight. The table sits well below the plot, so "which of these is
      // the line I am looking at" is the question being answered, and a grey
      // tint cannot answer it. The table and the chips share an order, so row
      // index i is the chip's rank - 1 and the colours agree by construction.
      const td = B.el("td", null, cell);
      if (plotted.has(r.c._series_index)) {
        const colour = B.traceColour(r.c.family, i);
        td.style.boxShadow = "inset 4px 0 0 " + colour;
        cell = "<span class='row-swatch' style='background:" + colour + "'></span>" + cell;
        td.innerHTML = cell;
      }
      tr.appendChild(td);
      tr.appendChild(B.el("td", null, "<strong>"
        + (r.overall === null ? "—" : r.overall.toFixed(3)) + "</strong>"));
      B.AXES.forEach(a => {
        const v = r.axisScores[a];
        // An em dash where nothing was measured. A blank cell reads as a
        // rendering fault; a number reads as a measurement. Neither is true.
        if (v === null) { tr.appendChild(B.el("td", null, "—")); return; }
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
