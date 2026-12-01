// Part of the Model Selection Bench. Assembled by dashboard/build.py.
(function (B) {
  "use strict";

  B.renderChart = function renderChart(rows, aw) {
    const host = document.getElementById("chart");
    host.textContent = "";
    // Plot the two axes the user weighted most; encode the third as size.
    const order = B.AXES.slice().sort((a, b) => aw[b] - aw[a]);
    const xa = order[0], ya = order[1], sa = order[2];

    const W = 760, H = 380, m = { t: 14, r: 18, b: 52, l: 62 };
    const iw = W - m.l - m.r, ih = H - m.t - m.b;
    const X = v => m.l + v * iw, Y = v => m.t + (1 - v) * ih;

    const ns = "http://www.w3.org/2000/svg";
    const svg = document.createElementNS(ns, "svg");
    svg.setAttribute("viewBox", "0 0 " + W + " " + H);
    svg.setAttribute("role", "img");
    svg.setAttribute("aria-label", "Candidate models plotted by " + xa + " and " + ya);

    for (let i = 0; i <= 5; i++) {
      const t = i / 5;
      [["x", X(t), m.t, X(t), m.t + ih], ["y", m.l, Y(t), m.l + iw, Y(t)]].forEach(g => {
        const ln = document.createElementNS(ns, "line");
        ln.setAttribute("x1", g[1]); ln.setAttribute("y1", g[2]);
        ln.setAttribute("x2", g[3]); ln.setAttribute("y2", g[4]);
        ln.setAttribute("class", i === 0 ? "axis-line" : "grid-line");
        svg.appendChild(ln);
      });
      const tx = document.createElementNS(ns, "text");
      tx.setAttribute("x", X(t)); tx.setAttribute("y", m.t + ih + 17);
      tx.setAttribute("text-anchor", "middle"); tx.setAttribute("class", "ax-label");
      tx.textContent = t.toFixed(1); svg.appendChild(tx);
      const ty = document.createElementNS(ns, "text");
      ty.setAttribute("x", m.l - 9); ty.setAttribute("y", Y(t) + 3.5);
      ty.setAttribute("text-anchor", "end"); ty.setAttribute("class", "ax-label");
      ty.textContent = t.toFixed(1); svg.appendChild(ty);
    }

    const xt = document.createElementNS(ns, "text");
    xt.setAttribute("x", m.l + iw / 2); xt.setAttribute("y", H - 12);
    xt.setAttribute("text-anchor", "middle"); xt.setAttribute("class", "ax-title");
    xt.textContent = xa.toUpperCase() + " →"; svg.appendChild(xt);

    const yt = document.createElementNS(ns, "text");
    yt.setAttribute("transform", "rotate(-90 16 " + (m.t + ih / 2) + ")");
    yt.setAttribute("x", 16); yt.setAttribute("y", m.t + ih / 2);
    yt.setAttribute("text-anchor", "middle"); yt.setAttribute("class", "ax-title");
    yt.textContent = ya.toUpperCase() + " →"; svg.appendChild(yt);

    const ranked = rows.filter(r => r.eligible);
    ranked.slice().reverse().forEach(r => {
      const cc = document.createElementNS(ns, "circle");
      // A candidate with no score on a plotted axis has no position on it.
      // Drawing it at an invented midpoint would put it among candidates
      // that were actually measured there.
      if (r.axisScores[xa] === null || r.axisScores[ya] === null) return;
      cc.setAttribute("cx", X(r.axisScores[xa]));
      cc.setAttribute("cy", Y(r.axisScores[ya]));
      cc.setAttribute("r", 3.5 + 7 * (r.axisScores[sa] === null ? 0 : r.axisScores[sa]));
      cc.setAttribute("fill", B.FAMILY_COLOUR[r.c.family] || "#7A8A93");
      cc.setAttribute("fill-opacity", ".62");
      cc.setAttribute("class", "dot");
      const t = document.createElementNS(ns, "title");
      t.textContent = r.c.model_id + " — overall " + r.overall.toFixed(3);
      cc.appendChild(t);
      svg.appendChild(cc);
    });

    if (ranked.length) {
      const best = ranked[0];
      const star = document.createElementNS(ns, "circle");
      star.setAttribute("cx", X(best.axisScores[xa]));
      star.setAttribute("cy", Y(best.axisScores[ya]));
      star.setAttribute("r", 4 + 7 * (best.axisScores[sa] === null ? 0
                                      : best.axisScores[sa]) + 5);
      star.setAttribute("fill", "none");
      star.setAttribute("stroke", "var(--pick)");
      star.setAttribute("stroke-width", "2");
      svg.appendChild(star);
      const lbl = document.createElementNS(ns, "text");
      const lx = X(best.axisScores[xa]), ly = Y(best.axisScores[ya]);
      lbl.setAttribute("x", Math.min(lx + 16, m.l + iw - 4));
      lbl.setAttribute("y", Math.max(ly - 14, m.t + 10));
      lbl.setAttribute("text-anchor", lx > m.l + iw * 0.7 ? "end" : "start");
      lbl.setAttribute("class", "ax-title");
      lbl.setAttribute("fill", "var(--pick)");
      lbl.textContent = best.c.family + " · " + best.c.feature_set;
      svg.appendChild(lbl);
    }
    host.appendChild(svg);

    const leg = document.getElementById("chart-legend");
    leg.textContent = "";
    const fams = Array.from(new Set(ranked.map(r => r.c.family)));
    fams.forEach(f => {
      const s = B.el("span");
      const sw = B.el("span", "swatch"); sw.style.background = B.FAMILY_COLOUR[f] || "#7A8A93";
      s.appendChild(sw); s.appendChild(document.createTextNode(f));
      leg.appendChild(s);
    });
    leg.appendChild(B.el("span", null, "○ recommended · marker size = " + sa));
  }
})(window.Bench);
