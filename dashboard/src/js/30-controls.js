// Part of the Model Selection Bench. Assembled by dashboard/build.py.
(function (B) {
  "use strict";

  B.buildAxisWeights = function buildAxisWeights() {
    const host = document.getElementById("axis-weights");
    host.textContent = "";
    B.AXES.forEach(ax => {
      const row = B.el("div", "wrow");
      const lab = B.el("div", "wlab");
      lab.appendChild(B.el("span", "wname", B.esc(ax[0].toUpperCase() + ax.slice(1))));
      const pct = B.el("span", "wpct"); pct.id = "pct-" + ax;
      lab.appendChild(pct);
      row.appendChild(lab);
      const inp = document.createElement("input");
      inp.type = "range"; inp.min = "0"; inp.max = "5"; inp.step = "0.5";
      inp.value = B.state.axis[ax]; inp.id = "w-" + ax;
      inp.setAttribute("aria-label", ax + " weight");
      inp.addEventListener("input", () => { B.state.axis[ax] = parseFloat(inp.value); B.render(); });
      row.appendChild(inp);
      row.appendChild(B.el("div", "step-note", B.esc(B.AXIS_BLURB[ax])));
      row.lastChild.style.margin = "0";
      host.appendChild(row);
    });
  }

  B.buildMetricWeights = function buildMetricWeights() {
    const host = document.getElementById("metric-weights");
    host.textContent = "";
    B.AXES.forEach(ax => {
      const g = B.el("div", "mgroup");
      g.appendChild(B.el("h4", null, B.esc(ax)));
      B.DATA.metrics.filter(m => m.axis === ax).forEach(m => {
        const row = B.el("div", "mrow");
        const lab = document.createElement("label");
        lab.setAttribute("for", "m-" + m.name);
        lab.textContent = m.name.replace(/_/g, " ");
        lab.title = m.description;
        row.appendChild(lab);
        const wrap = B.el("div");
        const inp = document.createElement("input");
        inp.type = "range"; inp.min = "0"; inp.max = "3"; inp.step = "0.5";
        inp.value = B.state.metric[m.name] === undefined ? 1 : B.state.metric[m.name];
        inp.id = "m-" + m.name;
        inp.addEventListener("input", () => { B.state.metric[m.name] = parseFloat(inp.value); B.render(); });
        wrap.appendChild(inp);
        row.appendChild(wrap);
        const v = B.el("div", "mval"); v.id = "mv-" + m.name;
        row.appendChild(v);
        g.appendChild(row);
      });
      host.appendChild(g);
    });
  }

  B.syncSegs = function syncSegs() {
    document.querySelectorAll("#use-seg button").forEach(b =>
      b.setAttribute("aria-pressed", String(b.dataset.use === B.state.use)));
    document.querySelectorAll("#out-seg button").forEach(b =>
      b.setAttribute("aria-pressed", String(b.dataset.out === B.state.out)));
    document.querySelectorAll("#chart-seg button").forEach(b =>
      b.setAttribute("aria-pressed", String(b.dataset.chart === B.state.chart)));
    document.querySelectorAll("#window-seg button").forEach(b =>
      b.setAttribute("aria-pressed", String(b.dataset.window === B.state.window)));
  }
})(window.Bench);
