// Part of the Model Selection Bench. Assembled by dashboard/build.py.
(function (B) {
  "use strict";

  B.renderProblem = function renderProblem(best) {
    const host = document.getElementById("problem");
    host.textContent = "";
    if (!best) { host.appendChild(B.el("p", "note", "No candidate selected.")); return; }
    const prob = B.DATA.uses[B.state.use].problems[best.c.ceiling_key];
    if (!prob) {
      // "No probe recorded for this input set" reads as a gap for THIS set,
      // with others presumably covered. Usually the truth is that the bench
      // ran no probes at all -- the flexibility ceiling is an extra
      // experiment, not a by-product of ranking -- and a reader who thinks
      // one input set was skipped will go looking for why.
      const any = Object.keys(
        (B.DATA.uses[B.state.use] || {}).problems || {}).length > 0;
      host.appendChild(B.el("p", "note", any
        ? "No flexibility probe was run for this input set."
        : "This bench ran no flexibility probes. The ceiling is a separate "
          + "experiment — fit a deliberately over-flexible model to each "
          + "input set to find the accuracy that set can support at all — "
          + "and nothing here depends on it."));
      return;
    }

    const ce = prob.ceiling, simple = ce.simple_suffices;
    host.appendChild(B.el("p", "note",
      "Input set <code style='font-family:var(--mono)'>" + B.esc(prob.feature_set) +
      "</code> with a " + prob.ma + "-hour " + B.esc(prob.align) + "-aligned window. " +
      "A deliberately flexible model estimates what accuracy is achievable; the simple class is judged against it."));

    const probe = B.el("div", "probe");
    const cell = (k, v, colour) => {
      const d = B.el("div", "cell");
      d.appendChild(B.el("div", "k", B.esc(k)));
      const val = B.el("div", "v", B.esc(v));
      if (colour) val.style.color = colour;
      d.appendChild(val);
      return d;
    };
    probe.appendChild(cell("flexible ceiling", B.fmt(ce.flexible_rmse, 3) + B.units()));
    probe.appendChild(cell("unregularised OLS", B.fmt(ce.ols_rmse, 3) + B.units()));
    probe.appendChild(cell("regularised linear", B.fmt(ce.regularised_linear_rmse, 3) + B.units(),
      simple ? "var(--good)" : undefined));
    probe.appendChild(cell("penalty for linear",
      (ce.linear_penalty_fraction >= 0 ? "+" : "") + B.fmt(ce.linear_penalty_fraction * 100, 1) + "%",
      simple ? "var(--good)" : "var(--warn)"));
    host.appendChild(probe);

    host.appendChild(B.el("div", "verdict " + (simple ? "simple" : "flex"),
      simple
        ? "<b>A simple model reaches the ceiling.</b> Added capacity has nothing to buy here, so the flexible classes were dropped on evidence rather than on preference."
        : "<b>Flexible classes retain a real advantage.</b> Insisting on a linear model costs " +
          B.fmt(ce.linear_penalty_fraction * 100, 1) + "% here, so trees and networks stay in the search."));

    const sl = B.el("div", "shortlist");
    const chosen = new Set(prob.shortlist);
    prob.shortlist.forEach(n => sl.appendChild(B.el("span", "chip in", B.esc(n))));
    (prob.rejected || []).forEach(r => { if (!chosen.has(r.model)) sl.appendChild(B.el("span", "chip", B.esc(r.model))); });
    host.appendChild(sl);

    if (prob.rejected && prob.rejected.length) {
      const ul = document.createElement("ul");
      ul.className = "rejected";
      prob.rejected.slice(0, 6).forEach(r => {
        ul.appendChild(B.el("li", null, "<code>" + B.esc(r.model) + "</code> — " + B.esc(r.reason)));
      });
      host.appendChild(ul);
    }
  }
})(window.Bench);
