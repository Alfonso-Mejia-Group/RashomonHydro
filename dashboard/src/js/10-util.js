// Part of the Model Selection Bench. Assembled by dashboard/build.py.
(function (B) {
  "use strict";

  B.fmt = (v, d) => (v === null || v === undefined || !isFinite(v)) ? "—" : Number(v).toFixed(d === undefined ? 2 : d);

  B.el = (t, c, h) => { const n = document.createElement(t); if (c) n.className = c; if (h !== undefined) n.innerHTML = h; return n; };

  B.esc = s => String(s).replace(/[&<>"]/g, c => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]));

  /**
   * The one label for a candidate, everywhere it is named.
   *
   * The plot chips and the results table used to build their own: the table
   * showed "family . feature_set  ma h align", the simulation chip dropped the
   * window and alignment, and the forecast chip showed the architecture alone --
   * so the same model appeared under three names and a chip could not be found
   * in the table beneath it. `model_id` is the only identifier guaranteed
   * unique (see the hyperparameter disambiguation), so it is the only one that
   * can be shared.
   */
  B.candidateLabel = function candidateLabel(c) {
    return c.model_id;
  }

  /** `true` for a reference forecast that fits nothing (persistence et al). */
  B.isBaseline = function isBaseline(c) {
    return (c.tags || []).indexOf("baseline") >= 0;
  }

  /** The label with its leading family segment emphasised. */
  B.candidateLabelHTML = function candidateLabelHTML(c) {
    const full = B.candidateLabel(c);
    const cuts = [full.indexOf(" \u00b7 "), full.indexOf("/")].filter(i => i > 0);
    if (!cuts.length) return "<strong>" + B.esc(full) + "</strong>";
    const i = Math.min.apply(null, cuts);
    return "<strong>" + B.esc(full.slice(0, i)) + "</strong>"
         + "<span class='lbl-rest'>" + B.esc(full.slice(i)) + "</span>";
  }

  B.normWeights = function normWeights(obj, keys) {
    const total = keys.reduce((a, k) => a + (obj[k] || 0), 0) || 1;
    const out = {};
    keys.forEach(k => out[k] = (obj[k] || 0) / total);
    return out;
  }
})(window.Bench);
