// Part of the Model Selection Bench. Assembled by dashboard/build.py.
(function (B) {
  "use strict";

  B.fmt = (v, d) => (v === null || v === undefined || !isFinite(v)) ? "—" : Number(v).toFixed(d === undefined ? 2 : d);

  B.el = (t, c, h) => { const n = document.createElement(t); if (c) n.className = c; if (h !== undefined) n.innerHTML = h; return n; };

  B.esc = s => String(s).replace(/[&<>"]/g, c => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]));

  B.normWeights = function normWeights(obj, keys) {
    const total = keys.reduce((a, k) => a + (obj[k] || 0), 0) || 1;
    const out = {};
    keys.forEach(k => out[k] = (obj[k] || 0) / total);
    return out;
  }
})(window.Bench);
