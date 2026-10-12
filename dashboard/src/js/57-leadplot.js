// Part of the Model Selection Bench. Assembled by dashboard/build.py.
//
// Forecast view: one issued forecast, drawn against LEAD TIME.
//
// The simulation panel plots calendar time, which is the right axis for a model
// that fills a completed record. A forecast is not consumed that way. It is
// issued at a cycle and read out to 384 hours, and the question is how the
// error grows along that horizon -- so lead is the axis, and every issued
// forecast starts again at zero.
//
// The observed trajectory is drawn over the top at the same leads, so the two
// are directly comparable: where the prediction departs from it, and at what
// lead, is the whole diagnostic.
(function (B) {
  "use strict";

  const NS = "http://www.w3.org/2000/svg";

  function el(name, attrs) {
    const n = document.createElementNS(NS, name);
    for (const k in attrs) n.setAttribute(k, attrs[k]);
    return n;
  }

  /**
   * The baseline candidate's trace for `win`, or null.
   *
   * Persistence is drawn ALWAYS and ranked NEVER. It is the yardstick the whole
   * panel is measured against, so letting it compete for one of five slots
   * would drop it from view exactly when the candidates start beating it --
   * which is the moment it matters most. Keeping it out of `ranked` also keeps
   * it out of the relative scores, which are normalised across the shown pool.
   */
  function baselineFor(win) {
    const S = B.FCSERIES && B.FCSERIES.series;
    if (!S) return null;
    const cands = (B.DATA.uses[B.state.use] || {}).candidates || [];
    return cands.filter(x => (x.tags || []).indexOf("baseline") >= 0)
      .map(c => {
        const entry = S[String(c._series_index)];
        const traces = entry && entry[win] ? entry[win] : null;
        return traces && traces.length ? { c: c, traces: traces } : null;
      }).filter(Boolean);
  }

  /** Traces for the current window, for the top-ranked candidates. */
  function chipsFor(ranked, win) {
    const S = B.FCSERIES && B.FCSERIES.series;
    if (!S) return [];
    return ranked.filter(r => (r.c.tags || []).indexOf("baseline") < 0)
                 .slice(0, 5).map((r, i) => {
      const entry = S[String(r.c._series_index)];
      return { rank: i + 1, row: r, idx: r.c._series_index,
               traces: entry && entry[win] ? entry[win] : null };
    });
  }

  B.renderLeadPlot = function renderLeadPlot(ranked) {
    const host = document.getElementById("series");
    const legend = document.getElementById("series-legend");
    const meta = document.getElementById("series-meta");
    host.textContent = ""; legend.textContent = "";

    if (!B.FCSERIES) {
      host.appendChild(B.el("p", "note",
        "No forecast traces in this build. Run "
        + "<code>python scripts/15_export_forecast_bench.py</code>, then rebuild."));
      return;
    }
    if (!ranked.length) {
      host.appendChild(B.el("p", "note", "No eligible candidate to plot."));
      return;
    }

    const win = B.state.window;
    const chips = chipsFor(ranked, win);
    const withTraces = chips.filter(c => c.traces && c.traces.length);
    if (!withTraces.length) {
      host.appendChild(B.el("p", "note",
        "No exported forecast for this window."));
      return;
    }

    if (B.state.traces === null) B.state.traces = new Set([withTraces[0].idx]);
    const active = withTraces.filter(c => B.state.traces.has(c.idx));
    // Deselecting every candidate shows no candidate. The panel previously fell
    // back to the top-ranked one, because `shown[0]` supplied both the origin
    // list and the observed trace -- so an empty selection drew a line nobody
    // had asked for, and it read as the plot ignoring the chips. Those two
    // things come off a reference trace instead, which is never drawn.
    const shown = active;
    const refSrc = withTraces[0].traces;

    // Which issued forecast? One origin at a time -- averaging trajectories
    // across origins would wash out exactly the departures worth seeing.
    //
    // Traces are matched by ORIGIN TIMESTAMP, never by position in the array.
    // Candidates exported in different runs carry different origin lists (a
    // 90-origin run and a 120-origin run take different strides through the
    // same window), so indexing by position silently drew one model's forecast
    // against another's observed -- which showed up as the baseline starting
    // somewhere the observed did not.
    const originList = refSrc.map(t => t.origin);
    if (B.state.origin == null || B.state.origin >= originList.length) B.state.origin = 0;
    const oi = B.state.origin;
    const originKey = originList[oi];
    const at = src => (src ? src.find(t => t.origin === originKey) || null : null);

    const H = B.FCSERIES.horizon_hours || 384;
    const W = 900, HT = 380, m = { t: 14, r: 14, b: 44, l: 54 };
    const iw = W - m.l - m.r, ih = HT - m.t - m.b;

    let lo = Infinity, hi = -Infinity;
    const consider = v => { if (v !== null && isFinite(v)) { if (v < lo) lo = v; if (v > hi) hi = v; } };
    // The observed trace is drawn whatever is selected, so it sets the extent
    // whatever is selected -- including when nothing is.
    const refT = at(refSrc);
    if (refT) refT.obs.forEach(consider);
    shown.forEach(c => {
      const t = at(c.traces); if (!t) return;
      t.pred.forEach(consider); t.obs.forEach(consider);
    });
    const bases = baselineFor(win).map(b => ({ c: b.c, t: at(b.traces) }))
                                  .filter(b => b.t);
    bases.forEach(b => b.t.pred.forEach(consider));

    // Under Probabilistic the envelope sets the extent, not the mean -- a band
    // that runs off the top of the panel reads as no band at all.
    const showBand = B.state.out === "probabilistic";
    if (showBand) {
      shown.forEach(c => {
        const t = at(c.traces);
        if (!t || !t.sd) return;
        for (let i = 0; i < t.pred.length; i++) {
          const m = t.pred[i], e = t.sd[i];
          if (m === null || e === null || !isFinite(m) || !isFinite(e)) continue;
          consider(m - 1.96 * e); consider(m + 1.96 * e);
        }
      });
    }
    if (!isFinite(lo)) { lo = 0; hi = 1; }
    const pad = (hi - lo) * 0.08 || 1;
    lo -= pad; hi += pad;

    const X = l => m.l + (l / H) * iw;
    const Y = v => m.t + (1 - (v - lo) / (hi - lo)) * ih;

    const svg = el("svg", {
      viewBox: "0 0 " + W + " " + HT, role: "img",
      "aria-label": "Predicted and observed water temperature against forecast lead time"
    });

    // y grid
    for (let i = 0; i <= 5; i++) {
      const v = lo + (hi - lo) * i / 5;
      svg.appendChild(el("line", { x1: m.l, y1: Y(v), x2: m.l + iw, y2: Y(v),
                                   class: i === 0 ? "axis-line" : "grid-line" }));
      const t = el("text", { x: m.l - 8, y: Y(v) + 3.5, "text-anchor": "end", class: "ax-label" });
      t.textContent = v.toFixed(1); svg.appendChild(t);
    }
    // x grid: day marks, because that is how a 16-day horizon is read
    for (let d = 0; d * 24 <= H; d += 2) {
      const l = d * 24;
      svg.appendChild(el("line", { x1: X(l), y1: m.t, x2: X(l), y2: m.t + ih, class: "grid-line" }));
      const t = el("text", { x: X(l), y: m.t + ih + 16, "text-anchor": "middle", class: "ax-label" });
      t.textContent = d === 0 ? "0" : "d" + d;
      svg.appendChild(t);
    }
    const xt = el("text", { x: m.l + iw / 2, y: HT - 10, "text-anchor": "middle", class: "ax-title" });
    xt.textContent = "LEAD TIME  →  " + H + " h";
    svg.appendChild(xt);
    const yt = el("text", { transform: "rotate(-90 14 " + (m.t + ih / 2) + ")",
                            x: 14, y: m.t + ih / 2, "text-anchor": "middle", class: "ax-title" });
    yt.textContent = (B.DATA.target || "TW") + " °C";
    svg.appendChild(yt);

    const path = (vals, leads) => {
      let d = "", pen = false;
      for (let i = 0; i < vals.length; i++) {
        const v = vals[i];
        if (v === null || v === undefined || !isFinite(v)) { pen = false; continue; }
        d += (pen ? "L" : "M") + X(leads[i]).toFixed(1) + " " + Y(v).toFixed(1) + " ";
        pen = true;
      }
      return d;
    };

    // Observed first and underneath, so the predictions read against it.
    const ref = at(refSrc);
    if (ref) svg.appendChild(el("path", { d: path(ref.obs, ref.lead), fill: "none",
                                 stroke: B.OBSERVED_COLOUR, "stroke-width": "1.8",
                                 "stroke-dasharray": B.OBSERVED_DASH,
                                 "stroke-opacity": ".9" }));
    // Envelopes first, so every line sits on top of them.
    //
    // Only architectures with a genuine lead-h posterior get one. The recursive
    // family deliberately has none: its one-step sd is not the sd at lead h,
    // and propagating it through 128 steps needs an ensemble, not a multiply.
    // Drawing the one-step number would put a band on the plot that means
    // something other than what it appears to mean.
    if (showBand) {
      shown.forEach(c => {
        const t = at(c.traces);
        if (!t || !t.sd) return;
        const colour = B.traceColour(c.row.c.family, c.rank - 1);
        const pts = [];
        for (let i = 0; i < t.pred.length; i++) {
          const m = t.pred[i], e = t.sd[i];
          if (m === null || e === null || !isFinite(m) || !isFinite(e)) continue;
          pts.push([t.lead[i], m - 1.96 * e, m + 1.96 * e]);
        }
        if (pts.length < 2) return;
        let d = "M" + X(pts[0][0]).toFixed(1) + " " + Y(pts[0][2]).toFixed(1);
        for (let i = 1; i < pts.length; i++)
          d += "L" + X(pts[i][0]).toFixed(1) + " " + Y(pts[i][2]).toFixed(1);
        for (let i = pts.length - 1; i >= 0; i--)
          d += "L" + X(pts[i][0]).toFixed(1) + " " + Y(pts[i][1]).toFixed(1);
        d += "Z";
        svg.appendChild(el("path", { d: d, fill: colour, "fill-opacity": ".13",
                                     stroke: "none" }));
      });
    }

    bases.forEach(b => {
      const colour = B.FAMILY_COLOUR[b.c.family] || "#E58B8B";
      svg.appendChild(el("path", {
        d: path(b.t.pred, b.t.lead), fill: "none", stroke: colour,
        "stroke-width": "1.6", "stroke-dasharray": "2 2"
      }));
      // No inline label: the legend chip names it, and at 384 hours the two
      // baselines converge closely enough that their labels collided with each
      // other and with the traces they are there to be compared against.
    });
    shown.forEach(c => {
      const t = at(c.traces); if (!t) return;
      svg.appendChild(el("path", { d: path(t.pred, t.lead), fill: "none",
                                   stroke: B.traceColour(c.row.c.family, c.rank - 1),
                                   "stroke-width": "1.5" }));
    });
    host.appendChild(svg);

    // ---- origin stepper -----------------------------------------------------
    const nav = B.el("div", "chips");
    const mk = (label, to, on) => {
      const b = B.el("button", "chip" + (on ? " on" : ""));
      b.type = "button"; b.dataset.origin = to;
      b.appendChild(document.createTextNode(label));
      return b;
    };
    nav.appendChild(B.el("span", "chip static", "issued"));
    originList.forEach((o, i) => nav.appendChild(mk(o.slice(5, 16).replace("T", " "), i, i === oi)));
    legend.appendChild(nav);

    // ---- candidate chips, with the error on THIS forecast --------------------
    chips.forEach(c => {
      const on = c.traces && B.state.traces.has(c.idx);
      const btn = B.el("button", "chip" + (on ? " on" : "") + (c.traces ? "" : " disabled"));
      btn.type = "button"; btn.dataset.idx = c.idx;
      if (!c.traces) btn.title = "No exported forecast for this candidate in this window.";
      const sw = B.el("span", "swatch");
      sw.style.background = B.traceColour(c.row.c.family, c.rank - 1);
      btn.appendChild(sw);

      let label = "#" + c.rank + " " + c.row.c.architecture;
      const t = at(c.traces);
      if (t) {
        let n = 0, se = 0;
        for (let i = 0; i < t.pred.length; i++) {
          const d = t.pred[i] - t.obs[i];
          if (isFinite(d)) { n++; se += d * d; }
        }
        if (n) label += "  RMSE " + Math.sqrt(se / n).toFixed(3) + " on this forecast";
        if (B.state.out === "probabilistic") {
          // The MEASURED share of observations the band caught, never a nominal
          // 95%: the GP's latent posterior has run far wider than its own error
          // on this data, and a band labelled 95% would be read as calibrated.
          const cov = c.row.c[(win === "holdout" ? "holdout_" : "") + "cover95"];
          label += t.sd
            ? (cov == null ? "  · band shown"
                           : "  · band covers " + Math.round(cov * 100) + "%")
            : "  · no interval (recursive)";
        }
      }
      btn.appendChild(document.createTextNode(label));
      legend.appendChild(btn);
    });

    bases.forEach(b => {
      const chip = B.el("span", "chip static");
      const sw = B.el("span", "swatch");
      sw.style.background = B.FAMILY_COLOUR[b.c.family] || "#E58B8B";
      chip.appendChild(sw);
      let txt = (b.c.family === "DampedPersistence"
                 ? "damped persistence" : "persistence") + " (baseline)";
      let n = 0, se = 0;
      for (let i = 0; i < b.t.pred.length; i++) {
        const d = b.t.pred[i] - b.t.obs[i];
        if (isFinite(d)) { n++; se += d * d; }
      }
      if (n) txt += "  RMSE " + Math.sqrt(se / n).toFixed(3);
      chip.appendChild(document.createTextNode(txt));
      legend.appendChild(chip);
    });

    const obsChip = B.el("span", "chip static");
    const osw = B.el("span", "swatch");
    osw.style.background = "transparent";
    osw.style.borderTop = "2px dashed " + B.OBSERVED_COLOUR;
    obsChip.appendChild(osw);
    obsChip.appendChild(document.createTextNode("observed"));
    legend.appendChild(obsChip);

    if (meta) {
      const w = B.FCSERIES.windows || {};
      meta.textContent =
        (win === "holdout"
          ? "held-out origins from " + w.test_start
          : "selection origins " + w.select_start + " → " + w.test_start)
        + "  ·  one issued forecast, " + H + " h horizon"
        + (w.interim ? "  ·  INTERIM WINDOWS: the GFS archive stops at "
             + "2023-05-31 and the gage is out 2022-07 to 2022-10, so these are "
             + "not the bench's own partitions and the forecast and simulation "
             + "halves are not yet comparable" : "");
    }
  };
})(window.Bench);
