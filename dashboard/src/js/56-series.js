// Part of the Model Selection Bench. Assembled by dashboard/build.py.
//
// Predicted against observed, for the top-ranked candidates.
//
// The metrics say a model is good; they do not say how it is wrong. A trace
// does: a constant offset is a bias, a shifted peak is a lag, a flattened
// summer is a model that never learned the season. Two candidates can sit a
// thousandth apart on level skill and fail in entirely different ways, which
// is the whole reason the Rashomon set is worth looking at rather than
// collapsing to a single number.
//
// Only candidates that reach the top five somewhere on the weight simplex have
// exported traces (scripts/13_export_series.py). A candidate outside that set
// can still be ranked here, so its chip is shown disabled rather than hidden --
// silently dropping it would misrepresent the ranking.
//
// The x scale is TIME, not array position. Candidates with different moving
// averages or alignments survive dropna and the embargo differently, so their
// series have different lengths and different timestamps. Indexing by position
// would silently shear them against each other; indexing by the epoch-hour
// stamps each frame carries lets any mix of transformations overlay correctly.
(function (B) {
  "use strict";

  const NS = "http://www.w3.org/2000/svg";
  const SHOWN = 5;              // chips offered
  const MS_PER_HOUR = 3600000;

  function el(name, attrs) {
    const n = document.createElementNS(NS, name);
    for (const k in attrs) n.setAttribute(k, attrs[k]);
    return n;
  }

  function stats(pred, obs) {
    let n = 0, se = 0, sum = 0, amax = 0;
    for (let i = 0; i < obs.length; i++) {
      const p = pred[i], o = obs[i];
      if (p === null || o === null || !isFinite(p) || !isFinite(o)) continue;
      const d = p - o;
      n++; se += d * d; sum += d;
      if (Math.abs(d) > amax) amax = Math.abs(d);
    }
    if (!n) return null;
    return { rmse: Math.sqrt(se / n), bias: sum / n, max: amax, n: n };
  }

  /** Which candidates get a chip: the current top `SHOWN`, in rank order. */
  function chipsFor(ranked) {
    return ranked.slice(0, SHOWN).map((r, i) => ({
      rank: i + 1,
      row: r,
      idx: r.c._series_index,
      trace: B.SERIES && B.SERIES.series[B.state.use]
        ? B.SERIES.series[B.state.use][String(r.c._series_index)] : null
    }));
  }

  B.renderSeries = function renderSeries(ranked) {
    const host = document.getElementById("series");
    const legend = document.getElementById("series-legend");
    if (!host) return;
    host.textContent = "";
    legend.textContent = "";

    if (!B.SERIES) {
      host.appendChild(B.el("p", "note",
        "No prediction traces in this build. Run "
        + "<code>python scripts/13_export_series.py</code>, then rebuild."));
      return;
    }
    if (!ranked.length) {
      host.appendChild(B.el("p", "note", "No eligible candidate to plot."));
      return;
    }

    const chips = chipsFor(ranked);
    // Default selection: the recommendation alone. Adding more is one click,
    // and starting with five overlaid traces reads as noise.
    if (B.state.traces === null) B.state.traces = new Set([chips[0].idx]);
    const active = chips.filter(c => c.trace && B.state.traces.has(c.idx));

    const win = B.state.window;
    const frameKey = (active[0] || chips.find(c => c.trace) || {}).trace;
    if (!frameKey) {
      host.appendChild(B.el("p", "note",
        "None of the top " + SHOWN + " candidates has an exported trace."));
      return;
    }

    const baseFrame = (active[0] || chips.find(c => c.trace)).trace.frame;
    const frame = B.SERIES.frames[baseFrame][win];
    const t = frame.t, obs = frame.obs;

    // Time domain spanning the observed record and every active trace.
    let t0 = t[0], t1 = t[t.length - 1];
    active.forEach(c => {
      const ft = B.SERIES.frames[c.trace.frame][win].t;
      if (ft.length) {
        if (ft[0] < t0) t0 = ft[0];
        if (ft[ft.length - 1] > t1) t1 = ft[ft.length - 1];
      }
    });
    if (!(t1 > t0)) t1 = t0 + 1;

    const W = 900, H = 380, m = { t: 14, r: 14, b: 44, l: 54 };
    const iw = W - m.l - m.r, ih = H - m.t - m.b;

    let lo = Infinity, hi = -Infinity;
    const consider = v => { if (v !== null && isFinite(v)) { if (v < lo) lo = v; if (v > hi) hi = v; } };
    obs.forEach(consider);
    active.forEach(c => c.trace[win].forEach(consider));
    if (!isFinite(lo)) { lo = 0; hi = 1; }
    const pad = (hi - lo) * 0.06 || 1;
    lo -= pad; hi += pad;

    const X = h => m.l + ((h - t0) / (t1 - t0)) * iw;
    // Anything beyond twice the nominal sampling step is a real hole, not the
    // ordinary spacing between stored samples.
    const gapHours = 2 * (B.SERIES.frames[baseFrame].step_hours || 1);
    const Y = v => m.t + (1 - (v - lo) / (hi - lo)) * ih;

    const svg = el("svg", {
      viewBox: "0 0 " + W + " " + H, role: "img",
      "aria-label": "Predicted and observed " + B.esc(B.DATA.target) + " over the "
        + win + " window"
    });

    // y grid
    const ticks = 5;
    for (let i = 0; i <= ticks; i++) {
      const v = lo + (hi - lo) * i / ticks;
      svg.appendChild(el("line", {
        x1: m.l, y1: Y(v), x2: m.l + iw, y2: Y(v),
        class: i === 0 ? "axis-line" : "grid-line"
      }));
      const lbl = el("text", {
        x: m.l - 8, y: Y(v) + 3.5, "text-anchor": "end", class: "ax-label"
      });
      lbl.textContent = v.toFixed(1);
      svg.appendChild(lbl);
    }

    // x ticks: month boundaries, read off the epoch-hour stamps
    let lastMonth = null;
    t.forEach((h, i) => {
      const d = new Date(h * MS_PER_HOUR);
      const mo = d.getUTCMonth();
      if (mo !== lastMonth) {
        lastMonth = mo;
        if (i === 0) return;
        svg.appendChild(el("line", {
          x1: X(h), y1: m.t, x2: X(h), y2: m.t + ih, class: "grid-line"
        }));
        const lbl = el("text", {
          x: X(h), y: m.t + ih + 16, "text-anchor": "middle", class: "ax-label"
        });
        lbl.textContent = d.toLocaleString("en", { month: "short", timeZone: "UTC" })
          + " " + String(d.getUTCFullYear()).slice(2);
        svg.appendChild(lbl);
      }
    });

    // Lift the pen across a real time gap rather than joining the endpoints.
    //
    // The Taildeck gage goes offline for long stretches -- 36 gaps totalling
    // 947 hours in the held-out window, the longest 567 hours (23 days) in
    // August 2024. Drawing straight from the last point before a gap to the
    // first after it invents a smooth interpolation across three weeks of
    // nothing, and at this width it is indistinguishable from real data. The
    // x scale is already time, so the horizontal extent of a gap is honest;
    // what was dishonest was the line spanning it.
    const gapAfter = (times, i) =>
      i + 1 < times.length && (times[i + 1] - times[i]) > gapHours;

    const path = (vals, times) => {
      let d = "", pen = false;
      for (let i = 0; i < vals.length; i++) {
        const v = vals[i];
        if (v === null || v === undefined || !isFinite(v)) { pen = false; continue; }
        d += (pen ? "L" : "M") + X(times[i]).toFixed(1) + " " + Y(v).toFixed(1) + " ";
        pen = true;
        if (gapAfter(times, i)) pen = false;
      }
      return d;
    };

    // Shade the holes before anything else is drawn.
    //
    // A broken line shows a gap only by absence, which at this width reads as
    // "nothing happened" rather than "nothing was recorded". Shading states it.
    // The observed record's own time index defines the holes: these are hours
    // the gage did not report.
    // Two different kinds of hole, and both have to be shaded.
    //
    //  - a jump in the timestamps: no row at all, because a PREDICTOR was
    //    missing, so nothing can be predicted there either;
    //  - a run of null observations on a continuous time index: the gage was
    //    down but every predictor was present, so the prediction line
    //    legitimately continues straight through while the observed one stops.
    //
    // The second kind only exists since the target became a left join. Before
    // that those hours were deleted outright and showed up as the first kind.
    // The two kinds of hole are not equivalent and are not drawn the same.
    //
    //   gage down   - observations missing, predictors complete. The
    //                 prediction runs straight through; only the observed
    //                 line stops. Shaded lightly.
    //   no inputs   - no row at all, because a predictor was missing or its
    //                 window had too few samples. Nothing can be predicted
    //                 either, so every line stops. Shaded harder.
    //
    // Before the target became a left join both looked identical, because the
    // inner join deleted the first kind outright.
    let gageHours = 0, gageRuns = 0, inputHours = 0, inputRuns = 0;
    const shade = (h0, h1, kind) => {
      if (kind === "gage") { gageRuns++; gageHours += (h1 - h0); }
      else { inputRuns++; inputHours += (h1 - h0); }
      svg.appendChild(el("rect", {
        x: X(h0), y: m.t, width: Math.max(X(h1) - X(h0), 0.6), height: ih,
        fill: kind === "gage" ? "var(--ink-3)" : "var(--warn)",
        "fill-opacity": kind === "gage" ? ".07" : ".12"
      }));
    };
    let runStart = null;
    for (let i = 0; i < t.length; i++) {
      const missing = obs[i] === null || obs[i] === undefined || !isFinite(obs[i]);
      if (missing && runStart === null) runStart = i > 0 ? i - 1 : i;
      if (!missing && runStart !== null) { shade(t[runStart], t[i], "gage"); runStart = null; }
      if (!missing && i + 1 < t.length && (t[i + 1] - t[i]) > gapHours) {
        shade(t[i], t[i + 1], "inputs");
      }
    }
    if (runStart !== null) shade(t[runStart], t[t.length - 1], "gage");

    // Uncertainty bands next, so they sit beneath every line.
    //
    // Only models that emit a distribution have one. The band is the LATENT
    // interval -- the same quantity scoring.py feeds to CRPS -- not a predictive
    // interval for a new observation, because the predictive form in
    // models.py adds the GP's regularisation parameter as if it were noise
    // variance and produces a band about 20 degC wide. The chip reports the
    // band's MEASURED coverage so it is never mistaken for a nominal 95%.
    active.forEach(c => {
      const sd = c.trace[win + "_sd"];
      if (!sd) return;
      const ft = B.SERIES.frames[c.trace.frame][win].t;
      const mu = c.trace[win];
      // One filled polygon per contiguous run, for the same reason the lines
      // break: a single polygon would bridge the gap and shade it.
      let d = "", up = "", dn = [];
      const flush = () => {
        if (up) d += up + dn.reverse().join("") + "Z ";
        up = ""; dn = [];
      };
      for (let i = 0; i < mu.length; i++) {
        const v = mu[i], e = sd[i];
        if (v === null || e === null || !isFinite(v) || !isFinite(e)) { flush(); continue; }
        up += (up ? "L" : "M") + X(ft[i]).toFixed(1) + " " + Y(v + 1.96 * e).toFixed(1) + " ";
        dn.push("L" + X(ft[i]).toFixed(1) + " " + Y(v - 1.96 * e).toFixed(1) + " ");
        if (gapAfter(ft, i)) flush();
      }
      flush();
      if (!d) return;
      svg.appendChild(el("path", {
        d: d,
        fill: B.FAMILY_COLOUR[c.row.c.family] || "#7A8A93",
        "fill-opacity": ".13", stroke: "none"
      }));
    });

    active.forEach(c => {
      const ft = B.SERIES.frames[c.trace.frame][win].t;
      svg.appendChild(el("path", {
        d: path(c.trace[win], ft), fill: "none",
        stroke: B.traceColour(c.row.c.family, c.rank - 1),
        "stroke-width": "1.4", "stroke-opacity": ".95"
      }));
    });

    // Observed LAST, so it sits on top of every prediction.
    //
    // SVG has no z-index: paint order is document order, so whatever is
    // appended last wins. This used to be drawn before the traces, which put
    // the one line a reader checks everything else against underneath them --
    // and with eight traces active the black line was mostly hidden exactly
    // where the predictions disagree, which is the only place it matters.
    //
    // Full opacity for the same reason. It is the reference, not another
    // series competing for attention.
    svg.appendChild(el("path", {
      d: path(obs, t), fill: "none", stroke: B.OBSERVED_COLOUR,
      "stroke-dasharray": B.OBSERVED_DASH,
      "stroke-width": "1.5", "stroke-opacity": "1"
    }));

    const yt = el("text", {
      transform: "rotate(-90 14 " + (m.t + ih / 2) + ")",
      x: 14, y: m.t + ih / 2, "text-anchor": "middle", class: "ax-title"
    });
    yt.textContent = B.SERIES.target + B.units();
    svg.appendChild(yt);

    host.appendChild(svg);

    // ---- chips + per-trace error, on the window being shown ----------------
    chips.forEach(c => {
      const on = c.trace && B.state.traces.has(c.idx);
      const btn = B.el("button", "chip" + (on ? " on" : "") + (c.trace ? "" : " disabled"));
      btn.type = "button";
      btn.dataset.idx = c.idx;
      if (!c.trace) {
        btn.title = "No exported trace: this candidate never reaches the top "
          + SHOWN + " anywhere on the weight simplex, so 13_export_series.py "
          + "did not export it. Re-run it with a larger --top to include it.";
      }

      const sw = B.el("span", "swatch");
      sw.style.background = B.FAMILY_COLOUR[c.row.c.family] || "#7A8A93";
      btn.appendChild(sw);

      let label = "#" + c.rank + " " + B.candidateLabel(c.row.c);
      if (c.trace) {
        // Score against the candidate's OWN frame. Different transformations
        // keep different rows, so comparing a trace to another frame's observed
        // array position-by-position would pair mismatched timestamps and
        // report an error that is mostly misalignment.
        const ci = c.trace[win + "_ci"];
        if (ci && ci.rmse !== undefined) {
          // The interval comes from a moving-block bootstrap: residual lag-1
          // autocorrelation here is ~0.95, so n_eff is nearer 100 than 4501 and
          // an i.i.d. interval would be about nine times too narrow.
          label += "  RMSE " + ci.rmse.toFixed(3)
                 + " [" + ci.rmse_lo.toFixed(3) + "–" + ci.rmse_hi.toFixed(3) + "]";
        } else {
          const st = stats(c.trace[win], B.SERIES.frames[c.trace.frame][win].obs);
          if (st) label += "  RMSE " + st.rmse.toFixed(3);
        }
        const st = stats(c.trace[win], B.SERIES.frames[c.trace.frame][win].obs);
        if (st) label += " · bias " + (st.bias >= 0 ? "+" : "") + st.bias.toFixed(3);
        const cov = c.trace[win + "_cover95"];
        if (cov !== undefined && cov !== null) {
          label += " · band covers " + Math.round(cov * 100) + "%";
        }
        btn.title = c.row.c.model_id + " — " + c.trace.frame;
      }
      btn.appendChild(document.createTextNode(label));
      legend.appendChild(btn);
    });

    const obsChip = B.el("span", "chip static");
    const osw = B.el("span", "swatch");
    osw.style.background = B.OBSERVED_COLOUR;
    osw.style.height = "0";
    osw.style.borderTop = "2px dashed " + B.OBSERVED_COLOUR;
    obsChip.appendChild(osw);
    obsChip.appendChild(document.createTextNode("observed"));
    legend.appendChild(obsChip);

    const meta = document.getElementById("series-meta");
    if (meta) {
      const w = B.DATA.windows;
      const parts = [];
      if (gageRuns) {
        parts.push(gageRuns + " gage outage" + (gageRuns === 1 ? "" : "s") + " ("
          + Math.round(gageHours) + " h) — prediction continues");
      }
      if (inputRuns) {
        parts.push(inputRuns + " input gap" + (inputRuns === 1 ? "" : "s") + " ("
          + Math.round(inputHours) + " h) — nothing predictable");
      }
      const holes = parts.length ? "  ·  " + parts.join("  ·  ") : "";
      meta.textContent = win === "holdout"
        ? "held-out window " + w.test_start + " → " + w.test_end
          + ", never used for ranking · " + B.SERIES.frames[baseFrame].step_hours
          + "-hourly"
        : "selection window " + (w.select_start || w.train_end) + " → "
          + (w.select_end || w.test_start) + ", the window the ranking used · "
          + B.SERIES.frames[baseFrame].step_hours + "-hourly";
      meta.textContent += holes;
    }
  };
})(window.Bench);
