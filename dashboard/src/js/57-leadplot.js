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
   * Chips for this window: the top five, plus any baseline that missed them.
   *
   * The baselines used to be filtered out of the ranking here and drawn
   * unconditionally, on the reasoning that a yardstick should not compete for a
   * slot. That hid the more interesting fact. Persistence and damped
   * persistence are scored on the same footing as everything else, so when one
   * of them places in the top five that IS the result -- it says the fitted
   * models have not earned their maintenance cost on this window -- and a
   * panel that quietly excluded them could never show it.
   *
   * So they rank normally and are marked where they land. They are also
   * appended when they miss the cut, because a reference you cannot draw is not
   * serving as a reference.
   */
  function chipsFor(ranked, win) {
    const S = B.FCSERIES && B.FCSERIES.series;
    if (!S) return [];
    const take = r => {
      const entry = S[String(r.c._series_index)];
      return { rank: ranked.indexOf(r) + 1, row: r, idx: r.c._series_index,
               baseline: B.isBaseline(r.c),
               traces: entry && entry[win] ? entry[win] : null };
    };
    const top = ranked.slice(0, 5);
    const extraBaselines = ranked.filter(
      r => B.isBaseline(r.c) && top.indexOf(r) < 0);
    return top.concat(extraBaselines).map(take);
  }

  B.renderLeadPlot = function renderLeadPlot(ranked) {
    const host = document.getElementById("series");
    const legend = document.getElementById("series-legend");
    const meta = document.getElementById("series-meta");
    host.textContent = ""; legend.textContent = "";

    if (!B.FCSERIES) {
      // Was: "run scripts/15_export_forecast_bench.py". That script belongs
      // to one project, and a bench built from somebody else's manifest was
      // being told to run it -- an instruction that cannot work, pointing at
      // a file they do not have. Say what is absent and let the project say
      // how it is produced.
      host.appendChild(B.el("p", "note",
        "This bench carries no forecast trajectories, so there is nothing "
        + "to draw here. The forecast SCORES above are complete; only the "
        + "per-origin traces are missing."));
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

    if (B.state.traces === null) {
      // Opens on the leading candidate plus the baselines, so the comparison
      // that matters is on screen before anything is clicked. Either can be
      // switched off like any other trace.
      B.state.traces = new Set(
        withTraces.filter((c, i) => i === 0 || c.baseline).map(c => c.idx));
    }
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
    const W = 900, HT = 400, m = { t: 14, r: 14, b: 64, l: 54 };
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

    // Under Probabilistic the envelope sets the extent, not the mean -- a band
    // that runs off the top of the panel reads as no band at all.
    const showBand = B.state.out === "probabilistic";
    if (showBand) {
      shown.forEach(c => {
        const t = at(c.traces);
        if (!t || !t.sd) return;
        for (let i = 0; i < t.pred.length; i++) {
          const mu = t.pred[i], e = t.sd[i];
          if (mu === null || e === null || !isFinite(mu) || !isFinite(e)) continue;
          consider(mu - 1.96 * e); consider(mu + 1.96 * e);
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
      "aria-label": "Predicted and observed " + B.esc(B.DATA.target) + " against forecast lead time"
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
    // Coverage ribbon: where along the horizon the verifying record actually
    // exists. Coverage is NOT uniform -- an origin issued in mid-July has its
    // short leads land in July and survive while its long leads fall in the
    // August gage hole -- so a single coverage figure for the window hides
    // which part of the curve is thinly evidenced. Drawn under the axis so it
    // reads as a property of the lead, not of a candidate.
    const covByLead = (shown[0] && shown[0].row.c[
      (win === "holdout" ? "holdout_" : "") + "rows_verified_by_lead"]) || null;
    if (covByLead) {
      const leads = Object.keys(covByLead).map(Number).sort((a, b) => a - b);
      const ry = m.t + ih + 24, rh = 5;
      leads.forEach((L, i) => {
        const x0 = X(L), x1 = X(i + 1 < leads.length ? leads[i + 1] : L + 3);
        const c = covByLead[L];
        svg.appendChild(el("rect", {
          x: x0.toFixed(1), y: ry, width: Math.max(0.6, x1 - x0).toFixed(1),
          height: rh, fill: "var(--ink-3)",
          "fill-opacity": (0.10 + 0.70 * (1 - c)).toFixed(2)
        }));
      });
      const worst = Math.min.apply(null, leads.map(L => covByLead[L]));
      const cl = el("text", { x: m.l, y: ry + rh + 11, class: "ax-label" });
      cl.textContent = "verifying coverage — darker is thinner (min "
        + Math.round(worst * 100) + "%)";
      svg.appendChild(cl);
    }

    const xt = el("text", { x: m.l + iw / 2, y: HT - 10, "text-anchor": "middle", class: "ax-title" });
    xt.textContent = "LEAD TIME  →  " + H + " h";
    svg.appendChild(xt);
    const yt = el("text", { transform: "rotate(-90 14 " + (m.t + ih / 2) + ")",
                            x: 14, y: m.t + ih / 2, "text-anchor": "middle", class: "ax-title" });
    yt.textContent = (B.DATA.target || "") + B.units();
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

    const ref = at(refSrc);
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

    shown.forEach(c => {
      const t = at(c.traces); if (!t) return;
      svg.appendChild(el("path", Object.assign({
        d: path(t.pred, t.lead), fill: "none",
        stroke: B.traceColour(c.row.c.family, c.rank - 1),
        "stroke-width": c.baseline ? "1.6" : "1.5"
      }, c.baseline ? { "stroke-dasharray": "2 2" } : {})));
    });

    // Observed LAST, so it sits on top of every prediction and envelope.
    //
    // SVG has no z-index: paint order is document order. This was drawn
    // first, and with several traces and their shaded bands over it the one
    // line a reader checks everything against was the hardest to see --
    // worst exactly where the predictions diverge, which is the only place
    // it is being read.
    if (ref) svg.appendChild(el("path", { d: path(ref.obs, ref.lead), fill: "none",
                                 stroke: B.OBSERVED_COLOUR, "stroke-width": "1.8",
                                 "stroke-dasharray": B.OBSERVED_DASH,
                                 "stroke-opacity": "1" }));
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
      else {
        // A pooled RMSE weights hour 3 and hour 384 alike while the error grows
        // roughly fivefold between them, so the scalar on the chip describes no
        // lead in particular. The bands say what it is hiding.
        const bands = c.row.c[(win === "holdout" ? "holdout_" : "") + "rmse_by_band"];
        if (bands) {
          btn.title = "RMSE by lead band — "
            + Object.keys(bands).map(k => k + ": " + bands[k]).join("   ");
        }
      }
      const sw = B.el("span", "swatch");
      sw.style.background = B.traceColour(c.row.c.family, c.rank - 1);
      btn.appendChild(sw);

      let label = "#" + c.rank + " " + B.candidateLabel(c.row.c);
      const t = at(c.traces);
      if (t) {
        let n = 0, se = 0;
        for (let i = 0; i < t.pred.length; i++) {
          const d = t.pred[i] - t.obs[i];
          if (isFinite(d)) { n++; se += d * d; }
        }
        if (n) label += "  RMSE " + Math.sqrt(se / n).toFixed(3) + " on this forecast";
        if (B.state.out === "probabilistic") {
          // The MEASURED share of observations the band caught, never a
          // nominal 95%. The GP's noise is fitted now, so the band is no
          // longer wildly wider than its own errors -- but fitted is not
          // calibrated: it is estimated on the training record, and a
          // deployment window harder than that record will be under-covered
          // with nothing in the model able to see it coming. A label reading
          // "95%" would assert exactly what has not been established.
          const cov = c.row.c[(win === "holdout" ? "holdout_" : "") + "cover95"];
          label += t.sd
            ? (cov == null ? "  · band shown"
                           : "  · band covers " + Math.round(cov * 100) + "%")
            : "  · no interval (recursive)";
        }
      }
      btn.appendChild(document.createTextNode(label));
      const verdict = B.leaderVerdict(c.row.c);
      if (verdict && (verdict.kind === "tied" || verdict.kind === "ahead")) {
        const vt = B.el("span", "tag-tied tag-" + verdict.kind);
        vt.textContent = verdict.text;
        if (verdict.title) vt.title = verdict.title;
        btn.appendChild(vt);
      }
      if (c.baseline) {
        const tag = B.el("span", "tag-base");
        // Placing in the top five is the point worth marking: it says the
        // fitted models did not beat a reference that fits nothing.
        tag.textContent = c.rank <= 5 ? "baseline · top 5" : "baseline";
        btn.appendChild(tag);
      }
      legend.appendChild(btn);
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
          // The hold-out HAS an end now. Written open-ended, this caption was
          // accurate about a bench whose origins ran a month past the date
          // the gage stops being usable, and would have gone on reassuring a
          // reader after that stopped being true.
          ? "held-out origins " + w.test_start +
            (w.test_end ? " → " + w.test_end : "")
          : "selection origins " + w.select_start + " → " + w.test_start)
        + "  ·  one issued forecast, " + H + " h horizon"
        + (w.origin_rule ? "  ·  " + w.origin_rule : "")
        // Read the caveat from the export rather than restating it here. The
        // hardcoded copy still claimed the archive stopped at 2023-05-31 long
        // after the windows moved to 2023-07-01/2023-11-15 -- a caption
        // contradicting the data it captions, which is worse than no caption.
        + (w.interim
             ? "  ·  INTERIM WINDOWS: " + (w.reason || "not the bench's own partitions")
             : "");
    }
  };
})(window.Bench);
