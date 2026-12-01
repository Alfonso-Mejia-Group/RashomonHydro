// Part of the Model Selection Bench. Assembled by dashboard/build.py.
//
// Ternary view: all three categories at once, none of them privileged.
//
// The scatter has to choose two categories for its axes and demote the third to
// marker size, and which two it picks follows the weights -- so seeing a
// category properly means down-weighting something, which changes the question
// being asked. A simplex has no such choice to make: three comparable parts,
// three symmetric corners.
//
// What it costs: position is the MIX, normalised so the three sum to one, so a
// candidate scoring (0.9, 0.9, 0.9) lands exactly where (0.3, 0.3, 0.3) does.
// Magnitude therefore has to be carried separately, and it is -- by marker
// size, keyed to the weighted overall score. Read position for the shape of a
// candidate's strengths and size for how much of it there is.
//
// There is deliberately NO marker for the user's weighting, and it should not
// be re-added. The ranking is a weighted SUM of the raw axis scores, so it
// turns on magnitude -- exactly the quantity this projection divides out. A
// weighting marker therefore invites a reading the chart cannot support:
// "closest to my weighting wins". It does not. Measured on the live bench at
// weights (0.60, 0.20, 0.20):
//
//     winner             raw (0.785, 0.859, 0.764)  overall 0.796  dist 0.337
//     nearest to marker  raw (0.795, 0.333, 0.487)  overall 0.641  dist 0.148
//                                                                  RANK 195
//
// The effect runs backwards from intuition. A candidate strong on all three
// axes normalises to the centroid whatever the weights are, so good models
// cluster in the middle; a candidate lands NEAR a lopsided weighting precisely
// by being lopsided itself, which is what sinks it. The weights belong on the
// corner labels, where they read as a property of the axis rather than as a
// position in a space they do not live in.
(function (B) {
  "use strict";

  const NS = "http://www.w3.org/2000/svg";

  function el(name, attrs) {
    const n = document.createElementNS(NS, name);
    for (const k in attrs) n.setAttribute(k, attrs[k]);
    return n;
  }

  B.renderTernary = function renderTernary(rows, aw) {
    const host = document.getElementById("chart");
    host.textContent = "";

    const W = 760, H = 470;
    const side = 430, h = side * Math.sqrt(3) / 2;
    const ox = (W - side) / 2, oy = 46;

    // Corners, clockwise from the top, assigned BY POSITION from B.AXES.
    //
    // This used to be a literal keyed by the three original axis names, with
    // a comment claiming the conversion below stayed generic. It did not: a
    // project naming its axes anything else got `undefined` for every corner,
    // and renderTernary threw on the first `.join`. Because that throw
    // happened inside render(), it took the trade-off surface, the series
    // chart, the problem panel AND the candidates table down with it -- four
    // blank panels from one hardcoded key.
    const corner = {};
    [[ox + side / 2, oy], [ox, oy + h], [ox + side, oy + h]]
      .forEach((pt, i) => { if (B.AXES[i]) corner[B.AXES[i]] = pt; });

    // Barycentric -> pixel. Weights need not be normalised; zero total falls
    // back to the centroid rather than producing NaN.
    function xy(w) {
      const t = B.AXES.reduce((a, ax) => a + (w[ax] || 0), 0);
      if (!(t > 0)) {
        return [ox + side / 2, oy + h * 2 / 3];
      }
      let x = 0, y = 0;
      for (const ax of B.AXES) {
        const f = w[ax] / t;
        x += f * corner[ax][0];
        y += f * corner[ax][1];
      }
      return [x, y];
    }

    const svg = el("svg", {
      viewBox: "0 0 " + W + " " + H,
      role: "img",
      "aria-label": "Every candidate placed by its mix of "
        + B.AXES.map(a => B.axisLabel(a).toLowerCase()).join(", ")
        + "; marker size is the weighted "
        + "overall score, which is the quantity the ranking sorts on. Position "
        + "shows balance only -- a candidate strong on all three sits at the "
        + "centre."
    });

    // A line of constant share in one category runs parallel to the opposite
    // edge, between these two endpoints.
    function isoLine(ax, f) {
      const other = B.AXES.filter(a => a !== ax);
      const a = {}, b = {};
      a[ax] = f; a[other[0]] = 1 - f; a[other[1]] = 0;
      b[ax] = f; b[other[0]] = 0;     b[other[1]] = 1 - f;
      return [xy(a), xy(b)];
    }

    // Each axis is read off a DIFFERENT edge, so its ticks get that edge to
    // themselves. The pairing below is what keeps three families of labels from
    // landing on top of each other: accuracy reads up the left edge,
    // maintainability along the bottom, interpretability up the right.
    // Keyed by POSITION, not by name. This used to be a literal map from
    // "accuracy" to "interpretability" and so on, which silently produced
    // undefined for any project whose axes are called something else -- and
    // a project naming its axes is the entire point of the manifest.
    // Rotation by index is the same pairing, stated in a way that survives
    // the words changing.
    const ZERO_AXIS = {};
    B.AXES.forEach((ax, i) => {
      ZERO_AXIS[ax] = B.AXES[(i + 2) % B.AXES.length];
    });
    const centroid = [ox + side / 2, oy + h * 2 / 3];

    /** The point on `ax`'s own edge at share `f`, pushed `pad` px outward. */
    function tickAt(ax, f, pad) {
      const other = B.AXES.filter(a => a !== ax);
      const pt = {};
      pt[ax] = f;
      pt[ZERO_AXIS[ax]] = 0;
      pt[other.find(a => a !== ZERO_AXIS[ax])] = 1 - f;
      const [x, y] = xy(pt);
      const dx = x - centroid[0], dy = y - centroid[1];
      const n = Math.hypot(dx, dy) || 1;
      return [x + (dx / n) * pad, y + (dy / n) * pad,
              dx > 12 ? "start" : dx < -12 ? "end" : "middle"];
    }

    // Iso-proportion grid, every 0.2, with ticks on all three axes.
    for (let k = 1; k <= 4; k++) {
      const f = k / 5;
      B.AXES.forEach(ax => {
        const [p1, p2] = isoLine(ax, f);
        svg.appendChild(el("line", {
          x1: p1[0], y1: p1[1], x2: p2[0], y2: p2[1], class: "grid-line"
        }));
        const [tx, ty, anchor] = tickAt(ax, f, 14);
        const t = el("text", {
          x: tx, y: ty + 3.5, "text-anchor": anchor, class: "ax-label"
        });
        t.textContent = f.toFixed(1);
        svg.appendChild(t);
      });
    }

    // The triangle itself.
    svg.appendChild(el("polygon", {
      points: B.AXES.map(ax => corner[ax].join(",")).join(" "),
      fill: "none", class: "axis-line"
    }));

    // By position, like `corner` above. The bottom two clear the tick row
    // (pad 14). Keyed by literal axis name this threw "undefined is not
    // iterable" on the destructure for any project with its own vocabulary.
    const labelPos = [
      [ox + side / 2, oy - 16, "middle"],
      [ox - 6, oy + h + 34, "start"],
      [ox + side + 6, oy + h + 34, "end"]
    ];
    B.AXES.forEach((ax, i) => {
      const [lx, ly, anchor] = labelPos[i] || labelPos[0];
      const t = el("text", { x: lx, y: ly, "text-anchor": anchor, class: "ax-title" });
      // A corner reading "AUDITABILITY 25%" while that axis contributes
      // nothing is the most direct way this page could mislead, because the
      // number is right there next to the shape it supposedly explains.
      const cov = B.axisCoverage(ax);
      const inert = cov && cov.inert;
      t.textContent = B.axisLabel(ax).toUpperCase() + "  "
                    + Math.round(aw[ax] * 100) + "%"
                    + (inert ? "  (not measured)" : "");
      if (inert) t.setAttribute("opacity", "0.55");
      svg.appendChild(t);
    });

    // Candidates, worst first so the best end up on top of the pile.
    const ranked = rows.filter(r => r.eligible);
    ranked.slice().reverse().forEach(r => {
      const [x, y] = xy(r.axisScores);
      const c = el("circle", {
        cx: x, cy: y,
        r: 2.5 + 6 * r.overall,
        fill: B.FAMILY_COLOUR[r.c.family] || "#7A8A93",
        "fill-opacity": ".55",
        class: "dot"
      });
      const title = document.createElementNS(NS, "title");
      const s = r.axisScores;
      // Built from B.AXES rather than three literal names, which threw on
      // .toFixed of undefined for any project with its own vocabulary.
      title.textContent = r.c.model_id
        + "\noverall " + r.overall.toFixed(3) + "\n"
        + B.AXES.map(ax => B.axisLabel(ax).toLowerCase() + " "
                           + Number(s[ax] || 0).toFixed(2)).join(" · ");
      c.appendChild(title);
      svg.appendChild(c);
    });

    if (ranked.length) {
      const best = ranked[0];
      const [bx, by] = xy(best.axisScores);
      svg.appendChild(el("circle", {
        cx: bx, cy: by, r: 2.5 + 6 * best.overall + 5,
        fill: "none", stroke: "var(--pick)", "stroke-width": "2"
      }));
      const lbl = el("text", {
        x: Math.min(bx + 15, ox + side - 4),
        y: Math.max(by - 13, oy + 12),
        "text-anchor": bx > ox + side * 0.7 ? "end" : "start",
        class: "ax-title halo"
      });
      lbl.setAttribute("fill", "var(--pick)");
      lbl.textContent = best.c.family + " · " + best.c.feature_set;
      svg.appendChild(lbl);
    }

    host.appendChild(svg);

    const leg = document.getElementById("chart-legend");
    leg.textContent = "";
    Array.from(new Set(ranked.map(r => r.c.family))).forEach(f => {
      const s = B.el("span");
      const sw = B.el("span", "swatch");
      sw.style.background = B.FAMILY_COLOUR[f] || "#7A8A93";
      s.appendChild(sw);
      s.appendChild(document.createTextNode(f));
      leg.appendChild(s);
    });
    leg.appendChild(B.el("span", null,
      "○ recommended · position = where a candidate's strengths lie · "
      + "size = its score under your weighting, which is what the ranking uses"));
  }
})(window.Bench);
