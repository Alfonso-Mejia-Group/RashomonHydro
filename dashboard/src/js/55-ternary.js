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

    // Corners, clockwise from the top. Order matches AXES so the barycentric
    // conversion below can stay generic.
    const corner = {
      accuracy:        [ox + side / 2, oy],
      maintainability: [ox,            oy + h],
      interpretability:[ox + side,     oy + h]
    };

    // Barycentric -> pixel. Weights need not be normalised; zero total falls
    // back to the centroid rather than producing NaN.
    function xy(w) {
      const t = w.accuracy + w.maintainability + w.interpretability;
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
      "aria-label": "Every candidate placed by its mix of accuracy, "
        + "maintainability and interpretability; marker size is the weighted "
        + "overall score."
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
    // Normalised weights, needed by the grid below as well as by the marker.
    const wTotal0 = B.AXES.reduce((a, ax) => a + aw[ax], 0) || 1;
    const wShare = ax => aw[ax] / wTotal0;

    const ZERO_AXIS = {
      accuracy: "interpretability",
      maintainability: "accuracy",
      interpretability: "maintainability"
    };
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
        // The chosen weight is printed on this same ray further out, so a tick
        // at nearly the same share would read as a second, contradictory number
        // ("0.6" beside "0.60"). The bold one supersedes it.
        if (Math.abs(f - wShare(ax)) > 0.07) {
          const [tx, ty, anchor] = tickAt(ax, f, 14);
          const t = el("text", {
            x: tx, y: ty + 3.5, "text-anchor": anchor, class: "ax-label"
          });
          t.textContent = f.toFixed(1);
          svg.appendChild(t);
        }
      });
    }

    // The triangle itself.
    svg.appendChild(el("polygon", {
      points: B.AXES.map(ax => corner[ax].join(",")).join(" "),
      fill: "none", class: "axis-line"
    }));

    const labelAt = {
      accuracy:        [ox + side / 2, oy - 16, "middle"],
      // Below the bottom edge's tick row (pad 14) and its bold weight (pad 34),
      // or the interpretability label collides with whichever of them lands
      // near that corner.
      maintainability: [ox - 6,        oy + h + 56, "start"],
      interpretability:[ox + side + 6, oy + h + 56, "end"]
    };
    B.AXES.forEach(ax => {
      const [lx, ly, anchor] = labelAt[ax];
      const t = el("text", { x: lx, y: ly, "text-anchor": anchor, class: "ax-title" });
      t.textContent = ax.toUpperCase();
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
      title.textContent = r.c.model_id
        + "\noverall " + r.overall.toFixed(3)
        + "\naccuracy " + s.accuracy.toFixed(2)
        + " · maintainability " + s.maintainability.toFixed(2)
        + " · interpretability " + s.interpretability.toFixed(2);
      c.appendChild(title);
      svg.appendChild(c);
    });

    // Where the user's own weighting sits. Not a candidate -- a reference
    // point, so it is not drawn as a filled marker. It says which corner the
    // preferences lean toward; it is not a target a candidate should coincide
    // with.
    //
    // Drawn as the three iso-proportion lines that meet at it, rather than a
    // cross. A cross marks a position; the lines show what the position IS --
    // each one is the locus of "this much accuracy", "this much
    // maintainability", "this much interpretability", and the weighting is
    // simply where the three conditions hold at once. It also lets each line be
    // followed back to its own axis, where the share is printed.
    const wFrac = {};
    B.AXES.forEach(ax => { wFrac[ax] = wShare(ax); });

    B.AXES.forEach(ax => {
      const [p1, p2] = isoLine(ax, wFrac[ax]);
      svg.appendChild(el("line", {
        x1: p1[0], y1: p1[1], x2: p2[0], y2: p2[1],
        stroke: "var(--ink-2)", "stroke-width": "2.2", "stroke-opacity": ".85"
      }));
    });

    // The chosen share, in bold, on the axis it belongs to -- so the number sits
    // where it can be read against the 0.2 ticks rather than beside a corner
    // label where it has no scale to be read against.
    B.AXES.forEach(ax => {
      const [tx, ty, anchor] = tickAt(ax, wFrac[ax], 34);
      const t = el("text", {
        x: tx, y: ty + 4, "text-anchor": anchor,
        class: "ax-label halo", "font-weight": "700"
      });
      t.setAttribute("fill", "var(--ink-2)");
      t.textContent = wFrac[ax].toFixed(2);
      svg.appendChild(t);
    });

    const [wx, wy] = xy(aw);
    const wl = el("text", {
      x: wx, y: wy - 10, "text-anchor": "middle", class: "ax-label halo"
    });
    wl.setAttribute("fill", "var(--ink-2)");
    wl.textContent = "your weighting";
    svg.appendChild(wl);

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
      "○ recommended · position = mix of the three · size = overall score"));
  }
})(window.Bench);
