/* ==========================================================================
   SVG export -- figures for the paper, as vector.
   ==========================================================================

   These charts are already SVG. The reason this file exists is that a chart
   lifted out of the page with XMLSerializer arrives WRONG, in three ways that
   all look like someone else's fault later:

     1. Styling is in CSS, not on the nodes. The axis rules, tick labels and
        titles carry `class="grid-line"` and `class="ax-label"` and nothing
        else, so a serialised clone has no stroke, no fill and no type. It
        opens as a stack of black shapes.

     2. Fonts are referenced by NAME. "IBM Plex Sans" resolves on this page
        because the page embeds it; in Illustrator, Inkscape or a LaTeX
        toolchain on another machine it resolves to whatever is lying around,
        and the figure reflows -- the same silent substitution the dashboard
        itself was just fixed for.

     3. There is no width, height or background. Placed in a document the
        figure either collapses or renders dark-on-dark.

   So: clone, inline every computed presentation property, embed the exact
   font faces this figure uses, and set an explicit size and white ground.

   Why not a screenshot
   --------------------
   A screenshot is raster. Printed at 300dpi in a single column it is soft,
   and some journals reject figures below a resolution threshold outright.
   This output is vector -- it scales without limit -- and because the project
   also sets svg.fonttype "none" on the matplotlib side, text stays text in
   both halves of the paper's figures: searchable, selectable, and editable
   by a copy editor who needs to fix a label without the source.
   ========================================================================== */
(function (B) {
  "use strict";

  var NS = "http://www.w3.org/2000/svg";

  // The presentation properties that actually carry a figure's appearance.
  // Deliberately a fixed list rather than the whole computed style: copying
  // all ~340 properties produces a file several megabytes wide, most of it
  // defaults, and some of it (transform, transform-origin) actively wrong
  // when re-applied to a node that already carries the attribute.
  var PROPS = [
    "fill", "fill-opacity", "fill-rule",
    "stroke", "stroke-width", "stroke-opacity", "stroke-dasharray",
    "stroke-linecap", "stroke-linejoin", "stroke-miterlimit",
    "opacity", "visibility", "display",
    "font-family", "font-size", "font-weight", "font-style",
    "letter-spacing", "text-anchor", "dominant-baseline", "paint-order"
  ];

  // Values worth leaving out: they are the SVG defaults, and writing them
  // back on every node triples the file for no visual difference.
  var DEFAULT = {
    "fill-opacity": "1", "stroke-opacity": "1", "opacity": "1",
    "stroke-dasharray": "none", "stroke-width": "1px",
    "visibility": "visible", "display": "inline",
    "fill-rule": "nonzero", "stroke-linecap": "butt",
    "stroke-linejoin": "miter", "stroke-miterlimit": "4",
    "font-style": "normal", "letter-spacing": "normal",
    "dominant-baseline": "auto", "paint-order": "normal"
  };

  /**
   * Read the @font-face data URIs the page already carries.
   *
   * The dashboard embeds Plex as base64 in its own stylesheet, so the bytes
   * for a self-contained figure are already in memory. Re-fetching them, or
   * shipping a second copy in this file, would be duplicating what is three
   * feet away.
   *
   * Returns [{family, weight, src}], src being the full url(data:...) text.
   */
  function pageFontFaces() {
    var out = [];
    var sheets = Array.prototype.slice.call(document.styleSheets);
    sheets.forEach(function (sheet) {
      var rules;
      try {
        rules = sheet.cssRules;           // throws on a cross-origin sheet
      } catch (e) {
        return;
      }
      if (!rules) return;
      Array.prototype.slice.call(rules).forEach(function (r) {
        if (r.type !== 5 /* CSSFontFaceRule */) return;
        var fam = (r.style.getPropertyValue("font-family") || "")
          .replace(/^["']|["']$/g, "");
        var src = r.style.getPropertyValue("src") || "";
        if (!fam || src.indexOf("data:") === -1) return;
        out.push({
          family: fam,
          weight: (r.style.getPropertyValue("font-weight") || "400").trim(),
          src: src
        });
      });
    });
    return out;
  }

  /** First family name in a CSS font-family list, unquoted. */
  function headFamily(stack) {
    return (stack || "").split(",")[0].trim().replace(/^["']|["']$/g, "");
  }

  /**
   * Copy computed style from `live` onto `clone`, for the node and all its
   * descendants in parallel. Records which (family, weight) pairs are used
   * so only those faces get embedded.
   */
  function inlineStyles(live, clone, used) {
    var a = [live], b = [clone];
    while (a.length) {
      var ln = a.pop(), cn = b.pop();
      if (ln.nodeType === 1) {
        var cs = window.getComputedStyle(ln);
        var decl = [];
        PROPS.forEach(function (p) {
          var v = cs.getPropertyValue(p);
          if (!v || v === "none" && p === "fill") { /* keep explicit none */ }
          if (!v) return;
          if (DEFAULT[p] === v) return;
          decl.push(p + ":" + v);
        });
        if (decl.length) cn.setAttribute("style", decl.join(";"));

        if (ln.tagName === "text" || ln.tagName === "tspan") {
          used[headFamily(cs.getPropertyValue("font-family")) + "|" +
               (cs.getPropertyValue("font-weight") || "400")] = true;
        }
        // The class is now meaningless outside the page and only invites a
        // reader to think a stylesheet is missing.
        cn.removeAttribute("class");
      }
      var lk = ln.childNodes, ck = cn.childNodes;
      for (var i = 0; i < lk.length; i++) { a.push(lk[i]); b.push(ck[i]); }
    }
  }

  /**
   * Draw the legend into the figure.
   *
   * On the page the legend is a sibling <div>, which is right there: it can
   * reflow, and it carries interactive chips. In an exported figure that
   * arrangement is useless -- the file leaves with colours and no key, and a
   * reader has no way to tell which family is which. A figure that cannot be
   * read on its own is not a figure.
   *
   * So the entries are read back out of the rendered legend (text plus the
   * swatch's computed colour, which is the same source of truth the chart
   * used) and drawn below the plot. Returns the height added.
   */
  function appendLegend(clone, legendEl, width, plotHeight, used) {
    if (!legendEl) return 0;

    var entries = [];
    Array.prototype.slice.call(legendEl.children).forEach(function (ch) {
      var sw = ch.querySelector("[style*='background'], .swatch");
      var label = (ch.textContent || "").trim();
      if (!sw || !label) return;
      // The trailing prose note in some legends is guidance for the page, not
      // a series, and it has no swatch of its own worth drawing.
      if (label.length > 42) return;
      entries.push({
        label: label,
        colour: window.getComputedStyle(sw).backgroundColor
      });
    });
    if (!entries.length) return 0;

    var FS = 11, ROW = 17, PAD_TOP = 10, SW_R = 4.2, GAP = 7, COL_GAP = 20;
    // Measure with the real font so columns do not collide once the file is
    // opened somewhere the fallback metrics differ.
    var probe = document.createElement("canvas").getContext("2d");
    probe.font = "500 " + FS + "px 'IBM Plex Mono', monospace";
    var widths = entries.map(function (e) {
      return SW_R * 2 + GAP + probe.measureText(e.label).width + COL_GAP;
    });

    var x = 0, y = 0, rows = 1;
    var placed = entries.map(function (e, i) {
      if (x + widths[i] > width && x > 0) { x = 0; y += ROW; rows++; }
      var at = { x: x, y: y, e: e };
      x += widths[i];
      return at;
    });

    // BELOW the plot, not over it. The group is appended to the same root,
    // so without shifting it past the plot height it lands on the title.
    var g = document.createElementNS(NS, "g");
    g.setAttribute("transform", "translate(0," + (plotHeight + PAD_TOP) + ")");
    placed.forEach(function (p) {
      var c = document.createElementNS(NS, "circle");
      c.setAttribute("cx", p.x + SW_R);
      c.setAttribute("cy", p.y + FS * 0.45);
      c.setAttribute("r", SW_R);
      c.setAttribute("style", "fill:" + p.e.colour);
      g.appendChild(c);
      var t = document.createElementNS(NS, "text");
      t.setAttribute("x", p.x + SW_R * 2 + GAP);
      t.setAttribute("y", p.y + FS * 0.82);
      t.setAttribute("style",
        "font-family:'IBM Plex Mono',monospace;font-size:" + FS +
        "px;font-weight:500;fill:#3E5461");
      t.textContent = p.e.label;
      g.appendChild(t);
    });
    clone.appendChild(g);
    used["IBM Plex Mono|500"] = true;
    return PAD_TOP + rows * ROW;
  }

  /**
   * Serialise one on-page <svg> into a standalone, self-contained document.
   *
   * @param {SVGElement} svg    the live node
   * @param {Object}     opts   {background, legend: element or null}
   * @returns {string}          SVG source
   */
  B.svgSource = function svgSource(svg, opts) {
    opts = opts || {};
    var background = opts.background === undefined ? "#ffffff" : opts.background;

    var box = svg.viewBox && svg.viewBox.baseVal;
    var w = (box && box.width) || svg.clientWidth || 760;
    var h = (box && box.height) || svg.clientHeight || 400;

    var clone = svg.cloneNode(true);
    var used = {};
    inlineStyles(svg, clone, used);
    h += appendLegend(clone, opts.legend, w, h, used);

    clone.setAttribute("xmlns", NS);
    clone.setAttribute("xmlns:xlink", "http://www.w3.org/1999/xlink");
    // An explicit size in points, alongside the viewBox, so the figure lands
    // at a predictable physical size instead of filling whatever box it is
    // dropped into.
    clone.setAttribute("width", w);
    clone.setAttribute("height", h);
    clone.setAttribute("viewBox", "0 0 " + w + " " + h);

    // Embed only the faces this figure actually draws with.
    var faces = pageFontFaces().filter(function (f) {
      for (var k in used) {
        var parts = k.split("|");
        if (parts[0] === f.family && parts[1] === f.weight) return true;
      }
      return false;
    });
    var css = faces.map(function (f) {
      return "@font-face{font-family:'" + f.family + "';font-style:normal;" +
             "font-weight:" + f.weight + ";src:" + f.src + ";}";
    }).join("\n");

    if (css) {
      var style = document.createElementNS(NS, "style");
      style.textContent = "\n" + css + "\n";
      clone.insertBefore(style, clone.firstChild);
    }
    if (background) {
      var bg = document.createElementNS(NS, "rect");
      bg.setAttribute("x", 0); bg.setAttribute("y", 0);
      bg.setAttribute("width", w); bg.setAttribute("height", h);
      bg.setAttribute("fill", background);
      clone.insertBefore(bg, css ? clone.childNodes[1] : clone.firstChild);
    }

    var src = new XMLSerializer().serializeToString(clone);
    // XML forbids "--" inside a comment, and a double hyphen in this header
    // is enough to make the whole file unparseable -- which Illustrator and
    // every LaTeX toolchain report as a corrupt figure, not as a bad comment.
    // So the title is sanitised and the prose here uses no double hyphen.
    var title = String(opts.title || "figure").replace(/-{2,}/g, "-");
    return '<?xml version="1.0" encoding="UTF-8"?>\n' +
           "<!-- " + title + " : exported from the Model Selection Bench " +
           "dashboard.\n" +
           "     Vector, with fonts embedded and text left as text. -->\n" + src;
  };

  /** Serialise and hand the file to the browser. */
  B.exportSVG = function exportSVG(svg, filename, opts) {
    var src = B.svgSource(svg, opts);
    var blob = new Blob([src], { type: "image/svg+xml;charset=utf-8" });
    var url = URL.createObjectURL(blob);
    var a = document.createElement("a");
    a.href = url;
    a.download = filename;
    document.body.appendChild(a);
    a.click();
    document.body.removeChild(a);
    // Revoke late: Safari reads the blob after the click returns.
    setTimeout(function () { URL.revokeObjectURL(url); }, 4000);
    return src.length;
  };

  /**
   * Put an export control in a section head.
   *
   * The button reports the figure's size after a download, because the one
   * question anyone asks next is whether it worked, and a file that silently
   * saved 0 bytes looks exactly like one that saved correctly.
   */
  function addButton(sectionHead, hostId, basename, legendId) {
    if (!sectionHead || sectionHead.querySelector(".svg-export")) return;
    var b = document.createElement("button");
    b.type = "button";
    b.className = "svg-export";
    b.textContent = "Save SVG";
    b.title = "Vector figure for a paper: fonts embedded, text stays text";
    b.addEventListener("click", function () {
      var host = document.getElementById(hostId);
      var svg = host && host.querySelector("svg");
      if (!svg) { b.textContent = "no figure"; return; }
      var stamp = (B.DATA && B.DATA.generated || "").slice(0, 10).replace(/-/g, "") ||
                  new Date().toISOString().slice(0, 10).replace(/-/g, "");
      var use = (B.state && B.state.use) || "";
      var name = [basename, use, stamp].filter(Boolean).join("-") + ".svg";
      var n = B.exportSVG(svg, name, {
        title: basename,
        legend: legendId ? document.getElementById(legendId) : null
      });
      b.textContent = "saved " + Math.round(n / 1024) + " KB";
      setTimeout(function () { b.textContent = "Save SVG"; }, 2600);
    });
    sectionHead.appendChild(b);
  }

  B.attachExportButtons = function attachExportButtons() {
    var chart = document.getElementById("chart");
    if (chart) {
      var head = chart.closest("section").querySelector(".sec-head");
      addButton(head, "chart", "tradeoff-surface", "chart-legend");
    }
    var series = document.getElementById("series");
    if (series) {
      var sh = series.closest("section").querySelector(".sec-head");
      addButton(sh, "series", "predicted-vs-observed", "series-legend");
    }
  };
})(window.Bench);
