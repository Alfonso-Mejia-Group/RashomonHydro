// Part of the Model Selection Bench. Assembled by dashboard/build.py.
//
// Loads first: every other module attaches to this namespace.
window.Bench = window.Bench || {};
(function (B) {
  "use strict";

  // Filled from the export by boot(). The literal is the fallback for a
  // bench.json written before manifests existed -- not a default to rely on.
  B.AXES = ["accuracy", "maintainability", "interpretability"];

  /** Units of the target, for axis titles. "" when the project does not say. */
  B.units = function units() {
    const u = (B.DATA && B.DATA.project && B.DATA.project.units) || "";
    return u ? " " + u : "";
  }

  /** Human label for an axis; falls back to the axis name. */
  B.axisLabel = function axisLabel(ax) {
    const a = ((B.DATA && B.DATA.axes) || []).find(x => x.name === ax);
    return (a && a.label) || ax;
  }

  B.AXIS_BLURB = {
    accuracy: "closeness to truth, by error type",
    maintainability: "cost of holding accuracy constant",
    interpretability: "share of output traceable to cause"
  };

  // Categorical ramp: the reference theme's eight slots, in fixed order.
  //
  // Not chosen by eye, and not generated either -- both were tried and
  // measured. The palette this replaces failed validation badly: 8 of its 12
  // colours sat below the chroma floor (reading as grey), and its worst
  // adjacent pair was dE 10.6 for NORMAL vision against a floor of 15, which
  // put Huber and ElasticNet side by side in the results table effectively
  // indistinguishable.
  //
  // Generating a replacement with colour-science established the ceiling
  // rather than beating it. Twelve hues at one lightness are impossible under
  // dichromacy -- protan and deutan collapse red against green, giving dE 2.5.
  // Freeing lightness reaches dE 9.4 at ten colours, but spends the lightness
  // range and fails contrast against a light surface. These eight pass all
  // five checks: lightness band, chroma floor, CVD separation, normal-vision
  // separation, and contrast.
  //
  // EIGHT IS THE CEILING, so the ninth family is not a generated hue. It takes
  // OTHER_COLOUR, and the legend says so. A set of twenty tints nobody can
  // separate is not more information, it is less.
  B.RAMP = [
    "#2a78d6",  // blue
    "#eb6834",  // orange
    "#1baf7a",  // aqua
    "#eda100",  // yellow
    "#e87ba4",  // magenta
    "#008300",  // green
    "#6250d6",  // violet
    "#e34948"   // red
  ];

  B.OTHER_COLOUR = "#8899A2";

  // Reference forecasts sit OUTSIDE the categorical ramp. They are not
  // candidates competing for identity; they are the yardstick, and giving one
  // a candidate's hue invites reading it as one.
  B.BASELINE_COLOUR = {
    "Persistence": "#E58B8B",
    "DampedPersistence": "#C96A6A"
  };

  /**
   * Colour for a model family.
   *
   * Assignment is by POSITION in the project's family order, not by name, so a
   * project that brings its own families gets colours without editing this
   * file -- which is the whole point of the generalisation. The order is fixed
   * for a given bench, so a family does not change colour when a filter
   * changes the set on screen.
   */
  B.familyColour = function familyColour(name) {
    if (B.BASELINE_COLOUR[name]) return B.BASELINE_COLOUR[name];
    const order = B.FAMILY_ORDER || [];
    const i = order.indexOf(name);
    return (i >= 0 && i < B.RAMP.length) ? B.RAMP[i] : B.OTHER_COLOUR;
  }

  // Back-compat for call sites still reading the old map. Resolves through
  // familyColour so there is one source of truth.
  B.FAMILY_COLOUR = new Proxy({}, {
    get: (_, k) => (typeof k === "string" ? B.familyColour(k) : undefined)
  });

  B.OBSERVED_COLOUR = "#000000";
  B.OBSERVED_DASH = "5 3";

  /** Mix a hex colour toward white by `amount` (0 = unchanged, 1 = white). */
  function lighten(hex, amount) {
    const n = parseInt(hex.slice(1), 16);
    const r = (n >> 16) & 255, g = (n >> 8) & 255, b = n & 255;
    const m = v => Math.round(v + (255 - v) * amount);
    return "rgb(" + m(r) + "," + m(g) + "," + m(b) + ")";
  }

  /**
   * Colour for the trace at `rank` (0-based) belonging to `family`.
   *
   * Hue carries the model family, so a plot of five tree models still reads as
   * "these are all trees". But crossing the repository with the architectures
   * means the top five are frequently the SAME family in different structures,
   * and five identical lines are not a comparison. Shading by rank separates
   * them while keeping the family legible: #1 at full strength, each step down
   * mixed further toward white.
   */
  B.traceColour = function (family, rank) {
    const base = B.FAMILY_COLOUR[family] || "#7A8A93";
    if (family === "Persistence" || family === "DampedPersistence") return base;
    return rank ? lighten(base, Math.min(0.62, 0.17 * rank)) : base;
  };
})(window.Bench);
