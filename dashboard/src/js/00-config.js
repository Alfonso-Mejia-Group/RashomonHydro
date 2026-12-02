// Part of the Model Selection Bench. Assembled by dashboard/build.py.
//
// Loads first: every other module attaches to this namespace.
window.Bench = window.Bench || {};
(function (B) {
  "use strict";

  // Filled from the export by boot(). The literal is the fallback for a
  // bench.json written before manifests existed -- not a default to rely on.
  // Replaced at boot from the payload's own `axes`. Present only so that
  // anything reading B.AXES before the data loads sees three strings rather
  // than undefined; the names here are a fallback, not a definition.
  B.AXES = ["accuracy", "maintainability", "interpretability"];

  /** Units of the target, for axis titles. "" when the project does not say. */
  B.units = function units() {
    const u = (B.DATA && B.DATA.project && B.DATA.project.units) || "";
    return u ? " " + u : "";
  }

  /** Human label for an axis.
   *
   * A manifest may give an explicit `label`; most do not, and the axis name
   * is then a machine name like `sensor_burden`, which was being printed
   * with its underscore showing. Underscores become spaces and the first
   * letter is capitalised, so a project gets a readable heading for free and
   * can still override it by setting `label`.
   */
  B.axisLabel = function axisLabel(ax) {
    const a = ((B.DATA && B.DATA.axes) || []).find(x => x.name === ax);
    if (a && a.label && a.label !== a.name) return a.label;
    const s = String(ax).replace(/_/g, " ");
    return s.charAt(0).toUpperCase() + s.slice(1);
  }

  /** Coverage for an axis in the CURRENT use, or null when unknown.
   *
   * Older payloads carry no coverage block at all, and absence must read as
   * "not known" rather than "nothing is wrong" -- a page that silently
   * reports full coverage for a file that never measured it is worse than
   * one that says nothing.
   */
  B.axisCoverage = function axisCoverage(ax) {
    const use = (B.DATA.uses || {})[B.state && B.state.use];
    const cov = use && use.coverage;
    return (cov && cov[ax]) || null;
  }

  /** Skill a CANDIDATE must EXCEED to be ranked, from the manifest.
   *
   * Not to be confused with `skill_floor` in the same payload, which is the
   * REFERENCE's floor report -- whether a trivial predictor beats the
   * baseline everything else is scored against. This one was called that
   * first: Number({by, floor, scores, verdict}) is NaN, every comparison
   * against NaN is false, and all 416 candidates were quietly excluded. It
   * rendered a page with an empty table rather than raising anything.
   *
   * Absent means 0.0 rather than "no floor", deliberately. A bench exported
   * before this key existed still carries candidates at 0.000 skill, and the
   * reading that serves a reader is the one that does not rank them. A
   * project wanting them back states a null floor rather than relying on an
   * old payload's silence.
   */
  B.accuracyFloor = function accuracyFloor() {
    const v = B.DATA && B.DATA.accuracy_floor;
    if (v === null) return null;
    return v === undefined ? 0.0 : Number(v);
  }

  /** The one-line note under an axis slider, from the manifest.
   *
   * This was a literal map keyed by the three original axis names. Any other
   * project got "undefined" under two of its sliders and, worse, the FIRST
   * axis inherited this project's wording because it happened to also be
   * called "accuracy" -- so a building-energy bench explained its accuracy
   * axis in terms of a reservoir's. Descriptions ship in the payload; read
   * them from there.
   */
  B.axisBlurb = function axisBlurb(ax) {
    const a = ((B.DATA && B.DATA.axes) || []).find(x => x.name === ax);
    return (a && a.description) || "";
  }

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
   * Colour for a model family, within a use.
   *
   * Assignment is by POSITION in the family order, not by name, so a project
   * that brings its own families gets colours without editing this file --
   * which is the whole point of the generalisation.
   *
   * The order is PER USE, and that is a deliberate trade. A single order
   * across both halves cannot work: their union is twelve families and the
   * ramp holds eight, so two of the simulation half's eight came out grey --
   * Lasso and RandomForest, side by side in the same legend, indistinguishable
   * from each other. Two series in one chart sharing a colour is a broken
   * chart. A family taking a different hue on a different tab is not: each
   * view carries its own legend, and the two halves are separate analyses over
   * different candidate sets.
   *
   * So: within a view, every family that can be told apart is. The simulation
   * half has exactly eight families and gets eight distinct hues. The forecast
   * half has twelve and greys its bottom four, which is forced.
   *
   * What the per-use order still guarantees is the property that matters while
   * a reader is working: the order comes from the whole pool, never from the
   * current ranking, so moving a weight slider or filtering the table does not
   * repaint anything. Colour follows the entity, never its rank.
   */
  B.familyColour = function familyColour(name, use) {
    if (B.BASELINE_COLOUR[name]) return B.BASELINE_COLOUR[name];
    const byUse = B.FAMILY_ORDER_BY_USE || {};
    const key = use || (B.state && B.state.use);
    const order = byUse[key] || B.FAMILY_ORDER || [];
    const i = order.indexOf(name);
    return (i >= 0 && i < B.RAMP.length) ? B.RAMP[i] : B.OTHER_COLOUR;
  }

  // Back-compat for call sites still reading the old map. Resolves through
  // familyColour so there is one source of truth -- and, because it resolves
  // at READ time against B.state.use, every existing `B.FAMILY_COLOUR[family]`
  // became use-aware without a single call site changing.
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
