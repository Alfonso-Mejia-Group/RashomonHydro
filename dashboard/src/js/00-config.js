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

  B.FAMILY_COLOUR = {
    "GPR-linear": "#0E7C86", "GLM": "#1D4E89", "Ridge": "#3A7CA5",
    "Lasso": "#5B8C5A", "PCR": "#6D5192", "SVR-linear": "#B07D2B",
    "RandomForest": "#9C4F2E", "HistGradientBoosting": "#7A3B4E",
    "ExtraTrees": "#8C6239", "MLP": "#6B4C7A",
    "ElasticNet": "#4A7A6B", "Huber": "#8A6A3B",
    // The baseline everything is measured against, held apart in light red so it
    // never reads as one more candidate.
    "Persistence": "#E58B8B", "DampedPersistence": "#C96A6A"
  };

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
