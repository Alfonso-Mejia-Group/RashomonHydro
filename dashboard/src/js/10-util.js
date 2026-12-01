// Part of the Model Selection Bench. Assembled by dashboard/build.py.
(function (B) {
  "use strict";

  B.fmt = (v, d) => (v === null || v === undefined || !isFinite(v)) ? "—" : Number(v).toFixed(d === undefined ? 2 : d);

  B.el = (t, c, h) => { const n = document.createElement(t); if (c) n.className = c; if (h !== undefined) n.innerHTML = h; return n; };

  B.esc = s => String(s).replace(/[&<>"]/g, c => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]));

  /**
   * The one label for a candidate, everywhere it is named.
   *
   * The plot chips and the results table used to build their own: the table
   * showed "family . feature_set  ma h align", the simulation chip dropped the
   * window and alignment, and the forecast chip showed the architecture alone --
   * so the same model appeared under three names and a chip could not be found
   * in the table beneath it. `model_id` is the only identifier guaranteed
   * unique (see the hyperparameter disambiguation), so it is the only one that
   * can be shared.
   */
  B.candidateLabel = function candidateLabel(c) {
    return c.model_id;
  }

  /** `true` for a reference forecast that fits nothing (persistence et al). */
  B.isBaseline = function isBaseline(c) {
    return (c.tags || []).indexOf("baseline") >= 0;
  }

  /** The label with its leading family segment emphasised. */
  B.candidateLabelHTML = function candidateLabelHTML(c) {
    const full = B.candidateLabel(c);
    const cuts = [full.indexOf(" \u00b7 "), full.indexOf("/")].filter(i => i > 0);
    if (!cuts.length) return "<strong>" + B.esc(full) + "</strong>";
    const i = Math.min.apply(null, cuts);
    return "<strong>" + B.esc(full.slice(0, i)) + "</strong>"
         + "<span class='lbl-rest'>" + B.esc(full.slice(i)) + "</span>";
  }

  /**
   * How a candidate stands against the leader, as a short tag, or null.
   *
   * A ranking orders candidates; it does not say which differences the record
   * can actually support. On this data it mostly cannot: the hold-out carries
   * an effective sample size near 18 against a nominal 240, because adjacent
   * origins verify over overlapping 384-hour windows. The leading model is not
   * separable from a zero-parameter baseline (PORTING_NOTES 32), and a table
   * that silently ranks them first and fifth implies a precision the data does
   * not have.
   *
   * Computed for the top N only. Below that the gap is wide enough that the
   * question does not arise, and `null` is returned rather than a verdict for
   * a comparison that was never run.
   */
  B.leaderVerdict = function leaderVerdict(c) {
    const v = c.vs_leader;
    if (!v) return null;
    if (v.is_leader) return { kind: "leader", text: "leader" };
    if (v.distinguishable === undefined) return null;
    // The unit differs by half: the forecast half resamples whole ORIGINS,
    // the simulation half pairs HOURS. Naming the wrong one would misdescribe
    // the evidence, and "effective n ~ 85" means something quite different
    // from 85 forecasts than from 85 hours.
    const unit = v.unit || "origins";
    const n = v.n_origins != null ? v.n_origins : v.n_paired;
    return v.distinguishable
      ? null                                  // clearly behind; the RMSE says so
      : { kind: "tied", text: "tied with leader",
          title: "paired bootstrap over " + unit + ": 95% CI ["
                 + v.ci_lo + ", " + v.ci_hi + "] straddles zero, effective n ~ "
                 + v.effective_n + " from " + n + " " + unit };
  }

  B.normWeights = function normWeights(obj, keys) {
    const total = keys.reduce((a, k) => a + (obj[k] || 0), 0) || 1;
    const out = {};
    keys.forEach(k => out[k] = (obj[k] || 0) / total);
    return out;
  }
})(window.Bench);
