// Part of the Model Selection Bench. Assembled by dashboard/build.py.
(function (B) {
  "use strict";

  B.renderRecommendation = function renderRecommendation(ranked, metrics, aw) {
    const host = document.getElementById("recommendation");
    host.textContent = "";
    if (!ranked.length) {
      host.appendChild(B.el("div", "panel chartwrap",
        "<p style='margin:0'>No candidate can serve that output type. Switch back to deterministic, or widen the model repository.</p>"));
      return;
    }
    const r = ranked[0], c = r.c;
    const card = B.el("div", "rec");
    const top = B.el("div", "rec-top");

    const idrow = B.el("div", "rec-id");
    idrow.appendChild(B.el("span", "badge-pick", "Recommended"));
    idrow.appendChild(B.el("span", "rec-name", B.esc(c.family) + " <span style='color:var(--ink-3);font-weight:400'>·</span> " + B.esc(c.feature_set)));
    idrow.appendChild(B.el("span", "rec-score", r.overall.toFixed(3)));
    top.appendChild(idrow);

    const bars = B.el("div", "axisbars");
    B.AXES.forEach(ax => {
      const b = B.el("div", "abar");
      b.appendChild(B.el("div", "n", B.esc(ax) + " <em>" + Math.round(aw[ax] * 100) + "%</em>"));
      const tr = B.el("div", "track");
      const fl = B.el("div", "fill");
      const v = r.axisScores[ax];
      fl.style.width = (v === null ? 0 : v * 100).toFixed(1) + "%";
      tr.appendChild(fl); b.appendChild(tr);
      // An em dash, not a figure. Printing 0.50 for something nobody
      // measured is the whole failure this change exists to remove.
      b.appendChild(B.el("div", "v", v === null ? "—" : v.toFixed(2)));
      bars.appendChild(b);
    });
    top.appendChild(bars);
    card.appendChild(top);

    const spec = B.el("div", "spec");
    spec.appendChild(B.el("h3", null, "Pipeline specification"));
    const dl = document.createElement("dl");
    const add = (k, v) => { dl.appendChild(B.el("dt", null, B.esc(k))); dl.appendChild(B.el("dd", null, v)); };
    add("target", "<span class='hl'>" + B.esc(B.DATA.target) + "</span>"
        + ((B.DATA.project && B.DATA.project.description)
             ? " — " + B.esc(B.DATA.project.description) : ""));
    add("raw inputs (" + c.inputs.length + ")", B.esc(c.inputs.join(", ")));
    add("transformation", c.ma + "-hour moving average, " + B.esc(c.align) + "-aligned" +
      (c.align === "right" ? " <span class='hl'>(causal — deployable)</span>" : " <span style='color:var(--warn)'>(look-ahead — simulation only)</span>"));
    add("engineered features", c.engineered.length ? B.esc(c.engineered.join(", ")) : "none");
    add("model family", "<span class='hl'>" + B.esc(c.family) + "</span>");
    add("hyperparameters", B.esc(c.hyperparam));
    add("training", "fit to " + B.DATA.windows.train_end + "; ranked on " +
      (B.DATA.windows.select_start || B.DATA.windows.train_end) + " → " +
      (B.DATA.windows.select_end || B.DATA.windows.test_start));
    add("effective DoF", c.effective_dof === null ? "undefined (no hat matrix)" : B.fmt(c.effective_dof, 2));
    add("physical inputs", String(c.dependency_surface));
    spec.appendChild(dl);

    const flags = B.el("div", "flags");
    const push = (cls, text) => flags.appendChild(B.el("span", "flag " + cls, B.esc(text)));
    if (c.is_probabilistic) push("ok", "emits predictive distribution");
    else push("warn", "point forecast only");
    if (c.tags && c.tags.indexOf("exact_attribution") >= 0) push("ok", "exact Shapley attribution");
    else push("warn", "attribution requires sampling");
    if (c.tags && c.tags.indexOf("handles_missing_natively") >= 0) push("ok", "marginalises a missing input");
    const ilr = c.input_loss_robustness;
    if (ilr !== null && isFinite(ilr)) push(ilr >= 0.8 ? "ok" : ilr >= 0.5 ? "warn" : "bad",
      Math.round(ilr * 100) + "% skill retained if an input drops");
    if (!c.in_shortlist) push("warn", "outside the repository shortlist");
    spec.appendChild(flags);

    if (c.note) spec.appendChild(B.el("p", "note", B.esc(c.note)));

    // Holdout confirmation. Everything above is measured on the SELECT window,
    // which is also what the ranking used -- so the winner's score there is a
    // maximum over the whole pool and carries selection optimism. These are the
    // same metrics on a window nothing has touched. The gap is the optimism,
    // shown rather than absorbed.
    if (c.holdout_level_skill !== undefined && c.holdout_level_skill !== null) {
      const hold = B.el("div", "holdout");
      hold.appendChild(B.el("h3", null, "Confirmed on held-out data "
        + "<span class='meta'>" + B.esc(B.DATA.windows.test_start) + " → "
        + B.esc(B.DATA.windows.test_end) + ", never used for ranking</span>"));

      const hdl = document.createElement("dl");
      const pair = (label, sel, held) => {
        hdl.appendChild(B.el("dt", null, B.esc(label)));
        if (held === undefined || held === null || !isFinite(held)) {
          hdl.appendChild(B.el("dd", null, B.fmt(sel, 3) + " <span style='color:var(--ink-3)'>— not measurable on holdout</span>"));
          return;
        }
        const d = held - sel;
        const colour = d >= -0.01 ? "var(--good)" : d >= -0.05 ? "var(--warn)" : "var(--crit)";
        hdl.appendChild(B.el("dd", null,
          B.fmt(sel, 3) + " <span style='color:var(--ink-3)'>&rarr;</span> "
          + "<span class='hl'>" + B.fmt(held, 3) + "</span> "
          + "<span style='color:" + colour + "'>(" + (d >= 0 ? "+" : "") + d.toFixed(3) + ")</span>"));
      };
      pair("level skill", c.level_skill, c.holdout_level_skill);
      pair("shape skill", c.shape_skill, c.holdout_shape_skill);
      pair("tail skill", c.tail_skill, c.holdout_tail_skill);
      pair("drift robustness", c.drift_robustness, c.holdout_drift_robustness);
      pair("input-loss robustness", c.input_loss_robustness, c.holdout_input_loss_robustness);
      hold.appendChild(hdl);

      const drop = c.level_skill - c.holdout_level_skill;
      hold.appendChild(B.el("p", "note",
        Math.abs(drop) < 0.005
          ? "Holdout matches the ranking window: the choice carries little selection optimism."
          : (drop > 0
             ? "Level skill falls " + drop.toFixed(3) + " on data never used for ranking. That gap is the selection optimism a single-split design would have reported as accuracy."
             : "Level skill is " + Math.abs(drop).toFixed(3) + " higher on the holdout window than on the ranking window, so the ranking window was the harder period -- not evidence of a better model.")));
      spec.appendChild(hold);
    }

    card.appendChild(spec);
    host.appendChild(card);
  }
})(window.Bench);
