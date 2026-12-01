// Part of the Model Selection Bench. Assembled by dashboard/build.py.
(function (B) {
  "use strict";

  B.renderRunners = function renderRunners(ranked) {
    const host = document.getElementById("runners");
    host.textContent = "";
    const sec = document.getElementById("runners-sec");
    const rest = ranked.slice(1, 4);
    sec.style.display = rest.length ? "" : "none";
    rest.forEach((r, i) => {
      const card = B.el("div", "panel runner");
      card.appendChild(B.el("div", "rk", "RANK " + (i + 2)));
      card.appendChild(B.el("div", "nm", B.esc(r.c.family) + " · " + B.esc(r.c.feature_set)));
      card.appendChild(B.el("div", "sc", r.overall.toFixed(3) + "  ·  " + r.c.ma + "h " + B.esc(r.c.align)));
      const mb = B.el("div", "minibars");
      B.AXES.forEach(ax => {
        const t = B.el("div", "track");
        const f = B.el("div", "fill");
        const av = r.axisScores[ax];
        f.style.width = (av === null ? 0 : av * 100).toFixed(1) + "%";
        // By position: axis one is the accent, then rank2, then rank3.
        // Matching on the literal name gave every axis the third colour in
        // any project that calls them something else.
        f.style.background = ["var(--accent)", "var(--rank2)", "var(--rank3)"][
          B.AXES.indexOf(ax)] || "var(--rank3)";
        t.appendChild(f); mb.appendChild(t);
      });
      card.appendChild(mb);
      host.appendChild(card);
    });
  }
})(window.Bench);
