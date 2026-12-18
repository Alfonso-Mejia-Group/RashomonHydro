"""Draw the manuscript's data figures from the exported bench payloads.

    python docs/manuscript/make_figures.py

Writes vector PDFs into docs/manuscript/figures/, one file per figure, named
by its number in the paper (Figure_2.pdf ...). Figure 1 is the framework
chart and is drawn in LaTeX (Figure_1.tex).

Nothing here fits a model. Every mark is read from a payload the
repository's exporters already wrote, so a figure cannot disagree with the
table or the macro quoting the same quantity. Titles are left off the
artwork on purpose: the journal sets them in the caption.

Colours, type and sizes come from brand.py and nowhere else.
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.patheffects as pe  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Circle  # noqa: E402
from matplotlib.ticker import MultipleLocator  # noqa: E402

import brand as B  # noqa: E402

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
DATA = ROOT / "dashboard" / "data"
OUT = HERE / "figures"
OUT.mkdir(exist_ok=True)


def save(fig, name):
    p = OUT / f"{name}.pdf"
    fig.savefig(p)          # no tight crop: the page IS the journal width
    plt.close(fig)
    print("wrote", p.relative_to(ROOT))


def load(name):
    p = DATA / name
    return json.loads(p.read_text(encoding="utf8")) if p.exists() else None


# ---------------------------------------------------------------- Figure 2
def fig_ternary(bench, series):
    """The reservoir Rashomon set on the three-axis simplex, drawn as the
    dashboard draws it (dashboard/src/js/55-ternary.js).

    Position is the MIX of a candidate's three axis scores, normalised to sum
    to one, so it shows where a candidate's strengths lie and not how strong
    it is. Magnitude is carried by marker radius, 2.5 + 6 x overall score on
    a 430-unit side, the dashboard's rule. There is no marker for the
    weighting, for the reason given in that file.
    """
    from rashomon import taxonomy as tx
    cands = bench["uses"]["simulation"]["candidates"]
    df = pd.DataFrame(cands)
    axes = [a["name"] for a in bench["axes"]]
    label = {a["name"]: a.get("label") or a["name"] for a in bench["axes"]}
    equal = (1 / 3, 1 / 3, 1 / 3)

    def ranked(w):
        prefs = tx.Preferences(model_use=tx.ModelUse("simulation"),
                               output_type=tx.OutputType("deterministic"),
                               axis_weights=dict(zip(axes, w)))
        return tx.score(df, prefs)

    r = ranked(equal)
    ref = [series["frames"][f"ma{m}|{a}"]["mse_climatology"]["select"]
           for m, a in zip(r.ma, r["align"])]
    member = (r.level_skill > 0) & ((1 - r.level_skill) * ref <= bench["acceptance_mse"])
    e = r[r.eligible & member].set_index("model_id").sort_values("overall_score")
    S = e[[f"{a}_score" for a in axes]].to_numpy(float)
    mix = S / S.sum(axis=1, keepdims=True)

    h = np.sqrt(3) / 2
    C = np.array([[0.5, h], [0.0, 0.0], [1.0, 0.0]])     # top, left, right
    centroid = C.mean(axis=0)
    xy = mix @ C
    px = 1 / 430                                          # one dashboard pixel

    xlim, ylim = (-0.06, 1.06), (-0.31, h + 0.09)
    fig = plt.figure(figsize=(B.W15, B.W15 * (ylim[1] - ylim[0]) / (xlim[1] - xlim[0])),
                     layout="none")
    ax = fig.add_axes([0, 0, 1, 1])
    ax.grid(False)

    def edge_point(i, f):
        """On axis i's own edge at share f: the edge where axis i+2 is zero."""
        w = np.zeros(3)
        w[i], w[(i + 1) % 3] = f, 1 - f
        return w @ C

    for k in range(1, 5):                                 # iso-share grid
        f = k / 5
        for i in range(3):
            a = f * C[i] + (1 - f) * C[(i + 1) % 3]
            b = f * C[i] + (1 - f) * C[(i + 2) % 3]
            ax.plot([a[0], b[0]], [a[1], b[1]], color=B.GRID, lw=0.6, zorder=1)
            p = edge_point(i, f)
            d = p - centroid
            d = d / np.hypot(*d)
            t = p + d * 16 * px
            ha = "left" if d[0] > 0.03 else "right" if d[0] < -0.03 else "center"
            ax.text(t[0], t[1], f"{f:.1f}", ha=ha, va="center",
                    fontsize=B.FS_TINY, color=B.INK_3, zorder=2)
    ax.plot(*np.vstack([C, C[:1]]).T, color=B.LINE, lw=0.9, zorder=2)

    colour = B.family_colours(cands)
    for (x, y), fam, o in zip(xy, e.family, e.overall_score):
        ax.add_patch(Circle((x, y), (2.5 + 6 * o) * px, facecolor=colour[fam],
                            alpha=0.55, edgecolor="white", lw=0.5, zorder=3))

    halo = [pe.withStroke(linewidth=2.2, foreground="white")]

    def pick(mid, text, col, dx, dy):
        i = list(e.index).index(mid)
        x, y = xy[i]
        ax.add_patch(Circle((x, y), (2.5 + 6 * e.overall_score.iloc[i] + 5) * px,
                            facecolor="none", edgecolor=col, lw=1.3, zorder=5))
        ax.annotate(text, (x, y), xytext=(x + dx, y + dy), fontsize=B.FS_SMALL,
                    color=col, weight="bold", ha="right", va="center", zorder=6,
                    path_effects=halo,
                    arrowprops=dict(arrowstyle="-", color=col, lw=0.7,
                                    shrinkA=0, shrinkB=5))

    eq = e.overall_score.idxmax()
    ra = ranked((5 / 7, 1 / 7, 1 / 7)).set_index("model_id")
    acc = ra.loc[e.index].overall_score.idxmax()
    pick(eq, f"first, equal weights\n{e.family[eq]}", B.PICK, -0.17, 0.05)
    if acc != eq:
        pick(acc, f"first, accuracy weighted 5:1:1\n{e.family[acc]}", B.INK_2, -0.15, 0.2)

    def corner(i, x, y, ha, va):
        ax.text(x, y, f"{label[axes[i]].upper()}  {round(equal[i] * 100)}%",
                ha=ha, va=va, fontsize=B.FS_SMALL, weight="bold", color=B.INK_2)

    corner(0, C[0, 0], C[0, 1] + 16 * px, "center", "bottom")
    corner(1, C[1, 0] - 6 * px, C[1, 1] - 34 * px, "left", "top")
    corner(2, C[2, 0] + 6 * px, C[2, 1] - 34 * px, "right", "top")

    fams = [f for f in colour if f in set(e.family)]
    ax.legend([Line2D([], [], marker="o", ls="", ms=5, color=colour[f], alpha=0.8)
               for f in fams], fams, loc="upper center", ncol=4,
              bbox_to_anchor=(0.5, 0.115), handletextpad=0.1, columnspacing=1.0)
    ax.set_aspect("equal")
    ax.set_xlim(*xlim)
    ax.set_ylim(*ylim)
    ax.axis("off")
    save(fig, "Figure_2")


# ---------------------------------------------------------------- Figure 3
def fig_building(bld):
    """Accuracy against operating cost inside the building acceptance set."""
    c = pd.DataFrame(bld["uses"]["simulation"]["candidates"])
    e = c[c.eligible]
    badge = e.feature_set.isin(["with_badge", "all"])
    fig, ax = plt.subplots(figsize=(B.W1, B.W1 * 0.85))
    ax.scatter(e[badge].accuracy_score, e[badge].operating_cost_score, s=26,
               marker="s", color=B.ORANGE, label="uses the badge sensor", zorder=3)
    ax.scatter(e[~badge].accuracy_score, e[~badge].operating_cost_score, s=26,
               marker="o", color=B.BLUE, label="weather and schedule only", zorder=3)
    top = e.loc[e.overall_score.idxmax()]
    ax.scatter([top.accuracy_score], [top.operating_cost_score], s=95,
               marker="o", facecolor="none", edgecolor=B.PICK, lw=1.3, zorder=4,
               label="ranked first at the declared weights")
    ax.set_xlabel("accuracy axis score (selection window)")
    ax.set_ylabel("operating-cost axis score")
    ax.legend(loc="center left", bbox_to_anchor=(0.0, 0.42))
    save(fig, "Figure_3")


# ---------------------------------------------------------------- Figure 4
def fig_select_vs_holdout(bench):
    """Selection-window skill against held-out skill, reservoir simulation."""
    c = pd.DataFrame(bench["uses"]["simulation"]["candidates"])
    c = c[(c.level_skill > 0) & (c.holdout_level_skill > 0)]
    depth = c.feature_set.str.contains("temp") | (c.feature_set == "manual_selection")
    fig, ax = plt.subplots(figsize=(B.W1, B.W1))
    lo = 0.25
    ax.plot([lo, 1], [lo, 1], color=B.INK_2, lw=B.LW_REF, ls=(0, (4, 3)), zorder=1)
    ax.scatter(c[~depth].level_skill, c[~depth].holdout_level_skill, s=14,
               marker="s", facecolor="none", edgecolor=B.ORANGE, lw=0.9,
               label="no in-situ temperature inputs", zorder=2)
    ax.scatter(c[depth].level_skill, c[depth].holdout_level_skill, s=12,
               marker="o", color=B.BLUE, alpha=0.55, lw=0,
               label="with in-situ temperature inputs", zorder=3)
    lead = c.loc[c.level_skill.idxmax()]
    ax.scatter([lead.level_skill], [lead.holdout_level_skill], s=52,
               marker="D", facecolor="none", edgecolor=B.INK, lw=1.2, zorder=5,
               label="most accurate on selection window")
    best = c.loc[c.holdout_level_skill.idxmax()]
    ax.scatter([best.level_skill], [best.holdout_level_skill], s=60,
               marker="^", facecolor="none", edgecolor=B.INK, lw=1.2, zorder=5,
               label="most accurate on held-out window")
    ax.set_xlim(lo, 1)
    ax.set_ylim(lo, 1)
    ax.set_aspect("equal")
    for a in (ax.xaxis, ax.yaxis):
        a.set_major_locator(MultipleLocator(0.1))
    ax.set_xlabel("level skill, selection window")
    ax.set_ylabel("level skill, held-out window")
    ax.legend(loc="upper left", fontsize=B.FS_TINY, borderpad=0.2)
    save(fig, "Figure_4")


# ---------------------------------------------------------------- Figure 5
def fig_verdicts(bench):
    """Paired block-bootstrap intervals against the leader, for the
    simulation use (a) and the forecast use (b).

    The two panels are in the units the framework reports: squared error for
    the hourly simulation comparison, RMSE over all lead times for the
    forecast comparison (rashomon/uncertainty.py). Colour and fill say
    whether the interval excludes zero; shape says whether the candidate
    emits a predictive distribution.
    """
    fig, axs = plt.subplots(1, 2, figsize=(B.W2, B.W2 * 0.56))
    spec = [("simulation", r"mean squared-error difference from the leader ($^\circ$C$^2$)",
             0.25, "(a) simulation"),
            ("forecast", r"root-mean-square error difference from the leader ($^\circ$C)",
             0.25, "(b) forecast")]
    for ax, (use, xlabel, step, tag) in zip(axs, spec):
        rows = [c for c in bench["uses"][use]["candidates"]
                if isinstance(c.get("vs_leader"), dict)
                and "distinguishable" in c["vs_leader"]]
        rows.sort(key=lambda c: c["vs_leader"]["delta_vs_leader"])
        for i, c in enumerate(rows):
            v = c["vs_leader"]
            tied = not v["distinguishable"]
            col = B.INK_2 if tied else B.ORANGE
            ax.plot([v["ci_lo"], v["ci_hi"]], [i, i], color=col, lw=1.2,
                    solid_capstyle="butt")
            prob = bool(c.get("is_probabilistic"))
            ax.plot([v["delta_vs_leader"]], [i], marker="D" if prob else "o",
                    ms=4.6 if prob else 3.4, color=col,
                    mfc="white" if tied else col, mew=0.9)
            if c["family"] in ("Persistence", "DampedPersistence"):
                name = "damped persistence" if c["family"].startswith("Damped") else "persistence"
                ax.annotate(name, (v["ci_hi"], i), xytext=(4, 0),
                            textcoords="offset points", va="center",
                            fontsize=B.FS_TINY, color=B.INK_2)
        ax.axvline(0, color=B.INK, lw=B.LW_REF)
        ax.set_yticks([])
        ax.set_ylim(-1, len(rows))
        ax.set_ylabel(f"compared candidates (n = {len(rows)})")
        ax.set_xlabel(xlabel)
        ax.xaxis.set_major_locator(MultipleLocator(step))
        ax.grid(True, axis="x")
        ax.grid(False, axis="y")
        ax.set_title(tag, loc="left", fontsize=B.FS, weight="bold", color=B.INK)
    handles = [
        Line2D([], [], color=B.INK_2, marker="o", mfc="white", ms=3.6, lw=1.2,
               label="interval contains zero (not distinguishable)"),
        Line2D([], [], color=B.ORANGE, marker="o", ms=3.6, lw=1.2,
               label="interval excludes zero"),
        Line2D([], [], color=B.INK_3, marker="o", mfc="white", ms=3.6, ls="",
               label="deterministic candidate"),
        Line2D([], [], color=B.INK_3, marker="D", mfc="white", ms=4.6, ls="",
               label="probabilistic candidate"),
    ]
    fig.legend(handles=handles, loc="outside lower center", ncol=4,
               handletextpad=0.4, columnspacing=1.4)
    save(fig, "Figure_5")


# ---------------------------------------------------------------- Figure 6
def fig_skill_vs_lead():
    """Forecast skill by lead time; data written by scripts/17."""
    p = ROOT / "docs" / "figures" / "skill_vs_lead.csv"
    if not p.exists():
        return
    s = pd.read_csv(p).set_index("lead_hour")
    fig, ax = plt.subplots(figsize=(B.W15, B.W15 * 0.55))
    ax.axhline(0.0, color=B.INK_2, lw=B.LW_REF)
    ax.axhline(float(s.simulation_ceiling.iloc[0]), color=B.INK, lw=1.1,
               ls=(0, (5, 3)), label="best simulation candidate (in-situ sensors)")
    styles = [(B.BLUE, "-"), (B.AQUA, (0, (6, 2))), (B.ORANGE, (0, (2, 1.5)))]
    for (col, ls), name in zip(styles, s.columns[:3]):
        ax.plot(s.index, s[name], color=col, lw=B.LW_DATA, ls=ls, label=name)
    ax.set_xlim(0, 384)
    ax.set_xticks(range(0, 385, 48))
    ax.set_xlabel("forecast lead time (h)")
    ax.set_ylabel("skill against hour-of-year climatology")
    ax.legend(loc="lower left")
    save(fig, "Figure_6")


def main():
    B.apply()
    bench = load("bench.json")
    if bench:
        series = load("series.json")
        if series:
            fig_ternary(bench, series)
        fig_select_vs_holdout(bench)
        fig_verdicts(bench)
    bld = load("building.json")
    if bld:
        fig_building(bld)
    fig_skill_vs_lead()


if __name__ == "__main__":
    main()
