"""Unified visual for the three-axis selection.

One figure. Left: every candidate on the three aggregate axes, so relative
standing is visible at a glance. Right: the metric detail behind the top
candidates, so the aggregate can be taken apart.

Nothing is hidden -- gated-out candidates are drawn in grey rather than dropped,
because "why was that not chosen" is the first question a reviewer asks.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from . import taxonomy as _tx
from .taxonomy import metrics_for

RANK_COLOURS = ["#D55E00", "#0173B2", "#029E73"]
OTHER = "#BBBBBB"
GATED = "#E8E8E8"


def selection_figure(ranked, preferences, path=None, top=3, title=None):
    """Aggregate standing, metric detail, and the weighting that produced them."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    active = metrics_for(preferences.output_type)
    axis_w = preferences.normalised_axis_weights()
    eligible = ranked[ranked.eligible].reset_index(drop=True)
    gated = ranked[~ranked.eligible]
    leaders = eligible.head(top)

    # One style for every figure this project saves, including the PDF and
    # SVG font types a journal requires. figsize stays here, per figure.
    from . import figure_style as fstyle
    fstyle.apply()

    fig = plt.figure(figsize=(15, 9))
    gs = fig.add_gridspec(2, 2, width_ratios=[1.05, 1.25], height_ratios=[1, 1],
                          hspace=0.34, wspace=0.26)
    fig.suptitle(title or "Model selection across three axes",
                 fontsize=15, fontweight="bold")

    # ---- 1. accuracy vs maintainability, sized by interpretability ------- #
    ax = fig.add_subplot(gs[0, 0])
    if len(gated):
        ax.scatter(gated.get("accuracy_score", pd.Series(dtype=float)),
                   gated.get("maintainability_score", pd.Series(dtype=float)),
                   s=45, c=GATED, marker="x", label="not ranked", zorder=2)
    ax.scatter(eligible.accuracy_score, eligible.maintainability_score,
               s=40 + 320 * eligible.interpretability_score.fillna(0.5),
               c=OTHER, alpha=0.65, edgecolors="white", linewidth=0.6, zorder=3)
    for i, (_, r) in enumerate(leaders.iterrows()):
        ax.scatter([r.accuracy_score], [r.maintainability_score],
                   s=40 + 320 * (r.interpretability_score if np.isfinite(
                       r.interpretability_score) else 0.5),
                   c=RANK_COLOURS[i % len(RANK_COLOURS)], edgecolors="black",
                   linewidth=1.1, zorder=5)
        ax.annotate(f"{i + 1}", (r.accuracy_score, r.maintainability_score),
                    ha="center", va="center", fontsize=9, fontweight="bold",
                    color="white", zorder=6)
    ax.set_xlabel("accuracy score")
    ax.set_ylabel("maintainability score")
    ax.set_title("Aggregate axes  (marker size = interpretability)", fontsize=11)
    ax.grid(alpha=0.25)

    # ---- 2. axis bars for the leaders ------------------------------------ #
    ax = fig.add_subplot(gs[1, 0])
    width = 0.8 / max(len(leaders), 1)
    x = np.arange(len(_tx.AXES))
    for i, (_, r) in enumerate(leaders.iterrows()):
        vals = [r.get(f"{a}_score", np.nan) for a in _tx.AXES]
        ax.bar(x + i * width - 0.4 + width / 2, vals, width * 0.92,
               color=RANK_COLOURS[i % len(RANK_COLOURS)],
               label=f"{i + 1}. {r.model_id[:34]}")
    ax.set_xticks(x)
    ax.set_xticklabels([f"{a}\n[{axis_w[a]:.0%}]" for a in _tx.AXES], fontsize=9)
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("axis score")
    ax.set_title("Axis scores, with the weights applied", fontsize=11)
    ax.legend(fontsize=7.5, loc="lower right", framealpha=0.9)
    ax.grid(alpha=0.25, axis="y")

    # ---- 3. metric detail ------------------------------------------------ #
    ax = fig.add_subplot(gs[:, 1])
    names = [m.name for m in active if f"{m.name}_score" in ranked.columns]
    ypos = np.arange(len(names))
    for j, name in enumerate(names):
        col = f"{name}_score"
        ax.scatter(eligible[col], np.full(len(eligible), j), s=26, c=OTHER,
                   alpha=0.6, zorder=2)
    for i, (_, r) in enumerate(leaders.iterrows()):
        vals = [r.get(f"{n}_score", np.nan) for n in names]
        ax.plot(vals, ypos, "o-", color=RANK_COLOURS[i % len(RANK_COLOURS)],
                lw=1.8, ms=8, markeredgecolor="white", zorder=5,
                label=f"{i + 1}. {r.model_id[:34]}")
    boundaries, seen = [], None
    for j, name in enumerate(names):
        axis = next(m.axis for m in active if m.name == name)
        if seen is not None and axis != seen:
            boundaries.append(j - 0.5)
        seen = axis
    for b in boundaries:
        ax.axhline(b, color="#999999", lw=0.8, ls=":")
    ax.set_yticks(ypos)
    ax.set_yticklabels(
        [f"{n}\n({next(m.axis for m in active if m.name == n)[:5]})" for n in names],
        fontsize=8)
    ax.invert_yaxis()
    ax.set_xlim(-0.03, 1.05)
    ax.set_xlabel("metric score  (1 = best in this pool)")
    ax.set_title("Metric detail behind the aggregates", fontsize=11)
    ax.legend(fontsize=7.5, loc="lower left", framealpha=0.9)
    ax.grid(alpha=0.25, axis="x")

    handles = [Line2D([], [], marker="o", ls="", color=OTHER, label="other candidates")]
    if len(gated):
        handles.append(Line2D([], [], marker="x", ls="", color=GATED,
                              label=f"not ranked ({len(gated)})"))
    fig.legend(handles=handles, loc="lower center", ncol=2, frameon=False,
               fontsize=9, bbox_to_anchor=(0.28, -0.01))
    fig.tight_layout(rect=(0, 0.035, 1, 0.955))

    if path is not None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(path, dpi=150, bbox_inches="tight")
    return fig
