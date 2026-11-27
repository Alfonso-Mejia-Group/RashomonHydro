"""Trade-off visualisation for a recommendation.

One figure, four panels, answering the questions a reviewer actually asks:

* how much accuracy does simplicity cost, and where does the recommendation sit?
* how large is the Rashomon set, and how fast does it grow with tolerance?
* which candidates survive a short training record?
* which survive an input dropping out at run time?

Every panel marks the Rashomon boundary and the selected model, so the figure
shows the decision rather than merely the data behind it.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

# Colour-blind-safe, and distinguishable in greyscale by lightness ordering.
FAMILY_COLOURS = {
    "GPR-linear": "#0173B2",
    "GLM": "#DE8F05",
    "SVR-linear": "#029E73",
    "PCR": "#CC78BC",
}
SELECTED = "#D55E00"
BOUNDARY = "#666666"


def tradeoff_figure(recommendation, path: Path = None, title: str = None):
    """Render the trade-off panels for a Recommendation."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    d = recommendation.candidates.copy()
    best = recommendation.selected
    rs = recommendation.rashomon
    d["rmse"] = np.sqrt(d.loss)

    # One style for every figure this project saves, including the PDF and
    # SVG font types a journal requires. figsize stays here, per figure.
    from . import figure_style as fstyle
    fstyle.apply()

    fig, axes = plt.subplots(2, 2, figsize=(13.5, 9.5))
    fig.suptitle(title or "Model trade-offs across the Rashomon set",
                 fontsize=14, fontweight="bold")

    def scatter(ax, x, y, xlabel, ylabel):
        for fam, colour in FAMILY_COLOURS.items():
            sub = d[d.family == fam]
            if sub.empty:
                continue
            ax.scatter(sub[x], sub[y], s=38, alpha=0.75, c=colour,
                       edgecolors="white", linewidth=0.5, label=fam, zorder=3)
        ax.set_xlabel(xlabel)
        ax.set_ylabel(ylabel)
        ax.grid(alpha=0.25, zorder=0)

    # --- 1. accuracy vs statistical complexity ---------------------------- #
    ax = axes[0, 0]
    scatter(ax, "effective_dof", "rmse",
            "effective degrees of freedom", "test RMSE (degC)")
    ax.axhline(np.sqrt(rs.threshold), color=BOUNDARY, ls="--", lw=1.2, zorder=2)
    ax.text(ax.get_xlim()[1], np.sqrt(rs.threshold), " Rashomon boundary ",
            va="bottom", ha="right", fontsize=8, color=BOUNDARY)
    ax.scatter([best.effective_dof], [np.sqrt(best.loss)], s=280, marker="*",
               c=SELECTED, edgecolors="black", linewidth=0.8, zorder=5)
    ax.set_title("Accuracy vs complexity", fontsize=11)

    # --- 2. Rashomon curve ------------------------------------------------ #
    ax = axes[0, 1]
    losses = np.sort(d.loss.to_numpy())
    best_loss = losses[0]
    eps = np.linspace(0, max(losses[-1] - best_loss, 1e-6), 200)
    ratio = [(d.loss <= best_loss + e).mean() for e in eps]
    ax.plot(eps, ratio, color="#0173B2", lw=2)
    ax.axvline(rs.threshold - best_loss, color=BOUNDARY, ls="--", lw=1.2)
    ax.text(rs.threshold - best_loss, 0.05, " operating tolerance",
            fontsize=8, color=BOUNDARY, rotation=90, va="bottom")
    ax.scatter([rs.threshold - best_loss], [rs.ratio], s=90, c=SELECTED,
               zorder=5, edgecolors="black", linewidth=0.6)
    ax.annotate(f"ratio = {rs.ratio:.2f}\n({rs.size} of {len(d)})",
                (rs.threshold - best_loss, rs.ratio),
                textcoords="offset points", xytext=(12, -22), fontsize=9)
    ax.set_xlabel("tolerance above best loss (degC$^2$)")
    ax.set_ylabel("fraction of model space admitted")
    ax.set_title("Rashomon curve", fontsize=11)
    ax.grid(alpha=0.25)
    ax.set_ylim(0, 1.05)

    # --- 3. robustness to a short record ---------------------------------- #
    ax = axes[1, 0]
    if "robustness" in d and d.robustness.notna().any():
        scatter(ax, "robustness", "rmse",
                "accuracy retained on a 3-month record", "test RMSE (degC)")
        ax.axhline(np.sqrt(rs.threshold), color=BOUNDARY, ls="--", lw=1.2)
        if np.isfinite(best.get("robustness", np.nan)):
            ax.scatter([best.robustness], [np.sqrt(best.loss)], s=280, marker="*",
                       c=SELECTED, edgecolors="black", linewidth=0.8, zorder=5)
    ax.set_title("Robustness to a sparse record", fontsize=11)

    # --- 4. robustness to a lost input ------------------------------------ #
    ax = axes[1, 1]
    if "missing_robustness" in d and d.missing_robustness.notna().any():
        scatter(ax, "missing_robustness", "rmse",
                "accuracy retained, worst single lost input", "test RMSE (degC)")
        ax.axhline(np.sqrt(rs.threshold), color=BOUNDARY, ls="--", lw=1.2)
        if np.isfinite(best.get("missing_robustness", np.nan)):
            ax.scatter([best.missing_robustness], [np.sqrt(best.loss)], s=280,
                       marker="*", c=SELECTED, edgecolors="black",
                       linewidth=0.8, zorder=5)
    ax.set_title("Robustness to a lost input", fontsize=11)

    handles = [Line2D([], [], marker="o", ls="", color=c, label=f)
               for f, c in FAMILY_COLOURS.items() if (d.family == f).any()]
    handles.append(Line2D([], [], marker="*", ls="", color=SELECTED,
                          markersize=15, markeredgecolor="black",
                          label="recommended"))
    handles.append(Line2D([], [], ls="--", color=BOUNDARY,
                          label="Rashomon boundary"))
    fig.legend(handles=handles, loc="lower center", ncol=len(handles),
               frameon=False, fontsize=10, bbox_to_anchor=(0.5, -0.005))
    fig.tight_layout(rect=(0, 0.045, 1, 0.96))

    if path is not None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(path, dpi=150, bbox_inches="tight")
    return fig


def decision_trail(recommendation) -> str:
    """Every decision the search made, in the order it made them."""
    rec = recommendation
    d = rec.candidates
    lines = ["DECISION TRAIL", "=" * 78]

    lines.append(f"  1. Transformations tried : "
                 f"{sorted(d.ma.unique())} hour windows x "
                 f"{sorted(d['align'].unique())} alignment")
    lines.append(f"  2. Feature sets tried    : {d.feature_set.nunique()} "
                 f"({', '.join(sorted(d.feature_set.unique())[:6])}"
                 f"{'...' if d.feature_set.nunique() > 6 else ''})")
    lines.append(f"  3. Model families tried  : {', '.join(sorted(d.family.unique()))}")
    lines.append(f"  4. Candidates evaluated  : {len(d)}")
    lines.append(f"  5. Rashomon set          : {rec.rashomon.size} admitted "
                 f"(ratio {rec.rashomon.ratio:.2f}) at loss <= "
                 f"{rec.rashomon.threshold:.4f}")
    lines.append(f"  6. Ranked on             : "
                 f"{', '.join(f'{k} ({v:.0%})' for k, v in rec.criteria.weights.items())}")

    relax = getattr(rec, "relaxations", [])
    if relax:
        lines += ["", "  REQUIREMENTS THAT COULD NOT BE MET", "  " + "-" * 74]
        for r in relax:
            lines.append(f"  ! {r.axis}: requested {r.requested!r}")
            lines.append(f"      {r.reason}")
    else:
        lines += ["", "  All stated requirements were met without relaxation."]
    return "\n".join(lines)
