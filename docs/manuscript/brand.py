"""One visual identity for every figure in the manuscript.

The colours and inks are the dashboard's (dashboard/src/css, 00-config.js),
so a reader who opens the dashboard after the paper sees the same system.
The sizes and the font are the journal's: Environmental Modelling & Software
asks for artwork at one of three widths, in Arial/Helvetica (or similar),
with lettering that is still legible at final size, and fonts embedded.

The TikZ figures (Figure 1 and the graphical abstract) take the same values
from framework_pictograms.tex. Change a colour in both places.
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from rashomon import figure_style as fstyle  # noqa: E402

# -- inks and lines: dashboard --ink, --ink-2, --ink-3, --line, --line-soft
INK, INK_2, INK_3 = "#10202B", "#3E5461", "#6B818D"
LINE, GRID = "#CBD5DB", "#DDE4E9"
PICK = "#C2410C"            # the recommended candidate, as on the dashboard
OTHER = "#8899A2"           # neutral: training data, unclassified

# -- categorical ramp: dashboard B.RAMP, in its order. Slots 1-3 are the set
#    scripts/17 checked for colour-vision deficiency; figures that need only
#    two or three categories use those, and repeat the distinction in marker
#    shape or line style.
RAMP = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100",
        "#e87ba4", "#008300", "#6250d6", "#e34948"]
BLUE, ORANGE, AQUA = RAMP[:3]

# -- widths: the journal's single, 1.5 and double column, in inches
MM = 1 / 25.4
W1, W15, W2 = 90 * MM, 140 * MM, 190 * MM

# -- type, in points at final size (the journal's floor is about 6 pt)
FS, FS_SMALL, FS_TINY = 8.0, 7.0, 6.5

# -- strokes, in points
LW_AXIS, LW_GRID, LW_DATA, LW_REF = 0.6, 0.5, 1.5, 0.9


def apply() -> None:
    """The repository style (embedded TrueType, Arial, two spines) at the
    manuscript's type scale."""
    import matplotlib.pyplot as plt
    fstyle.apply()
    plt.rcParams.update({
        "font.size": FS, "axes.labelsize": FS, "axes.titlesize": FS,
        "xtick.labelsize": FS_SMALL, "ytick.labelsize": FS_SMALL,
        "legend.fontsize": FS_SMALL, "legend.frameon": False,
        "axes.linewidth": LW_AXIS, "axes.edgecolor": INK_2,
        "xtick.major.width": LW_AXIS, "ytick.major.width": LW_AXIS,
        "xtick.major.size": 3, "ytick.major.size": 3,
        "grid.color": GRID, "grid.linewidth": LW_GRID,
        "axes.grid": True, "axes.axisbelow": True,
        "lines.linewidth": LW_DATA,
        "savefig.dpi": 600,
        "figure.constrained_layout.use": True,
    })


def family_colours(candidates, key="holdout_level_skill", lower=False):
    """Family -> colour, assigned as the dashboard assigns it: families in
    order of their best held-out score, taking the ramp in order."""
    best = {}
    for c in candidates:
        v = c.get(key)
        if v is None or v != v:
            continue
        f = c["family"]
        best[f] = v if f not in best else (min if lower else max)(best[f], v)
    order = sorted(best, key=lambda f: ((best[f] if lower else -best[f]), f))
    return {f: (RAMP[i] if i < len(RAMP) else OTHER) for i, f in enumerate(order)}
