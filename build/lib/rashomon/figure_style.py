"""One figure style, applied by every script that saves a figure.

Why this is not mplscience
--------------------------
mplscience was evaluated for this and rejected, with two of its settings
adopted directly instead. The package is a single dict of about thirty
matplotlib rcParams. Measured against this project:

  already here      despine, tick sizing, type scale, legend frame -- all of
                    it was in 17_skill_vs_lead.py, just applied to one figure
                    out of three

  wrong here        figure.figsize (4, 4) would override the 13.5x9.5 report
                    grid and the 15x9 taxonomy panel; savefig.transparent
                    True gives figures a transparent background, which is not
                    what a journal wants

  inert here        font.sans-serif lists Helvetica and Computer Modern Sans
                    Serif. Neither is installed on this machine, so matplotlib
                    falls through to DejaVu Sans -- its own default -- while
                    emitting findfont warnings. The scientific font stack does
                    nothing it says it does

  worth taking      pdf.fonttype 42 and svg.fonttype "none", below

That left two one-line settings against a dependency on matplotlib AND
seaborn, in a project whose environment has already been broken once this
month by an unpinned install. The two lines won.

The two that matter
-------------------
`pdf.fonttype` defaults to 3. Type 3 is a PostScript font format that
embeds glyphs as drawing programs, and IEEE, ACM and Elsevier all reject
it outright -- a submission fails at upload, usually with an error that
does not say which figure is at fault. 42 is TrueType, which they accept.

`svg.fonttype` defaults to "path", which converts every label to outlines.
The figure still looks right and the text is no longer text: not editable,
not searchable, not selectable, and not fixable without regenerating the
figure from source. "none" keeps it as text.

Both are invisible until the moment they are expensive, which is why they
are set here rather than remembered.
"""
from __future__ import annotations

#: The project's ink. Deliberately not pure black: on a white page a slightly
#: blue-dark ink reads as considered rather than default, and the lighter two
#: give axis furniture a way to recede without turning grey-on-grey.
INK = "#10202B"
INK_2 = "#3E5461"
GRID = "#DDE4E9"

#: Applied by `apply()`. Kept as a module-level dict so a caller can inspect
#: or override a single entry without re-deriving the whole style.
RCPARAMS: dict = {
    # -- publication correctness. See the module docstring; these are the
    #    reason this file exists rather than a matter of taste.
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "svg.fonttype": "none",
    "savefig.transparent": False,

    # -- type scale. Small, because these figures are reproduced at column
    #    width and a 12pt label set at 6.4in wide arrives at the reader
    #    larger than the body text around it.
    "font.size": 9,
    "axes.labelsize": 9,
    "axes.titlesize": 10,
    "xtick.labelsize": 8,
    "ytick.labelsize": 8,
    "legend.fontsize": 8,

    # -- font stack. Named in the order they should be tried, and every one
    #    of them is a font that actually exists on a stock Windows, macOS or
    #    Linux box. Listing Helvetica first, as mplscience does, is a silent
    #    no-op anywhere Helvetica is not installed -- which includes every
    #    Windows machine, this one included.
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans", "sans-serif"],

    # -- frame. Two spines, not four: the top and right carry no information
    #    and close the figure off from the text it sits in.
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.edgecolor": INK_2,
    "axes.labelcolor": INK,
    "text.color": INK,
    "xtick.color": INK_2,
    "ytick.color": INK_2,
    "grid.color": GRID,
    "legend.frameon": False,

    # -- raster fallback. Vector output ignores this; it applies when a
    #    figure is saved as PNG for the dashboard or a draft.
    "figure.dpi": 200,
}


def apply() -> None:
    """Set the style globally. Call once, early, before any figure is made.

    Deliberately does NOT set figure.figsize. Size is a per-figure decision
    -- the report grid is 13.5x9.5, the taxonomy panel 15x9, the skill-vs-lead
    plot 6.4x3.8 -- and a style that overrides it silently reflows layouts
    that were tuned by hand.
    """
    import matplotlib.pyplot as plt
    plt.rcParams.update(RCPARAMS)


def context():
    """The same style, scoped to a `with` block, for a one-off figure."""
    import matplotlib
    return matplotlib.rc_context(RCPARAMS)
