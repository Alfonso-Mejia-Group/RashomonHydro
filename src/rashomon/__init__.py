"""Goal-directed model selection over a Rashomon set.

The domain-free core: a three-axis taxonomy, the metrics that load those
axes, a model repository, and the scoring and ranking that turn them into a
decision. Nothing here knows what a reservoir is, or a building, and that is
the property the package exists to keep.

The split that produced this package was not drawn by taste. Every module
here was checked to have no transitive import reaching `guntersville.config`
or any of its data loaders; every module left behind had at least one. The
line is where the dependencies already were, not where it would have been
convenient to say they were.

    rashomon.taxonomy      three axes, metric definitions, Preferences, score
    rashomon.scoring       the metric implementations
    rashomon.repository    the model zoo, as ModelCards
    rashomon.models        the estimators themselves
    rashomon.sets          Rashomon-set construction
    rashomon.complexity    effective degrees of freedom, sensor counts
    rashomon.interpret     attribution
    rashomon.metrics       error statistics
    rashomon.rcompat       rolling means with R-compatible edges
    rashomon.report        figures
    rashomon.taxonomy_plot the simplex figure
    rashomon.figure_style  one style for every figure
    rashomon.provenance    run stamps

A project supplies its own data through the DataSource protocol in
src/rashomon/protocols.py and describes itself in a manifest; see
framework/examples/ for three that do.
"""

__version__ = "1.0.0"
