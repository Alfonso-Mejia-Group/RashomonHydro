"""H8, verified against the real library: kernlab 0.9.33 on R 4.6.2.

`test_constant_columns.py` pins the behaviour kernlab's rule implies. This
file pins the NUMBERS kernlab actually produced, so the rule cannot be
re-read later without the arithmetic noticing.

The design is generated here, written to CSV, fitted by R, and R's fitted
values baked in below; the scratch scripts are h8/fixture.R and
h8/compare.py. kernlab is not a test dependency, so the numbers travel with
the test rather than being recomputed.

What the library does, read off `obj@scaling` directly:

    no constant column   x.scale AND y.scale present
                         (y centred on 272.224, scaled by 6.955)
    one constant column  the scaling slot is EMPTY -- for gausspr and for
                         ksvm, with the warning "constant. Cannot scale
                         data." on both

and the damage, in R's own output: with the constant column present,
`gausspr` predicts a mean of 5.51 where y's mean is 272.22. The dot-product
GP has no intercept once y stops being centred, so the fit collapses towards
the origin. How bad that gets depends on the raw scale of X -- a large X
makes the kernel large relative to the fixed `var = 1` and the shrinkage is
slight, which is why the reviewer saw 0.25 degC on realistic inputs and this
design, whose X is around unit scale, loses almost everything.
"""
import warnings

import numpy as np
import pytest

from rashomon.models import GaussprLinear, SvmLinear


def _design():
    """Must match h8/fix_data.csv exactly -- R was fitted on those bytes."""
    rng = np.random.default_rng(8)
    n = 30
    X = rng.normal(0, 1, (n, 4)) * np.array([1.0, 5.0, 0.2, 10.0])
    y = X @ np.array([2.0, -1.0, 4.0, 0.5]) + 273.0 + rng.normal(0, 0.3, n)
    return X, np.column_stack([X, np.zeros(n)]), y


#: kernlab 0.9.33, gp_clean
_GP_CLEAN = np.array([
    273.27772576959, 273.019181211107, 268.422698720261,
    269.764965398309, 263.918302658288, 272.794677451007,
    274.737083648377, 250.842829103257, 272.830139190032,
    272.08260644645, 271.430562614591, 278.406975143927,
    271.37757264396, 278.246835579863, 262.138812730186,
    275.800325812397, 275.529878504043, 271.601408756737,
    266.610842870748, 262.883608937715, 274.007138277468,
    269.556197434008, 267.988729244081, 270.61636362591,
    272.148856253277, 279.680953358208, 282.351069450494,
    279.357784796141, 274.403505242205, 268.300253213895
])

#: kernlab 0.9.33, svm_clean
_SVM_CLEAN = np.array([
    272.839005178917, 272.751573984766, 268.58303954143,
    270.065807113632, 263.933721412026, 272.921085630734,
    274.684295712076, 250.280471673044, 273.121220216203,
    272.096601101528, 271.343316035082, 278.47682694355,
    271.208373151448, 277.863289270213, 262.318679267597,
    275.615153491818, 275.675076430537, 271.528191288595,
    266.826124052556, 262.811871739228, 274.247482821652,
    269.682121208095, 267.709521396232, 270.543347866022,
    272.098607026586, 279.611189103445, 282.666957996045,
    279.279327490507, 274.113948453367, 268.11069195784
])

#: kernlab 0.9.33, gp_const
_GP_CONST = np.array([
    -50.4647754850227, -113.040998752534, 60.7592680965072,
    68.8171297964668, 84.5828872930369, 52.6704814171905,
    -18.8522450898556, 120.770605059675, -21.9389552638277,
    170.883907192438, 134.73531361366, -78.2162190100067,
    -10.7462666989413, -147.797153144311, 87.4570788485246,
    -37.1174837884901, 89.6331589823887, 17.66750153227,
    52.0906293111494, 204.196539744681, 93.0719114259755,
    132.010455599526, 89.6210730545574, 19.7500313689174,
    66.7123322380717, 18.6502361523348, -69.1342523358901,
    -13.8747753931351, 31.1250529815325, -50.3816613428819
])

#: kernlab 0.9.33, svm_const
_SVM_CONST = np.array([
    273.482060455195, 273.179211400529, 268.125026718419,
    269.904671280432, 263.745216074854, 273.235961781509,
    274.858288161829, 249.901665408493, 273.071515005258,
    272.642677760742, 271.706153616293, 278.494206921636,
    271.538418160251, 277.880868524624, 261.5678212745,
    275.632370488808, 275.797900213798, 271.222712071192,
    266.487183586123, 262.585109363823, 273.866451741843,
    269.461216774498, 267.748977692076, 270.803635047424,
    272.263662813373, 280.045585133464, 283.155904955119,
    279.843303732924, 274.22551319486, 267.66174304524
])


def _fit(cls, Xi, y, **kw):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        return cls(**kw).fit(Xi, y).predict(Xi)


def test_the_gp_matches_kernlab_with_no_constant_column():
    """The case that always worked -- here to show the fixture is sound."""
    X, _, y = _design()
    got = _fit(GaussprLinear, X, y, var=1.0, amplitude=1.0)
    assert got == pytest.approx(_GP_CLEAN, abs=1e-8)


def test_the_svm_matches_kernlab_with_no_constant_column():
    X, _, y = _design()
    got = _fit(SvmLinear, X, y, C=1.0, epsilon=0.1)
    assert got == pytest.approx(_SVM_CLEAN, abs=1e-6)


def test_the_gp_matches_kernlab_when_a_column_is_constant():
    """H8 itself. Before the fix the port scaled and kernlab did not."""
    _, Xc, y = _design()
    got = _fit(GaussprLinear, Xc, y, var=1.0, amplitude=1.0)
    assert got == pytest.approx(_GP_CONST, abs=1e-8)


def test_the_svm_matches_kernlab_when_a_column_is_constant():
    _, Xc, y = _design()
    got = _fit(SvmLinear, Xc, y, C=1.0, epsilon=0.1)
    assert got == pytest.approx(_SVM_CONST, abs=1e-6)


def test_kernlabs_own_gp_has_lost_its_intercept():
    """Stated as an assertion about R's output, not the port's: this is a
    property of the library, and it is why the mode is worth a flag."""
    _, _, y = _design()
    # y never leaves 250-290. Without a centred y the dot-product GP has no
    # constant term, so R's own fitted values run from -113 to +85.
    assert y.min() > 240.0
    assert _GP_CONST.min() < 0.0
    assert _GP_CONST.mean() < 0.5 * y.mean()
    # and with scaling on, R lands where it should.
    assert _GP_CLEAN.mean() == pytest.approx(y.mean(), rel=0.01)


def test_dropping_the_column_deliberately_disagrees_with_r():
    """The other mode is not trying to reproduce R -- it is trying to be
    right -- so it must land near y where R does not."""
    _, Xc, y = _design()
    got = _fit(GaussprLinear, Xc, y, var=1.0, amplitude=1.0,
               constant_columns="drop")
    assert got.mean() == pytest.approx(y.mean(), rel=0.02)
    assert abs(got.mean() - _GP_CONST.mean()) > 100.0
