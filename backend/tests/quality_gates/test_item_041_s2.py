"""Quality gates for item [41] S2 (variance) chart."""
import numpy as np
from scipy import stats

from app.spc.charts_variables import s2_variance_chart
from app.spc.subgroups import fixed_limits_phase_ii


def test_41_1():
    r = s2_variance_chart([2.5] * 4, [5] * 4)
    assert abs(stats.chi2.ppf(0.99865, 4) - 17.8004) <= 1e-3 and abs(stats.chi2.ppf(0.00135, 4) - 0.1058) <= 1e-3
    assert abs(r.ucl - 11.1253) <= 1e-3 and abs(r.lcl - 0.0661) <= 1e-3 and abs(r.cl - 2.5) <= 1e-9
    r2 = s2_variance_chart([2.5] * 4, [2] * 4)
    assert abs(r2.ucl - 25.6820) <= 1e-2 or abs(r2.ucl - 2.5 * stats.chi2.ppf(0.99865, 1)) <= 1e-9


def test_41_2():
    r = s2_variance_chart([2.5] * 4, [5] * 4)
    assert abs(r.ucl - 2.5 * stats.chi2.ppf(1 - 0.00135, 4) / 4) <= 1e-12
    assert abs(r.lcl - 2.5 * stats.chi2.ppf(0.00135, 4) / 4) <= 1e-12


def test_41_3():
    r = s2_variance_chart([2.5] * 4, [5] * 4)
    assert 0 < r.lcl < r.cl < r.ucl                                        # swapped quantiles would give LCL > UCL
    assert r.lcl < r.ucl


def test_41_4():
    rng = np.random.default_rng(414)
    base = rng.standard_normal((40000, 5))
    r = s2_variance_chart(base.var(1, ddof=1), [5] * 40000)
    new = rng.standard_normal((400_000, 5)).var(1, ddof=1)
    sig = fixed_limits_phase_ii(new, r.ucl, r.lcl)
    hi, lo = sig.count("high") / len(new), sig.count("low") / len(new)
    assert 0.0008 <= hi <= 0.0020 and 0.0005 <= lo <= 0.0025


def test_41_5():
    var, sizes = [2.0, 3.0, 4.0], [4, 5, 6]
    r = s2_variance_chart(var, sizes)
    pooled = sum((n - 1) * v for n, v in zip(sizes, var)) / sum(n - 1 for n in sizes)
    assert abs(r.cl - pooled) <= 1e-12
    for i, n in enumerate(sizes):
        assert abs(r.point_ucl[i] - pooled * stats.chi2.ppf(1 - 0.00135, n - 1) / (n - 1)) <= 1e-9
        assert abs(r.point_lcl[i] - pooled * stats.chi2.ppf(0.00135, n - 1) / (n - 1)) <= 1e-9
