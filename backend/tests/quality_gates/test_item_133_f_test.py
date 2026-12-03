"""Quality gates for item [133] F-test for two variances."""
import numpy as np
from scipy import stats

from app.spc.inference import f_test_for_two_variances as ft


def _grp(var, n, seed):
    x = np.random.default_rng(seed).normal(size=n)
    return (x - x.mean()) / x.std(ddof=1) * np.sqrt(var)


def test_133_1():
    r = ft(_grp(2.5, 5, 1), _grp(2.5, 5, 2))
    assert abs(r["f"] - 1.0) <= 1e-9 and r["df1"] == 4 and r["df2"] == 4 and abs(r["p_value"] - 1.0) <= 1e-9
    r2 = ft(_grp(11.5, 5, 3), _grp(0.3, 5, 4))
    assert abs(r2["f"] - 38.3333) <= 1e-4 and abs(r2["p_value"] - 0.0038) <= 1e-4


def test_133_2():
    a, b = _grp(11.5, 5, 3), _grp(0.3, 5, 4)
    r = ft(a, b)
    f = 11.5 / 0.3
    assert abs(r["p_value"] - 2 * min(stats.f.cdf(f, 4, 4), stats.f.sf(f, 4, 4))) <= 1e-12
    assert abs(r["ratio_ci_lower"] - f / stats.f.ppf(0.975, 4, 4)) <= 1e-9 and abs(r["ratio_ci_upper"] - f / stats.f.ppf(0.025, 4, 4)) <= 1e-9


def test_133_3():
    rng = np.random.default_rng(1333)
    a, b = rng.normal(0, 1, 9), rng.normal(0, 2, 12)
    x, y = ft(a, b), ft(b, a)
    assert abs(x["f"] * y["f"] - 1) <= 1e-12 and abs(x["p_value"] - y["p_value"]) <= 1e-12


def test_133_4():
    rng = np.random.default_rng(1334)
    rej = np.mean([ft(rng.normal(0, 1, 15), rng.normal(0, 1, 15))["reject"] for _ in range(4000)])
    assert 0.04 <= rej <= 0.06


def test_133_5():
    rng = np.random.default_rng(1335)
    rej = np.mean([ft(rng.standard_t(3, 15), rng.standard_t(3, 15))["reject"] for _ in range(4000)])
    assert rej > 0.12                                  # equal variances, heavy tails: far above 5 %: the F test is not robust
