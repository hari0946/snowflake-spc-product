"""Quality gates for item [159] Average run length after a shift."""
import numpy as np
from scipy import stats

from app.spc.run_length import average_run_length_after_a_shift as arl1, xbar_power


def test_159_1():
    r = arl1(1.0, 1, 3.0)
    assert abs(r["detect_prob_per_point"] - 0.022782) <= 1e-5 and abs(1 - (stats.norm.cdf(2) - stats.norm.cdf(-4)) - 0.022782) <= 1e-5 and abs(r["arl"] - 43.89) <= 1e-2
    two = arl1(2.0, 1, 3.0)
    assert abs(two["detect_prob_per_point"] - 0.1587) <= 1e-4 and abs(two["arl"] - 6.30) <= 1e-2
    assert abs(arl1(0.0, 1, 3.0)["arl"] - 370.40) <= 1e-2


def test_159_2():
    for d, n in ((0.5, 1), (1.0, 4), (2.0, 5), (1.5, 9)):
        ref = 1 - (stats.norm.cdf(3 - d * np.sqrt(n)) - stats.norm.cdf(-3 - d * np.sqrt(n)))
        assert abs(arl1(d, n, 3.0)["detect_prob_per_point"] - ref) <= 1e-12


def test_159_3():
    a = [arl1(d, 1)["arl"] for d in (0.5, 1.0, 1.5, 2.0, 3.0)]
    b = [arl1(1.0, n)["arl"] for n in (1, 2, 4, 9)]
    assert a == sorted(a, reverse=True) and b == sorted(b, reverse=True)


def test_159_4():
    p = xbar_power(1.0, 1, 3.0)
    assert abs(p - (stats.norm.sf(2.0) + stats.norm.cdf(-4.0))) <= 1e-15 and p > stats.norm.sf(2.0)         # the wrong-side tail is included
    assert abs(arl1(1.0)["arl"] - arl1(-1.0)["arl"]) <= 1e-12


def test_159_5():
    r = arl1(1.5, 4, 3.0)
    assert abs(r["arl"] - 1 / r["detect_prob_per_point"]) <= 1e-12 and abs(r["arl"] - 1 / xbar_power(1.5, 4, 3.0)) <= 1e-12
