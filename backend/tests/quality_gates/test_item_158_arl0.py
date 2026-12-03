"""Quality gates for item [158] Average run length in control."""
import math

import numpy as np
from scipy import stats

from app.spc.run_length import average_run_length_in_control as arl0


def test_158_1():
    r = arl0(alpha=0.0027)
    assert abs(r["arl"] - 370.37) <= 1e-2 and abs(r["sdrl"] - 369.87) <= 1e-2 and abs(r["median_run_length"] - 256.4) <= 1e-1
    assert abs(arl0(3.0)["arl"] - 370.40) <= 1e-2
    two = arl0(2.0)
    assert abs(two["false_alarm_prob_per_point"] - 0.0455) <= 1e-4 and abs(two["arl"] - 21.98) <= 1e-2


def test_158_2():
    for L in (1.5, 2.0, 2.5, 3.0, 3.5):
        r = arl0(L)
        assert abs(r["false_alarm_prob_per_point"] - 2 * stats.norm.sf(L)) <= 1e-15 and abs(r["arl"] - 1 / (2 * stats.norm.sf(L))) <= 1e-9


def test_158_3():
    rng = np.random.default_rng(1583)
    runs = rng.geometric(arl0(3.0)["false_alarm_prob_per_point"], 200_000)
    assert abs(runs.mean() - arl0(3.0)["arl"]) / arl0(3.0)["arl"] < 0.02
    z = rng.standard_normal(2_000_000)
    first = np.flatnonzero(np.abs(z) > 3)
    gaps = np.diff(np.r_[-1, first]) 
    assert abs(gaps.mean() - arl0(3.0)["arl"]) / arl0(3.0)["arl"] < 0.1


def test_158_4():
    for a in (0.0027, 0.0455, 0.01):
        assert abs(arl0(alpha=a)["median_run_length"] - math.log(0.5) / math.log(1 - a)) <= 1e-12


def test_158_5():
    one, two = arl0(3.0, sides=1), arl0(3.0, sides=2)
    assert abs(one["false_alarm_prob_per_point"] - stats.norm.sf(3.0)) <= 1e-15 and abs(one["arl"] / two["arl"] - 2) <= 1e-12
