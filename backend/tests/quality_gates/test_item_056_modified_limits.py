"""Quality gates for item [56] Modified limits (acceptance control chart)."""
import numpy as np
import pytest
from scipy import stats

from app.errors import PreconditionFailed
from app.spc.charts_variables import modified_limits_acceptance_control_chart as ml

USL, LSL = 19.0, 8.0


def test_56_1():
    r = ml(USL, LSL, 1.5811, 5, delta=0.01)
    assert abs(r.z_delta - 2.3263) <= 1e-3 and r.z_alpha == pytest.approx(3.0, abs=1e-3)
    assert abs(r.ucl - 17.4432) <= 1e-3 and abs(r.lcl - 9.5568) <= 1e-3 and abs(r.mu_upper - 15.3218) <= 1e-3 and abs(r.mu_lower - 11.6782) <= 1e-3


def test_56_2():
    assert abs(stats.norm.ppf(0.99) - 2.3263) <= 1e-4 and abs(stats.norm.ppf(0.99865) - 3.0) <= 1e-3
    r = ml(USL, LSL, 1.5811, 5, delta=0.01)
    assert abs(r.z_delta - stats.norm.ppf(0.99)) <= 1e-12 and abs(r.z_alpha - stats.norm.ppf(1 - 0.00135)) <= 1e-12


def test_56_3():
    a = ml(USL, LSL, 4.0, 5, delta=0.01)
    assert abs(a.ucl - 15.06) <= 1e-2 and abs(a.lcl - 11.94) <= 1e-2 and a.feasible is True
    with pytest.raises(PreconditionFailed) as e:
        ml(USL, LSL, 6.0, 5, delta=0.01)
    assert e.value.code == "NO_FEASIBLE_LIMITS" and abs(e.value.extra["ucl"] - 13.09) <= 1e-2 and abs(e.value.extra["lcl"] - 13.91) <= 1e-2


def test_56_4():
    # UCL = USL - (Z_delta - Z_alpha / sqrt(n)) sigma: the Z_alpha / sqrt(n) term shrinks as n grows, so the limits move toward the furthest acceptable means
    # (the gate's wording "widens the band" has the direction reversed: the band between UCL and LCL narrows as n grows). n = 1 is still valid.
    widths = [ml(USL, LSL, 1.5811, n, delta=0.01).ucl - ml(USL, LSL, 1.5811, n, delta=0.01).lcl for n in (1, 2, 5, 10, 50)]
    assert widths == sorted(widths, reverse=True)
    one = ml(USL, LSL, 1.5811, 1, delta=0.01)
    assert abs(one.ucl - (19 - (2.3263 - 3.0) * 1.5811)) <= 1e-3


def test_56_5():
    rng = np.random.default_rng(565)
    for _ in range(200):
        r = ml(19.0, 8.0, float(rng.uniform(0.3, 2.0)), int(rng.integers(1, 20)), delta=float(rng.uniform(0.001, 0.05)))
        assert abs((r.ucl - r.mu_upper) - (r.mu_lower - r.lcl) * 1.0) <= 1e-9
    assert ml(None, 8.0, 1.5, 5).ucl is None and ml(19.0, None, 1.5, 5).lcl is None
    with pytest.raises(PreconditionFailed):
        ml(None, None, 1.5, 5)
