"""Quality gates for item [38] X-bar chart with between-subgroup limits."""
import numpy as np
import pytest

from app.errors import InsufficientData
from app.spc.charts_variables import x_bar_chart_with_between_subgroup_limits as between

SG = [(12, 15, 11, 14, 13), (16, 12, 14, 15, 13), (11, 13, 12, 14, 10), (15, 14, 16, 13, 17)]
XB = [float(np.mean(g)) for g in SG]
S = [float(np.std(g, ddof=1)) for g in SG]
N = [5] * 4


def test_38_1():
    o = between(XB, S, N, "overall_of_means")
    assert abs(o.sigma_overall - 1.2910) <= 1e-3 and abs(o.lcl - 9.6270) <= 1e-3 and abs(o.ucl - 17.3730) <= 1e-3
    m = between(XB, S, N, "mr_of_means")
    assert abs(np.mean(np.abs(np.diff(XB))) - 2) <= 1e-12
    assert abs(m.sigma - 1.7725) <= 1e-3 and abs(m.lcl - 8.1826) <= 1e-3 and abs(m.ucl - 18.8174) <= 1e-3


def test_38_2():
    assert between(XB, S, N).sigma_method == "mr_of_means"
    assert between(XB, S, N, "overall_of_means").sigma_method == "overall_of_means"
    assert abs(between(XB, S, N, "overall_of_means").lcl - 9.6270) <= 1e-3


def test_38_3():
    r = between(XB, S, N, r=[4.0] * 4)
    assert abs(r.ratio_between_to_within - 1.7725 / 0.7691) <= 5e-3 and abs(r.ratio_between_to_within - 2.30) <= 0.01
    assert r.standard_limits_adequate is False
    rng = np.random.default_rng(383)
    groups = rng.normal(0, 1, (30, 5))
    low = between(groups.mean(1), groups.std(1, ddof=1), [5] * 30, r=np.ptp(groups, axis=1))
    assert low.ratio_between_to_within < 1.2 and low.standard_limits_adequate is True


def test_38_4():
    n = 20
    xb = np.linspace(10, 20, n)                      # steadily rising means
    r = between(xb, [1.0] * n, [5] * n)
    assert (r.sigma_overall - r.sigma_mr) / r.sigma_mr > 0.20 and r.methods_differ is True


def test_38_5():
    with pytest.raises(InsufficientData):
        between([13.0, 14.0], [1.5, 1.6], [5, 5])
