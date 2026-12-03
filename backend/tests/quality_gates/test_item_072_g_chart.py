"""Quality gates for item [72] G chart."""
import math

import numpy as np
from scipy import stats

from app.spc.charts_attribute import g_chart, g_chart_signals, g_limits


def test_72_1():
    ts = g_chart([20] * 5, "three_sigma", gbar=20.0)
    assert abs(ts.ucl - 81.4817) <= 1e-3 and ts.lcl == 0.0
    pr = g_chart([20] * 5, "probability", gbar=20.0)
    assert abs(pr.p_hat - 1 / 21) <= 1e-9 and pr.ucl == 135 and pr.lcl == 0
    assert abs(stats.geom(1 / 21).sf(82) - 0.0183) <= 1e-3 or abs((1 - 1 / 21) ** 82 - 0.0183) <= 1e-3
    assert g_chart([2000] * 5, "probability", gbar=2000.0).lcl == 2


def test_72_2():
    for gb in (20.0, 2000.0, 300.0):
        p = 1 / (gb + 1)
        ref = math.ceil(math.log(0.00135) / math.log(1 - p)) - 1
        assert g_chart([gb] * 3, "probability", gbar=gb).ucl == ref
        lcl_ref = math.ceil(math.log(1 - 0.00135) / math.log(1 - p)) - 1
        assert g_chart([gb] * 3, "probability", gbar=gb).lcl == max(0, lcl_ref)
    g = stats.geom(1 / 21, loc=-1)                                    # support 0, 1, 2, ...
    assert g.sf(135) <= 0.00135 < g.sf(134)


def test_72_3():
    pr = g_chart([20] * 5, "probability", gbar=20.0)
    ts = g_chart([20] * 5, "three_sigma", gbar=20.0)
    assert "high" in g_chart_signals([140], pr.ucl, pr.lcl, pr.p5)[0]
    assert "high" in g_chart_signals([100], ts.ucl, ts.lcl, ts.p5)[0] is False or "high" not in g_chart_signals([75], ts.ucl, ts.lcl, ts.p5)[0]
    assert "high" in g_chart_signals([82], ts.ucl, ts.lcl, ts.p5)[0] and "high" not in g_chart_signals([82], pr.ucl, pr.lcl, pr.p5)[0]


def test_72_4():
    assert g_chart([20] * 5, gbar=20.0).limit_form == "probability"
    assert g_chart([20] * 5, "three_sigma", gbar=20.0).limit_form == "three_sigma"


def test_72_5():
    rng = np.random.default_rng(725)
    r = g_chart([20] * 5, gbar=20.0)
    g = rng.geometric(1 / 21, 1_000_000) - 1
    rate = np.mean(g > r.ucl)
    assert 0.0008 <= rate <= 0.0020
