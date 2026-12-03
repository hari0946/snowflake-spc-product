"""Quality gates for item [49] Trend (regression) chart."""
import numpy as np
import pandas as pd
from scipy import stats

from app.spc.charts_variables import parts_since_reset, projected_spec_crossing, trend_regression_chart as trend

Y = [5, 5.1, 5.3, 5.4, 5.6, 5.7, 5.9, 6, 6.1, 6.3]
T = np.arange(1, 11)


def test_49_1():
    r = trend(T, Y)
    assert abs(r.slope - 0.1442) <= 1e-4 and abs(r.intercept - 4.8467) <= 1e-4 and abs(r.sse - 0.007515) <= 1e-4 * 1
    assert abs(r.s_e - 0.0306) <= 1e-4 and abs(3 * r.s_e - 0.0919) <= 1e-4
    assert abs(max(abs(e) for e in r.residuals) - 0.0448) <= 1e-4
    assert abs(r.intercept + r.slope * 11 - 6.4333) <= 1e-4


def test_49_2():
    r = trend(T, Y)
    p = np.polyfit(T, Y, 1)
    l = stats.linregress(T, Y)
    assert abs(r.slope - p[0]) <= 1e-9 and abs(r.intercept - p[1]) <= 1e-9
    assert abs(r.slope - l.slope) <= 1e-9 and abs(r.intercept - l.intercept) <= 1e-9


def test_49_3():
    r = trend(T, Y)
    assert abs(sum(r.residuals)) <= 1e-9
    import pytest
    from app.errors import ZeroVariance
    with pytest.raises(ZeroVariance):                              # a perfect line has s_e = 0: no limits can be set
        trend(T, 2 + 3 * T)


def test_49_4():
    times = pd.date_range("2026-01-01", periods=10, freq="h")
    idx = parts_since_reset(times, [times[4]])
    assert idx == [1, 2, 3, 4, 1, 2, 3, 4, 5, 6]
    a, b = trend(np.array(idx[:4]), [1.0, 2.1, 2.9, 4.0]), trend(np.array(idx[4:]), [10.0, 10.5, 11.1, 11.4, 12.0, 12.4])
    assert a.intercept != b.intercept                              # each segment is fitted on its own


def test_49_5():
    r = trend(T, Y)
    t, side = projected_spec_crossing(r.intercept, r.slope, None, 7.0)
    assert t == int(np.ceil((7.0 - r.intercept) / r.slope))
    assert r.intercept + r.slope * t >= 7.0 > r.intercept + r.slope * (t - 1)
