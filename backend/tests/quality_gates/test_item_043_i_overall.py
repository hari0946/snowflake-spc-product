"""Quality gates for item [43] I chart with overall limits."""
import numpy as np
import pandas as pd

from app.spc.charts_variables import i_chart_with_overall_limits as ov, trend_regression_chart
from app.spc.series import SeriesLimit, signal_records
from app.spc.subgroups import fixed_limits_phase_ii

R = [12, 15, 11, 14, 13, 16, 12, 14, 15, 13]


def test_43_1():
    r = ov(R)
    assert abs(r.cl - 13.5) <= 1e-4 and abs(r.sigma - 1.5811) <= 1e-4
    assert abs(r.ucl - 18.2434) <= 1e-4 and abs(r.lcl - 8.7566) <= 1e-4
    assert fixed_limits_phase_ii([18.25, 18.24], r.ucl, r.lcl) == ["high", None]


def test_43_2():
    r = ov(R)
    assert abs((r.ucl - r.lcl) - 9.4868) <= 1e-3                      # 6 s; the gate's 4.74 is the half width
    assert abs((r.ucl - r.cl) - 4.7434) <= 1e-3
    assert abs(r.ratio_overall_to_mr - 0.70) <= 0.005 and r.suggest_i_mr is True       # ratio < 1.2 -> the 'use I-MR' hint
    stable = np.random.default_rng(432).normal(10, 1, 200)
    s = ov(stable)
    assert abs(s.ratio_overall_to_mr - 1.0) < 0.2 and s.suggest_i_mr is True


def test_43_3():
    r = ov((10, 12))
    assert abs(r.sigma - 1.4142) <= 1e-4 and abs(r.sigma - np.sqrt(2)) <= 1e-12


def test_43_4():
    y = np.linspace(10, 12, 30) + np.random.default_rng(434).normal(0, 0.05, 30)
    r = ov(y)
    assert all(s is None for s in fixed_limits_phase_ii(y, r.ucl, r.lcl))     # a steady trend never leaves the overall limits
    t = trend_regression_chart(np.arange(1, 31), y)
    assert t.slope_significant is True


def test_43_5():
    t = pd.Series(pd.date_range("2026-01-01", periods=20, freq="h"))
    x = np.array([10.0] * 9 + [10.5] * 11)                              # a run: a pattern rule would flag it
    lim = SeriesLimit(1, 10.0, 13.0, 7.0, 1.0, "overall", False, None, None)
    recs = signal_records(np.arange(20), t, x, [lim], "CUSTOM", custom_rules=[{"rule_code": "beyond_limit", "enabled": True, "params": {}}])
    assert recs == []
