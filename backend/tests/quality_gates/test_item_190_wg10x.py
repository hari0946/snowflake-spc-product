"""Quality gates for item [190] Rule: 10-x (Westgard)."""
import numpy as np
import pandas as pd
import pytest

from app.spc import rules
from app.spc.series import SeriesLimit, signal_records

CT = rules.LEVEY_JENNINGS_CHART_TYPE
X10 = [100.4, 101.2, 100.1, 102.0, 100.9, 100.3, 101.5, 100.2, 100.8, 101.1]


def _ev(x, mean=100.0):
    return [(g["point_index"], g["side"]) for g in rules.evaluate(x, mean, 2.0, rules.CUSTOM, chart_type=CT, custom_rules=[{"rule_code": "WG_10_X", "enabled": True, "params": None}])]


def test_190_1():
    assert _ev(X10) == [(9, "UPPER")] and _ev(X10[:9]) == []
    assert _ev(X10[:9] + [100.0]) == []


def test_190_2():
    assert _ev([200 - v for v in X10]) == [(9, "LOWER")]


def test_190_3():
    z = np.random.default_rng(1903).standard_normal(3_000_000)
    n = len(z)
    both = lambda s: np.logical_and.reduce([s[k:n - 9 + k] for k in range(10)])
    rate = np.mean(both(z > 0) | both(z < 0))
    assert abs(rate - 2 * 0.5 ** 10) / (2 * 0.5 ** 10) < 0.15


def test_190_4():
    shop = [{"rule_code": "R4_RUN_8", "enabled": True, "params": {"length": 10}}]
    a = [(g["point_index"], g["side"]) for g in rules.evaluate(X10, 100.0, 2.0, rules.CUSTOM, custom_rules=shop)]
    assert a == _ev(X10)                                                   # same run detector, different entry point
    with pytest.raises(rules.RuleNotAllowed):
        rules.check_rules_for_chart(["WG_10_X"], "XBAR_R")                 # reachable only through the Levey-Jennings / Westgard set
    assert "WG_10_X" in rules.RULE_SETS["WESTGARD"] and "WG_10_X" not in rules.RULE_SETS["WE"]


def test_190_5():
    t = pd.Series(pd.date_range("2026-01-01", periods=14, freq="h"))
    lim = SeriesLimit(1, 100.0, 106.0, 94.0, 2.0, "s", False, None, None)
    x = np.array([99.0] * 4 + [101.0] * 10)
    rec = signal_records(np.arange(14), t, x, [lim], rules.CUSTOM, chart_type=CT, custom_rules=[{"rule_code": "WG_10_X", "enabled": True, "params": None}])
    assert [r["point_id"] for r in rec] == [13]                            # judged against the frozen mean 100, not the mean of the points shown
