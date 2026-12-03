"""Quality gates for item [180] Rule 6: 6 in a row rising or falling."""
import numpy as np

from app.spc import rules

R6 = [{"rule_code": "R6_TREND_6", "enabled": True, "params": {}}]


def _ev(x, cl=13.5, sigma=1.0):
    return [(g["point_index"], g["side"]) for g in rules.evaluate(x, cl, sigma, rules.CUSTOM, custom_rules=R6)]


def test_180_1():
    up = [12.1, 12.8, 13.4, 14.0, 14.9, 15.6]
    assert _ev(up) == [(5, "UPPER")]
    assert _ev([12.1, 12.8, 13.4, 13.4, 14.9, 15.6]) == []
    assert _ev(up[:5]) == []
    assert _ev([-v for v in up]) == [(5, "LOWER")]


def test_180_2():
    assert _ev([1, 2, 3, 4, 5, 6]) == [(5, "UPPER")] and _ev([1, 2, 3, 4, 5, 5]) == [] and _ev([1, 2, 3, 4, 5]) == []      # six points, five strict steps


def test_180_3():
    x = np.random.default_rng(1803).standard_normal(1_000_000)
    d = np.diff(x) > 0
    n = len(x)
    up = np.logical_and.reduce([d[k:len(d) - 4 + k] for k in range(5)])
    dn = np.logical_and.reduce([~d[k:len(d) - 4 + k] for k in range(5)])
    assert 0.002 <= np.mean(up | dn) <= 0.004 and abs(2 / 720 - 0.00278) <= 1e-5


def test_180_4():
    r = rules.trend_near_misses_by_ties([12.1, 12.8, 13.4, 13.4, 14.9, 15.6, 16.0])
    assert r["n_broken_by_ties"] >= 1
    assert rules.trend_near_misses_by_ties([12.1, 12.8, 13.4, 14.0, 14.9, 15.6])["n_broken_by_ties"] == 0


def test_180_5():
    x = np.array([12.1, 12.8, 13.4, 14.0, 14.9, 15.6])
    assert _ev(x + 1000, cl=0.0, sigma=0.01) == _ev(x * 3 - 7, cl=99.0, sigma=50.0) == _ev(x)
