"""Quality gates for item [179] Rule 5: 9 in a row on one side."""
import numpy as np
import pandas as pd

from app.spc import rules
from app.spc.series import SeriesLimit, signal_records

R5 = [{"rule_code": "R5_RUN_9", "enabled": True, "params": {}}]
CL = 13.5


def _ev(x, cl=CL, sigma=1.0):
    return [(g["point_index"], g["side"]) for g in rules.evaluate(x, cl, sigma, rules.CUSTOM, custom_rules=R5)]


def test_179_1():
    assert _ev([13, 12, 13, 11, 12, 13, 12, 13, 12]) == [(8, "LOWER")]
    assert _ev([13, 12, 13, 11, 12, 13, 12, 13]) == []
    assert _ev([13, 12, 13, 11, 12, 13, 12, 13, 14]) == []


def test_179_2():
    z = np.random.default_rng(1792).standard_normal(3_000_000)
    n = len(z)
    both = lambda s: np.logical_and.reduce([s[k:n - 8 + k] for k in range(9)])
    rate = np.mean(both(z > 0) | both(z < 0))
    assert abs(rate - 2 * 0.5 ** 9) / (2 * 0.5 ** 9) < 0.10 and abs(2 * 0.5 ** 9 - 0.00390625) <= 1e-12


def test_179_3():
    x = [14, 15, 14, 16, 15, 14, 17, 14, 15]
    assert _ev(x) == [(8, "UPPER")]


def test_179_4():
    t = pd.Series(pd.date_range("2026-01-01", periods=14, freq="h"))
    lim = SeriesLimit(1, CL, 20.0, 7.0, 2.2, "mr", False, None, None)
    x = np.array([14.0] * 5 + [13.0] * 9)
    full = signal_records(np.arange(14), t, x, [lim], rules.CUSTOM, custom_rules=R5)
    win = signal_records(np.arange(5, 14), t[5:].reset_index(drop=True), x[5:], [lim], rules.CUSTOM, custom_rules=R5)
    assert [r["point_id"] for r in full] == [13] and [r["point_id"] for r in win] == [13]


def test_179_5():
    assert _ev([14] * 4 + [13.5] + [14] * 4) == []                         # the equal-to-CL point ends the run
    assert _ev([14] * 4 + [13.5] + [14] * 9) == [(13, "UPPER")]
