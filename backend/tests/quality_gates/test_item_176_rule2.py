"""Quality gates for item [176] Rule 2: 2 of 3 beyond 2 sigma."""
import numpy as np
from scipy import stats
import pandas as pd

from app.spc import rules
from app.spc.series import SeriesLimit, signal_records

R2 = [{"rule_code": "R2_2OF3_2S", "enabled": True, "params": {}}]


def _ev(z):
    return [(g["point_index"], g["side"]) for g in rules.evaluate(z, 0.0, 1.0, rules.CUSTOM, custom_rules=R2)]


def test_176_1():
    assert _ev([2.3, 0.4, 2.6]) == [(2, "UPPER")]
    assert _ev([2.3, 0.4, -2.6]) == []
    assert _ev([2.3, 2.6, 0.4]) == [(1, "UPPER")]
    assert _ev([2.0, 2.0, 2.0]) == []


def test_176_2():
    for z in ([2.3, 0.4, 2.6], [2.3, 2.6, 0.4], [2.0, 2.0, 2.0], [2.3, 0.4, -2.6]):
        up = _ev(z)
        lo = _ev([-v for v in z])
        assert [(i, "LOWER" if s == "UPPER" else "UPPER") for i, s in up] == lo


def test_176_3():
    got = _ev([2.3, 2.6, 0.4])
    assert (2, "UPPER") not in got and got == [(1, "UPPER")]


def test_176_4():
    z = np.random.default_rng(1764).standard_normal(1_000_000)
    up, lo = z > 2.0, z < -2.0
    w = lambda f: f[:-2].astype(int) + f[1:-1] + f[2:]
    per_window = np.mean((w(up) >= 2) | (w(lo) >= 2))                       # a window of 3 holding at least 2 points beyond 2 sigma on one side
    assert 0.0025 <= per_window <= 0.0037
    p = float(stats.norm.sf(2.0))
    theory = 2 * (3 * p ** 2 * (1 - p) + p ** 3)
    assert abs(theory - 0.00306) <= 2e-5
    n_sig = len(rules.evaluate(z, 0.0, 1.0, rules.CUSTOM, custom_rules=R2))   # the rule signals once, at the completing point
    assert abs(n_sig / len(z) - 2 * p * (1 - (1 - p) ** 2)) <= 3e-4


def test_176_5():
    t = pd.Series(pd.date_range("2026-01-01", periods=4, freq="h"))
    l1 = SeriesLimit(1, 0.0, 3.0, -3.0, 1.0, "mr", False, t[0], t[2])
    l2 = SeriesLimit(2, 0.0, 3.0, -3.0, 1.0, "mr", False, t[2], None)
    x = np.array([0.0, 2.5, 2.6, 0.0])                    # points 1 and 2 would form a 2-of-3 pair, but they sit in different limit versions
    rec = signal_records(np.arange(4), t, x, [l1, l2], rules.CUSTOM, custom_rules=R2)
    assert rec == []
    both = SeriesLimit(3, 0.0, 3.0, -3.0, 1.0, "mr", False, None, None)
    assert len(signal_records(np.arange(4), t, x, [both], rules.CUSTOM, custom_rules=R2)) == 1
