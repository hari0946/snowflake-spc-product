"""Quality gates for item [184] Rule: 7 in a row on one side (AIAG)."""
import numpy as np
import pandas as pd

from app.spc import rules
from app.spc.series import SeriesLimit, signal_records

A7 = [{"rule_code": "AIAG_RUN_7", "enabled": True, "params": {}}]
CL = 13.5


def _ev(x, cl=CL):
    return [(g["point_index"], g["side"]) for g in rules.evaluate(x, cl, 1.0, rules.CUSTOM, custom_rules=A7)]


def test_184_1():
    assert _ev([14, 15, 14, 16, 15, 14, 17]) == [(6, "UPPER")]
    assert _ev([14, 15, 14, 16, 15, 14]) == []
    assert _ev([14, 15, 14, 13.5, 15, 14, 17]) == []


def test_184_2():
    z = np.random.default_rng(1842).standard_normal(3_000_000)
    n = len(z)
    both = lambda s: np.logical_and.reduce([s[k:n - 6 + k] for k in range(7)])
    rate = np.mean(both(z > 0) | both(z < 0))
    assert abs(rate - 2 * 0.5 ** 7) / (2 * 0.5 ** 7) < 0.10 and abs(2 * 0.5 ** 7 - 0.015625) <= 1e-12


def test_184_3():
    x = [14, 15, 14, 16, 15, 14, 17]
    assert _ev([2 * CL - v for v in x]) == [(6, "LOWER")]


def test_184_4():
    t = pd.Series(pd.date_range("2026-01-01", periods=12, freq="h"))
    lim = SeriesLimit(1, CL, 20.0, 7.0, 2.2, "mr", False, None, None)
    x = np.array([13.0] * 5 + [14.0] * 7)
    full = signal_records(np.arange(12), t, x, [lim], rules.CUSTOM, custom_rules=A7)
    assert [r["point_id"] for r in full] == [11]                       # judged against the frozen CL, not the mean of the plotted points


def test_184_5():
    assert abs(rules.rule_arl("AIAG_RUN_7") - 64.0) <= 1e-9 and abs(1 / 0.015625 - 64) <= 1e-12
    assert abs(rules.rule_arl("beyond_limit") - 370.4) <= 0.1 and rules.rule_arl("CUSUM_SIGNAL") is None
