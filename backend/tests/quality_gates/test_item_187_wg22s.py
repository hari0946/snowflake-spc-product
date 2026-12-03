"""Quality gates for item [187] Rule: 2-2s (Westgard)."""
import numpy as np

from app.spc import rules

CT = rules.LEVEY_JENNINGS_CHART_TYPE
PLAN = [{"rule_code": "WG_2_2S", "enabled": True, "params": None}]


def _ev(x, mean=100.0, s=2.0):
    return [(g["point_index"], g["side"]) for g in rules.evaluate(x, mean, s, rules.CUSTOM, chart_type=CT, custom_rules=PLAN)]


def test_187_1():
    assert _ev([104.5, 104.8]) == [(1, "UPPER")]
    assert _ev([104.5, 95.0]) == []
    assert _ev([104.5, 104.0]) == []                                       # exactly 2 s is not beyond 2 s (strict)


def test_187_2():
    run_a_last, run_b_first = 104.6, 104.9                                # the last result of one run and the first of the next, same control level
    assert _ev([100.0, run_a_last, run_b_first, 100.0]) == [(2, "UPPER")]


def test_187_3():
    assert _ev([95.5, 95.2]) == [(1, "LOWER")] and _ev([95.5, 96.0]) == []


def test_187_4():
    assert _ev([104.5, 103.0]) == [] and _ev([104.5, 100.0, 104.8]) == []


def test_187_5():
    z = np.random.default_rng(1875).standard_normal(2_000_000)
    n = len(rules.evaluate(z, 0.0, 1.0, rules.CUSTOM, chart_type=CT, custom_rules=PLAN))
    assert abs(n / len(z) - 0.001035) / 0.001035 < 0.1
