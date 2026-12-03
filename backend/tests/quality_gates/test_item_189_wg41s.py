"""Quality gates for item [189] Rule: 4-1s (Westgard)."""
import numpy as np
from scipy import stats

from app.spc import rules

CT = rules.LEVEY_JENNINGS_CHART_TYPE


def _ev(x, params=None):
    plan = [{"rule_code": "WG_4_1S", "enabled": True, "params": params}]
    return [(g["point_index"], g["side"], g["severity"]) for g in rules.evaluate(x, 100.0, 2.0, rules.CUSTOM, chart_type=CT, custom_rules=plan)]


def test_189_1():
    assert _ev([103, 102.5, 103.4, 102.2]) == [(3, "UPPER", "high")]
    assert _ev([103, 102.5, 103.4, 102.0]) == []
    assert _ev([103, 102.5, 97, 102.2]) == []


def test_189_2():
    assert _ev([97, 97.5, 96.6, 97.8]) == [(3, "LOWER", "high")]


def test_189_3():
    assert _ev([103, 102.5, 103.4, 102.2], {"policy": "warning"}) == [(3, "UPPER", "medium")]
    assert _ev([103, 102.5, 103.4, 102.2], {"policy": "reject"}) == [(3, "UPPER", "high")]


def test_189_4():
    p = float(stats.norm.sf(1.0))
    theory = 2 * p ** 4
    assert abs(theory - 0.001267) <= 5e-6
    z = np.random.default_rng(1894).standard_normal(3_000_000)
    n = len(rules.evaluate(z, 0.0, 1.0, rules.CUSTOM, chart_type=CT, custom_rules=[{"rule_code": "WG_4_1S", "enabled": True, "params": None}]))
    assert abs(n / len(z) - theory) / theory < 0.1


def test_189_5():
    # the four consecutive results of one control level are judged in sequence; results of another level are a separate series
    level_a = [103, 102.5, 103.4, 102.2]
    level_b = [100.0, 100.5, 99.8, 100.2]
    both_separately = _ev(level_a) + _ev(level_b)
    interleaved = [v for pair in zip(level_a, level_b) for v in pair]
    assert both_separately == [(3, "UPPER", "high")] and _ev(interleaved) == []             # mixed levels in one series are not four in a row
