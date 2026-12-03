"""Quality gates for item [188] Rule: R-4s (Westgard)."""
import numpy as np

from app.spc import rules

CT = rules.LEVEY_JENNINGS_CHART_TYPE


def _ev(x, code="WG_R_4S", params=None, mean=100.0, s=2.0):
    plan = [{"rule_code": code, "enabled": True, "params": params if params is not None or code != "WG_R_4S" else {"across_runs": True}}]
    return [(g["point_index"], g["rule_code"]) for g in rules.evaluate(x, mean, s, rules.CUSTOM, chart_type=CT, custom_rules=plan)]


def test_188_1():
    assert _ev([105.0, 95.0]) == [(1, "WG_R_4S")] and _ev([95.0, 105.0]) == [(1, "WG_R_4S")]
    assert _ev([107.0, 98.4]) == []                                        # z 3.5 and -0.8: range 8.6 but the second is not beyond -2 s; 1-3s fires instead
    assert _ev([107.0, 98.4], code="WG_1_3S") == [(0, "WG_1_3S")]
    assert _ev([104.0, 96.0]) == []                                        # exactly +-2 s


def test_188_2():
    for a, b in ((105.0, 95.0), (96.0, 104.6), (104.2, 95.8)):
        assert bool(_ev([a, b])) == bool(_ev([b, a]))


def test_188_3():
    assert _ev([105.0, 98.0]) == [] and _ev([108.5, 97.0]) == []           # a range above 4 s is not enough when one result is within 2 s


def test_188_4():
    ids = [1, 1, 2, 2]
    x = [100.0, 105.0, 95.0, 100.0]                                        # opposite 2 s results on either side of a run boundary
    within = rules.evaluate(x, 100.0, 2.0, rules.CUSTOM, chart_type=CT, custom_rules=[{"rule_code": "WG_R_4S", "enabled": True, "params": {"run_ids": ids}}])
    across = rules.evaluate(x, 100.0, 2.0, rules.CUSTOM, chart_type=CT, custom_rules=[{"rule_code": "WG_R_4S", "enabled": True, "params": {"run_ids": ids, "across_runs": True}}])
    assert within == [] and [g["point_index"] for g in across] == [2]      # across-run off unless asked for


def test_188_5():
    z = np.random.default_rng(1885).standard_normal(1_000_000)
    n = len(rules.evaluate(z, 0.0, 1.0, rules.CUSTOM, chart_type=CT, custom_rules=[{"rule_code": "WG_R_4S", "enabled": True, "params": {"across_runs": True}}]))
    assert abs(n / len(z) - 0.001035) / 0.001035 < 0.15
