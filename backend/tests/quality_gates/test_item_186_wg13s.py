"""Quality gates for item [186] Rule: 1-3s (Westgard)."""
import numpy as np
import pandas as pd
import pytest

from app.spc import rules
from app.spc.series import SeriesLimit, assemble_lj_series

CT = rules.LEVEY_JENNINGS_CHART_TYPE


def _ev(x, policy=None):
    plan = [{"rule_code": "WG_1_3S", "enabled": True, "params": {"policy": policy} if policy else None}]
    return [(g["point_index"], g["side"], g["severity"]) for g in rules.evaluate(x, 100.0, 2.0, rules.CUSTOM, 106.0, 94.0, chart_type=CT, custom_rules=plan)]


def test_186_1():
    assert _ev([107.0, 106.0, 93.9]) == [(0, "UPPER", "high"), (2, "LOWER", "high")]


def test_186_2():
    with pytest.raises(rules.RuleNotAllowed) as e:
        rules.check_rules_for_chart(["WG_1_3S"], "XBAR_R")
    assert e.value.code == "RULE_NOT_ALLOWED_FOR_CHART_TYPE"
    rules.check_rules_for_chart(["WG_1_3S"], CT)


def test_186_3():
    z = np.random.default_rng(1863).standard_normal(1_000_000)
    n = len(rules.evaluate(z, 0.0, 1.0, rules.CUSTOM, custom_rules=[{"rule_code": "WG_1_3S", "enabled": True, "params": None}], chart_type=CT))
    assert abs(n / len(z) - 0.0027) <= 0.0003


def test_186_4():
    t = pd.Series(pd.date_range("2026-01-01", periods=4, freq="D"))
    old = SeriesLimit(1, 100.0, 106.0, 94.0, 2.0, "s", False, t[0], t[2])
    new = SeriesLimit(2, 200.0, 206.0, 194.0, 2.0, "s", False, t[2], None)
    pts = assemble_lj_series(np.arange(4), t, np.array([100.0, 107.0, 200.0, 207.0]), [None] * 4, [old, new])
    assert [p["limit_id"] for p in pts] == [1, 1, 2, 2]
    assert pts[1]["signals"] and pts[3]["signals"] and not pts[2]["signals"]         # 200 is fine against the new lot, 107 only against the old one
    assert abs(pts[2]["z"]) <= 1e-12


def test_186_5():
    assert rules.rule_wording() == "reject" and rules.rule_wording({"policy": "warning"}) == "warning"
    assert _ev([107.0], policy="warning") == [(0, "UPPER", "medium")] and _ev([107.0]) == [(0, "UPPER", "high")]
