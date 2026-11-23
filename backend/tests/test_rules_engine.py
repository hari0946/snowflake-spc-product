"""Rule-engine framework tests (no rule functions exist yet; dummy rules are registered per test)."""
import numpy as np
import pytest

from app.errors import InvalidInput
from app.spc import rules
from tests.helpers import assert_close


@pytest.fixture
def clean_registry(monkeypatch):
    monkeypatch.setattr(rules, "RULES", {})
    monkeypatch.setattr(rules, "RULE_SETS", {"WE": (), "NELSON": (), "AIAG": (), "WESTGARD": ()})
    return rules


def test_registry_starts_empty_and_sets_are_known():
    assert rules.RULES == {} or all(callable(f) for f in rules.RULES.values())
    assert rules.RULE_SET_NAMES == ("WE", "NELSON", "AIAG", "WESTGARD", "CUSTOM")
    for codes in rules.RULE_SETS.values():
        assert all(c in rules.RULES for c in codes), "a rule set names an unregistered rule"


def test_symmetric_zones_from_sigma():
    ctx = rules.build_context([10, 11, 9], cl=10, sigma=2)
    assert ctx.z.tolist() == [0.0, 0.5, -0.5]
    assert ctx.zone_upper[:, 0].tolist() == [12, 14, 16] and ctx.zone_lower[:, 0].tolist() == [8, 6, 4]
    assert ctx.ucl.tolist() == [16, 16, 16] and ctx.lcl.tolist() == [4, 4, 4]


def test_asymmetric_zones_use_each_side_separately():
    ctx = rules.build_context([10, 10], cl=10, sigma=2, ucl=16, lcl=7)
    assert ctx.zone_upper[:, 0].tolist() == [12, 14, 16]
    assert ctx.zone_lower[:, 0].tolist() == [9, 8, 7]


def test_per_point_limits():
    ctx = rules.build_context([10, 10, 10], cl=10, sigma=1, ucl=[13, 16, 19], lcl=[7, 4, 1])
    assert_close(ctx.zone_upper[0, 2], 13.0)
    assert_close(ctx.zone_upper[2, 1], 16.0)
    assert_close(ctx.zone_lower[1, 2], 4.0)


@pytest.mark.parametrize("kw", [
    dict(points=[1.0, np.nan], cl=0, sigma=1), dict(points=[1.0], cl=0, sigma=0),
    dict(points=[1.0], cl=0, sigma=float("inf")), dict(points=[1.0], cl=0, sigma=1, ucl=3),
    dict(points=[1.0], cl=0, sigma=1, ucl=-1, lcl=-3), dict(points=[1.0, 2.0], cl=0, sigma=1, ucl=[3], lcl=-3),
    dict(points=[[1.0]], cl=0, sigma=1),
])
def test_invalid_inputs(kw):
    with pytest.raises(ValueError):
        rules.build_context(**kw)


def test_evaluate_runs_set_in_order_and_sorts(clean_registry):
    r = clean_registry

    @r.register("A")
    def a(ctx, params=None):
        return [r.make_signal(2, "A", "UPPER", "high", [0, 1])]

    @r.register("B")
    def b(ctx, params=None):
        return [r.make_signal(1, "B", None, "low", [])]

    r.RULE_SETS["WE"] = ("A", "B")
    out = r.evaluate([0, 0, 0], cl=0, sigma=1, rule_set="WE")
    assert [s["rule_code"] for s in out] == ["B", "A"]
    assert out[1] == {"point_index": 2, "rule_code": "A", "side": "UPPER", "severity": "high",
                      "pattern_indices": [0, 1, 2]}


def test_custom_uses_enabled_rules_and_params(clean_registry):
    r = clean_registry
    seen = {}

    @r.register("A")
    def a(ctx, params=None):
        seen["params"] = params
        return []

    r.evaluate([0.0], 0, 1, "CUSTOM", custom_rules=[
        {"rule_code": "A", "enabled": True, "params": {"k": 3}}, {"rule_code": "ZZ", "enabled": False}])
    assert seen["params"] == {"k": 3}
    with pytest.raises(InvalidInput):
        r.evaluate([0.0], 0, 1, "CUSTOM", custom_rules=[{"rule_code": "ZZ", "enabled": True}])


def test_unknown_rule_set_and_empty_points(clean_registry):
    with pytest.raises(InvalidInput):
        clean_registry.evaluate([0.0], 0, 1, "BOGUS")
    assert clean_registry.evaluate([], 0, 1, "WE") == []


def test_bad_signals_are_rejected(clean_registry):
    r = clean_registry

    @r.register("A")
    def a(ctx, params=None):
        return [{"point_index": 9, "rule_code": "A", "side": "UPPER", "severity": "high", "pattern_indices": [9]}]

    r.RULE_SETS["WE"] = ("A",)
    with pytest.raises(ValueError):
        r.evaluate([0.0, 0.0], 0, 1, "WE")
    with pytest.raises(ValueError):
        r.make_signal(0, "A", "LEFT", "high", [])
    with pytest.raises(ValueError):
        r.make_signal(0, "A", None, "", [])
    with pytest.raises(ValueError):
        r.make_signal(0, "A", None, "ALARM", [])


def test_duplicate_registration_rejected(clean_registry):
    clean_registry.register("A")(lambda ctx, params=None: [])
    with pytest.raises(ValueError):
        clean_registry.register("A")(lambda ctx, params=None: [])


def test_westgard_chart_type_check_only_when_configured(clean_registry, monkeypatch):
    r = clean_registry
    assert r.LEVEY_JENNINGS_CHART_TYPE == "LEVEY_JENNINGS"
    monkeypatch.setattr(r, "LEVEY_JENNINGS_CHART_TYPE", "LJ")
    r.evaluate([0.0], 0, 1, "WESTGARD", chart_type="LJ")
    with pytest.raises(InvalidInput):
        r.evaluate([0.0], 0, 1, "WESTGARD", chart_type="XBAR_R")
