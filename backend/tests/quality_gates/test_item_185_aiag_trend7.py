"""Quality gates for item [185] Rule: 7 in a row rising or falling (AIAG)."""
from app.spc import rules


def _ev(x, **params):
    plan = [{"rule_code": "AIAG_TREND_7", "enabled": True, "params": params}]
    return [(g["point_index"], g["side"]) for g in rules.evaluate(x, 13.5, 1.0, rules.CUSTOM, custom_rules=plan)]


UP = [12.1, 12.6, 13.0, 13.5, 14.2, 14.8, 15.5]


def test_185_1():
    assert _ev(UP) == [(6, "UPPER")] and _ev(UP[:6]) == []
    eq = [12.1, 12.6, 13.0, 13.0, 14.2, 14.8, 15.5]
    assert _ev(eq) == [] and _ev(eq, allow_equal=True) == [(6, "UPPER")]


def test_185_2():
    assert _ev([1, 2, 3, 4, 5, 6, 7]) == [(6, "UPPER")] and _ev([1, 2, 3, 4, 5, 6, 6]) == [] and _ev([1, 2, 3, 4, 5, 6]) == []     # six strict steps


def test_185_3():
    assert _ev([-v for v in UP]) == [(6, "LOWER")]


def test_185_4():
    eq = [12.1, 12.6, 13.0, 13.0, 14.2, 14.8, 15.5]
    assert _ev(eq) == _ev(eq, allow_equal=False) == []                       # the default is false


def test_185_5():
    assert rules.rule_edition("AIAG_TREND_7") == rules.rule_edition("AIAG_RUN_7") == rules.DEFAULT_AIAG_EDITION
    assert rules.rule_edition("AIAG_TREND_7", "AIAG SPC Reference Manual, 3rd edition") == "AIAG SPC Reference Manual, 3rd edition"
    assert rules.rule_edition("R4_RUN_8") is None
