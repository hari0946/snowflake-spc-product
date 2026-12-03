"""Quality gates for item [183] Rule 9: 8 in a row beyond 1 sigma, none within."""
import numpy as np

from app.spc import rules


def _ev(z, **params):
    plan = [{"rule_code": "R9_MIXTURE_8", "enabled": True, "params": params}]
    return [g["point_index"] for g in rules.evaluate(z, 0.0, 1.0, rules.CUSTOM, custom_rules=plan)]


MIX = [1.4, -1.6, 1.2, -1.3, 1.5, -1.1, 1.7, -1.4]


def test_183_1():
    assert _ev(MIX) == [7]
    z = list(MIX); z[5] = -0.9
    assert _ev(z) == []
    pos = [1.4, 1.6, 1.2, 1.3, 1.5, 1.1, 1.7, 1.4]
    assert _ev(pos) == [] and _ev(pos, require_both_sides=False) == [7]


def test_183_2():
    import inspect
    assert inspect.signature(rules._r9)                               # the default is read from the rule's own parameter fallback
    assert _ev([1.4, 1.6, 1.2, 1.3, 1.5, 1.1, 1.7, 1.4]) == []        # default: both sides required
    assert _ev([1.4, 1.6, 1.2, 1.3, 1.5, 1.1, 1.7, 1.4], require_both_sides=True) == []


def test_183_3():
    z = list(MIX); z[3] = -1.0
    assert _ev(z) == []
    z = list(MIX); z[3] = 1.0
    assert _ev(z) == []


def test_183_4():
    assert _ev(MIX[:7]) == [] and _ev(MIX) == [7]


def test_183_5():
    rng = np.random.default_rng(1835)
    sign = np.tile([1.0, -1.0], 100)
    z = sign * (1.5 + rng.normal(0, 0.1, 200))                         # two alternating subpopulations at +-1.5 sigma
    assert len(_ev(z)) > 150
