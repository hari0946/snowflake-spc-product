"""Quality gates for item [181] Rule 7: 14 in a row alternating."""
import math

import numpy as np

from app.spc import rules

R7 = [{"rule_code": "R7_ALTERNATING_14", "enabled": True, "params": {}}]


def _ev(x):
    return [g["point_index"] for g in rules.evaluate(x, 0.0, 1.0, rules.CUSTOM, custom_rules=R7)]


def test_181_1():
    s = [1, 2] * 7
    assert _ev(s) == [13] and _ev(s[:13]) == []
    t = list(s)
    t[7] = t[6]                                                             # the 7th and 8th equal: the zig-zag is broken
    assert _ev(t) == []


def test_181_2():
    s = np.array([1, 2] * 7, float)
    d = np.sign(np.diff(s))
    assert len(d) == 13 and int(np.sum(d[1:] != d[:-1])) == 12


def test_181_3():
    assert _ev([2, 1] * 7) == [13]


def test_181_4():
    # P(14 consecutive independent continuous points alternate) = 2 A_14 / 14!, A_14 the Euler zig-zag number 199360981
    expected = 2 * 199360981 / math.factorial(14)
    assert abs(expected - 0.004574) <= 1e-6
    x = np.random.default_rng(1814).standard_normal(2_000_000)
    rate = len(_ev(x)) / len(x)
    assert abs(rate - expected) / expected < 0.15


def test_181_5():
    s = np.array([1, 2] * 7, float)
    assert _ev(s * 1000 - 5) == _ev(s) == _ev(-s) == [13]
