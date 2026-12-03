"""Quality gates for item [177] Rule 3: 4 of 5 beyond 1 sigma."""
import numpy as np
from scipy import stats

from app.spc import rules

R3 = [{"rule_code": "R3_4OF5_1S", "enabled": True, "params": {}}]


def _ev(z):
    return [(g["point_index"], g["side"]) for g in rules.evaluate(z, 0.0, 1.0, rules.CUSTOM, custom_rules=R3)]


def test_177_1():
    assert _ev([1.2, 1.5, 0.3, 1.1, 1.8]) == [(4, "UPPER")]
    assert _ev([1.2, 1.5, 0.3, 1.1, -1.8]) == []
    assert _ev([0.2, -1.2, -1.5, -1.1, -1.8]) == [(4, "LOWER")]


def test_177_2():
    assert _ev([1.2, 1.5, 1.1, 1.8, 0.2]) == [(3, "UPPER")]                    # the fourth beyond-1-sigma point completes it
    assert (4, "UPPER") not in _ev([1.2, 1.5, 1.1, 1.8, 0.2])                   # a non-exceeding point after the pattern does not signal


def test_177_3():
    z = np.random.default_rng(1773).standard_normal(1_000_000)
    p = float(stats.norm.sf(1.0))
    per_window = 2 * (5 * p ** 4 * (1 - p) + p ** 5)
    assert abs(per_window - 0.00553) <= 5e-5
    up, lo = z > 1.0, z < -1.0
    win = lambda f: sum(f[i:len(f) - 4 + i].astype(int) for i in range(5))
    measured = np.mean((win(up) >= 4) | (win(lo) >= 4))
    assert 0.0045 <= measured <= 0.0065


def test_177_4():
    assert _ev([1.0, 1.0, 1.0, 1.0, 1.0]) == []                                # exactly 1.00 is not counted
    assert _ev([1.0, 1.2, 1.3, 1.4, 1.5]) == [(4, "UPPER")]                    # exactly four counted points are enough only when the 1.00 one is the fifth


def test_177_5():
    for z in ([1.2, 1.5, 0.3, 1.1, 1.8], [0.2, -1.2, -1.5, -1.1, -1.8], [1.2, 1.5, 0.3, 1.1, -1.8]):
        up = _ev(z)
        lo = _ev([-v for v in z])
        assert [(i, "LOWER" if s == "UPPER" else "UPPER") for i, s in up] == lo
