"""Quality gates for item [30] D3 and D4."""
import numpy as np

from app.spc import constants
from app.spc.rules import evaluate
from app.spc.subgroups import d3_and_d4


def test_30_1():
    d3, d4, clamped = d3_and_d4(5)
    assert d3 == 0.0 and abs(1 - 3 * constants.d3(5) / constants.d2(5) - (-0.1145)) <= 1e-4 and abs(d4 - 2.1145) <= 1e-4
    assert abs(d3_and_d4(2)[1] - 3.2665) <= 1e-4 and abs(d3_and_d4(7)[0] - 0.0757) <= 1e-4


def test_30_2():
    for n in range(2, 26):
        d3, _, clamped = d3_and_d4(n)
        assert (d3 == 0.0) == (n <= 6) and clamped == (d3 == 0.0)
        if n >= 7:
            assert d3 > 0


def test_30_3():
    for n, want in zip(range(2, 11), (3.267, 2.574, 2.282, 2.114, 2.004, 1.924, 1.864, 1.816, 1.777)):
        assert abs(d3_and_d4(n)[1] - want) <= 1e-3   # published tables truncate (D4(3) = 2.5746 is printed 2.574)


def test_30_4():
    for n in range(2, 26):
        k = 3 * constants.d3(n) / constants.d2(n)
        d3, d4, _ = d3_and_d4(n)
        assert abs(d4 - 1 - k) <= 1e-12 and abs(max(0.0, 1 - k) - d3) <= 1e-12


def test_30_5():
    rng = np.random.default_rng(305)
    n = 5
    rbar = 4.0
    d3, d4, _ = d3_and_d4(n)
    r = np.abs(rng.normal(4, 3, 200))
    sig = evaluate(r, rbar, rbar * constants.d3(n) / constants.d2(n), "CUSTOM", ucl=d4 * rbar, lcl=d3 * rbar,
                   custom_rules=[{"rule_code": "beyond_limit", "enabled": True, "params": {}}])
    assert not [s for s in sig if s["side"] == "LOWER"]
