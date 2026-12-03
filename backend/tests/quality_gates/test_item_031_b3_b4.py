"""Quality gates for item [31] B3 and B4."""
import math

import mpmath

from app.spc import constants
from app.spc.subgroups import b3_and_b4


def test_31_1():
    c4 = constants.c4(5)
    assert abs(c4 - 0.94) <= 1e-4 and abs(math.sqrt(1 - c4 ** 2) - 0.3412) <= 1e-4
    b3, b4, clamped = b3_and_b4(5)
    assert b3 == 0.0 and clamped and abs(constants.b3_b4_exact(5)[2] - (-0.0890)) <= 1e-4 and abs(b4 - 2.0890) <= 1e-4
    b3, b4, _ = b3_and_b4(10)
    assert abs(b3 - 0.2837) <= 1e-4 and abs(b4 - 1.7163) <= 1e-4


def test_31_2():
    for n in range(2, 6):
        assert b3_and_b4(n)[0] == 0.0 and b3_and_b4(n)[2] is True
    assert abs(b3_and_b4(6)[0] - 0.030) <= 1e-3 and b3_and_b4(6)[2] is False


def test_31_3():
    for n, want in zip(range(2, 11), (3.267, 2.568, 2.266, 2.089, 1.970, 1.882, 1.815, 1.761, 1.716)):
        assert round(b3_and_b4(n)[1], 3) == want


def test_31_4():
    n = 5000
    mpmath.mp.dps = 60
    c4 = mpmath.sqrt(mpmath.mpf(2) / (n - 1)) * mpmath.gamma(mpmath.mpf(n) / 2) / mpmath.gamma(mpmath.mpf(n - 1) / 2)
    ref = mpmath.sqrt(1 - c4 ** 2) / c4
    b3, b4, un = constants.b3_b4_exact(n)
    got = (b4 - 1) / 3
    assert abs((got - ref) / ref) < 1e-8


def test_31_5():
    for n in range(2, 26):
        b3, b4, un = constants.b3_b4_exact(n)
        assert abs((b4 - 1) - (1 - un)) <= 1e-12
