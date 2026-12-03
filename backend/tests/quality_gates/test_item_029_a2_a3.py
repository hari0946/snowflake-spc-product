"""Quality gates for item [29] A2 and A3."""
import numpy as np

from app.spc import constants
from app.spc.subgroups import a2_and_a3


def test_29_1():
    assert abs(a2_and_a3(5)[0] - 0.5768) <= 1e-4 and abs(3 / (2.3259 * 2.2361) - 0.5768) <= 1e-4
    assert abs(a2_and_a3(5)[1] - 1.4273) <= 1e-4 and abs(a2_and_a3(2)[0] - 1.88) <= 1e-4
    assert abs(a2_and_a3(2)[1] - 2.6587) <= 1e-4 and abs(a2_and_a3(10)[1] - 0.9754) <= 1e-4


def test_29_2():
    for n in range(2, 26):
        a2, a3 = a2_and_a3(n)
        assert abs(a2 - 3 / (constants.d2(n) * np.sqrt(n))) <= 1e-12
        assert abs(a3 - 3 / (constants.c4(n) * np.sqrt(n))) <= 1e-12


def test_29_3():
    for n, want in zip(range(2, 11), (1.880, 1.023, 0.729, 0.577, 0.483, 0.419, 0.373, 0.337, 0.308)):
        assert round(a2_and_a3(n)[0], 3) == want


def test_29_4():
    for n in range(2, 26):
        a2_3, a3_3 = a2_and_a3(n)
        a2_2, a3_2 = a2_and_a3(n, 2.0)
        assert abs(a2_2 - 2 / 3 * a2_3) <= 1e-12 and abs(a3_2 - 2 / 3 * a3_3) <= 1e-12


def test_29_5():
    for n in range(2, 26):
        a2, a3 = a2_and_a3(n)
        assert abs(a2 * constants.d2(n) - 3 / np.sqrt(n)) <= 1e-12 and abs(a3 * constants.c4(n) - 3 / np.sqrt(n)) <= 1e-12
