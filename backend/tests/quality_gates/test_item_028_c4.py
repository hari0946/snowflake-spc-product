"""Quality gates for item [28] c4(n)."""
import math

import numpy as np
from scipy import special

from app.spc import constants


def test_28_1():
    assert abs(constants.c4(5) - 0.9399856) <= 1e-6 and abs(constants.c4(2) - math.sqrt(2 / math.pi)) <= 1e-6
    # the gate lists c4(10), c4(17), c4(25) to 4 decimals only, so the rounded published values are compared at 1e-4
    for n, v in ((10, 0.9727), (17, 0.9845), (25, 0.9896)):
        assert abs(constants.c4(n) - v) <= 1e-4


def test_28_2():
    for n in range(2, 151):
        ref = math.sqrt(2 / (n - 1)) * special.gamma(n / 2) / special.gamma((n - 1) / 2)
        assert abs(constants.c4_exact(n) - ref) < 1e-12
    assert 0.79 < constants.c4_exact(5000) < 1


def test_28_3():
    n = 5000
    assert abs(constants.c4_exact(n) - 4 * (n - 1) / (4 * n - 3)) <= 1e-6


def test_28_4():
    v = [constants.c4_exact(n) for n in range(2, 400)]
    assert all(0.79 < a < 1 for a in v) and all(a < b for a, b in zip(v, v[1:]))


def test_28_5():
    x = np.random.default_rng(285).standard_normal((200_000, 5))
    assert abs(x.std(axis=1, ddof=1).mean() - constants.c4(5)) / constants.c4(5) < 0.003
