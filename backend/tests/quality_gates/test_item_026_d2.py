"""Quality gates for item [26] d2(n)."""
import numpy as np
from scipy import integrate, stats

from app.spc import constants

TAB = constants._TABLES


def test_26_1():
    assert abs(constants.d2(2) - 1.1283792) <= 1e-6 and abs(constants.d2(5) - 2.3259289) <= 1e-6
    assert abs(constants.d2(10) - 3.0775055) <= 1e-6 and abs(constants.d2(2) - 2 / np.sqrt(np.pi)) <= 1e-10


def test_26_2():
    for n in range(2, 26):
        f = lambda x: 1 - stats.norm.cdf(x) ** n - (1 - stats.norm.cdf(x)) ** n
        v, _ = integrate.quad(f, -10, 10, epsabs=1e-12, epsrel=1e-12)
        assert abs(v - constants.d2(n)) < 1e-6


def test_26_3():
    rng = np.random.default_rng(263)
    for n in (2, 3, 5, 8, 10):
        x = rng.standard_normal((200_000, n))
        assert abs(np.ptp(x, axis=1).mean() - constants.d2(n)) / constants.d2(n) < 0.005


def test_26_4():
    vals = [constants.d2(n) for n in range(2, 26)]
    assert all(a < b for a, b in zip(vals, vals[1:]))
    for n, pub in constants.PUBLISHED_D2.items():
        assert round(constants.d2(n), 4) == pub


def test_26_5():
    for name, t in TAB.items():
        for n, v in t.items():
            if v == 0.0:
                continue
            assert abs(v - round(v, 4)) > 0 or abs(v - round(v, 3)) > 0, (name, n, v)   # not a rounded 3-4 decimal copy
    assert abs(constants.d2(2) - 1.128) > 3e-4
