"""Quality gates for item [27] d3(n)."""
import numpy as np
from scipy import integrate, stats

from app.spc import constants


def test_27_1():
    assert abs(constants.d3(2) - 0.8525025) <= 1e-5 and abs(constants.d3(5) - 0.8640819) <= 1e-5
    for n, want in zip(range(2, 11), (0.8525, 0.8884, 0.8798, 0.8641, 0.8480, 0.8332, 0.8198, 0.8078, 0.7971)):
        assert round(constants.d3(n), 4) == want


def test_27_2():
    for n in (2, 5):
        Phi = stats.norm.cdf
        phi = stats.norm.pdf
        # E[W^2] = 2 * double integral over x < y of [1 - Phi(y)^n - (1-Phi(x))^n + (Phi(y)-Phi(x))^n] dx dy
        g = lambda y, x: 1 - Phi(y) ** n - (1 - Phi(x)) ** n + (Phi(y) - Phi(x)) ** n
        v, _ = integrate.dblquad(g, -8, 8, lambda x: x, lambda x: 8, epsabs=1e-10, epsrel=1e-10)
        ew2 = 2 * v
        assert abs(np.sqrt(ew2 - constants.d2(n) ** 2) - constants.d3(n)) < 1e-6


def test_27_3():
    x = np.random.default_rng(273).standard_normal((200_000, 5))
    assert abs(np.ptp(x, axis=1).std() - constants.d3(5)) / constants.d3(5) < 0.01


def test_27_4():
    assert abs((1 + 3 * constants.d3(5) / constants.d2(5)) - 2.1145) <= 1e-4 and abs(constants.D4(5) - 2.1145) <= 1e-4


def test_27_5():
    assert constants.published_table_mismatches() == []
