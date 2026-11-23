import math

import numpy as np
import pytest
from fastapi.testclient import TestClient
from scipy import integrate
from scipy.special import ndtr

from app.main import app
from app.spc import constants
from app.spc.subgroups import d2_n, d3_n
from tests.helpers import assert_close

TOL = 1e-5  # the TEST line's absolute tolerance
PUBLISHED = {2: 0.8525, 3: 0.8884, 4: 0.8798, 5: 0.8641, 6: 0.8480, 7: 0.8332, 8: 0.8198, 9: 0.8078, 10: 0.7971}


def d3_by_the_older_definition(n: int) -> float:
    """An independent evaluation: E[R^2] = n(n-1) * integral over x<y of (y-x)^2 (Phi(y)-Phi(x))^(n-2) phi(x) phi(y)."""
    phi = lambda v: math.exp(-0.5 * v * v) / math.sqrt(2 * math.pi)  # noqa: E731
    f = lambda y, x: (y - x) ** 2 * (float(ndtr(y)) - float(ndtr(x))) ** (n - 2) * phi(x) * phi(y)  # noqa: E731
    v, _ = integrate.dblquad(f, -10, 10, lambda x: x, lambda x: 10, epsabs=1e-13, epsrel=1e-13)
    return math.sqrt(n * (n - 1) * v - d2_n(n) ** 2)


# ---- the TEST line ----

def test_d3_5():
    assert round(d3_n(5), 4) == 0.8641                      # the 4-decimal value of the TEST line
    assert_close(d3_n(5), 0.8640819, TOL)                   # tolerance 1e-5 against the full-precision value


def test_boundary_d3_2():
    assert round(d3_n(2), 4) == 0.8525
    assert_close(d3_n(2), 0.8525, TOL)
    assert_close(d3_n(2), 0.8525025, TOL)
    assert_close(d3_n(2), math.sqrt(2 - 4 / math.pi), 1e-10)       # closed form: W = |X1 - X2|, E[W^2] = 2, d2 = 2/sqrt(pi)


# ---- before a version is released ----

def test_published_table_to_4_decimals():
    for n, v in PUBLISHED.items():
        assert round(d3_n(n), 4) == v, n
        assert_close(d3_n(n), v, 5e-5)
    assert constants.PUBLISHED_D3 == PUBLISHED and constants.published_table_mismatches() == []


def test_the_release_check_detects_a_wrong_value(monkeypatch):
    broken = {k: dict(v) for k, v in constants._TABLES.items()}
    broken["d3"][5] = 0.8645
    monkeypatch.setattr(constants, "_TABLES", broken)
    assert constants.published_table_mismatches() == [("d3", 5, 0.8645, 0.8641)]


@pytest.mark.parametrize("n", range(2, 26))
def test_agrees_to_1e_10_with_an_independent_integral_of_the_older_definition(n):
    assert_close(d3_n(n), d3_by_the_older_definition(n), 1e-10)


def test_d3_is_the_standard_deviation_of_the_range_seeded_simulation():
    rng = np.random.default_rng(2026)
    for n in (3, 5, 8):
        ranges = np.ptp(rng.standard_normal((400_000, n)), axis=1)
        assert_close(float(ranges.std()), d3_n(n), 4e-3)
        assert_close(float(ranges.mean()), d2_n(n), 4e-3)


def test_values_are_full_precision_and_the_function_is_the_table():
    for n in (2, 5, 10, 25):
        assert d3_n(n) == constants.d3(n)
        assert d3_n(n) != round(d3_n(n), 4) and d3_n(n) != round(d3_n(n), 3)


def test_d3_is_positive_and_then_decreasing_from_n_3():
    vals = [d3_n(n) for n in range(2, 26)]
    assert all(v > 0 for v in vals) and vals[1] == max(vals)               # peaks at n = 3 (0.8884)
    assert vals[1:] == sorted(vals[1:], reverse=True)


@pytest.mark.parametrize("bad", [1, 0, -2, 26, 2.5, "5", None, True])
def test_n_outside_2_to_25_is_rejected(bad):
    with pytest.raises(ValueError):
        d3_n(bad)


# ---- served by the constants route ----

def test_route_serves_d3_and_rejects_bad_n():
    with TestClient(app) as c:
        for n, v in PUBLISHED.items():
            d = c.get(f"/api/v1/constants/{n}").json()["data"]
            assert round(d["d3"], 4) == v and d["d3"] == d3_n(n)
        assert_close(c.get("/api/v1/constants/5").json()["data"]["d3"], 0.8640819, TOL)
        assert c.get("/api/v1/constants/1").status_code == 400
        assert c.get("/api/v1/constants/26").status_code == 400
