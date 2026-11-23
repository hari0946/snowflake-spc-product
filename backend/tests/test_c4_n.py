import math

import numpy as np
import pytest
from fastapi.testclient import TestClient
from scipy.special import gammaln

from app.main import app
from app.spc import constants
from app.spc.subgroups import c4_n
from tests.helpers import assert_close

TOL = 1e-6  # the TEST line's absolute tolerance
PUBLISHED = {2: 0.7979, 3: 0.8862, 4: 0.9213, 5: 0.9400, 10: 0.9727, 25: 0.9896}


# ---- the TEST line ----

def test_c4_5_step_by_step():
    assert_close(math.sqrt(2 / 4), 0.7071, 1e-4)
    assert_close(math.gamma(2.5), 1.3293, 1e-4)
    assert math.gamma(2) == 1.0
    assert_close(0.7071 * 1.3293, 0.9400, 1e-4)
    assert_close(c4_n(5), 0.9399856, TOL)


def test_boundaries_c4_2_and_c4_17():
    assert_close(c4_n(2), math.sqrt(2 / math.pi), 1e-12)
    assert round(c4_n(2), 4) == 0.7979
    assert_close(c4_n(17), 0.9845064, TOL)                     # the TEST line's 0.9845 is its 4-decimal display
    assert round(c4_n(17), 4) == 0.9845


# ---- the method ----

def test_published_values_to_4_decimals():
    for n, v in PUBLISHED.items():
        assert round(c4_n(n), 4) == v, n


@pytest.mark.parametrize("n", [2, 3, 7, 17, 25, 50, 340, 341, 1000])
def test_equals_the_log_gamma_formula_up_to_1000(n):
    expected = math.sqrt(2 / (n - 1)) * math.exp(gammaln(n / 2) - gammaln((n - 1) / 2))
    assert_close(c4_n(n), expected, 1e-12)


@pytest.mark.parametrize("n", [1001, 2000, 5000, 20_000, 100_000, 1_000_000])
def test_above_1000_the_series_agrees_with_log_gamma_within_its_error(n):
    lg = math.sqrt(2 / (n - 1)) * math.exp(gammaln(n / 2) - gammaln((n - 1) / 2))
    assert_close(c4_n(n), lg, 1e-9 + n * 1e-14)        # log-gamma error grows like n log n x 1e-16


@pytest.mark.parametrize("n", [10**7, 10**8, 10**9, 10**12, 10**15])
def test_huge_n_follows_the_large_n_approximation_and_stays_below_1(n):
    v = c4_n(n)
    assert v < 1.0 and 0.79 < v
    assert_close(v, 4 * (n - 1) / (4 * n - 3), 1e-12)
    assert_close(1 - v, 1 / (4 * (n - 1)), 1e-12 + 1e-3 / n ** 2 * 1e3)


def test_no_jump_at_the_switch_between_the_two_methods():
    a, b, c = c4_n(999), c4_n(1000), c4_n(1001)
    # c4 ~ 1 - 1/(4(n-1)): consecutive steps near n = 1000 are about 2.5e-7 and shrink slowly; no jump at the switch
    assert a < b < c
    assert 2.4e-7 < b - a < 2.6e-7 and 2.4e-7 < c - b < 2.6e-7 and abs((c - b) - (b - a)) < 1e-9


def test_large_n_does_not_overflow_while_direct_gamma_does():
    with pytest.raises(OverflowError):
        math.gamma(5000 / 2)                                    # the direct gamma overflows above n of about 340
    v = c4_n(5000)
    assert 0.99 < v < 1.0 and math.isfinite(v)
    assert_close(v, 4 * 4999 / (4 * 5000 - 3), 1e-7)            # large-n approximation 4(n - 1) / (4n - 3)


@pytest.mark.parametrize("n", [2, 5, 10, 25, 100, 1000, 1001, 5000, 10**6, 10**9, 10**15])
def test_result_is_in_the_open_interval(n):
    assert 0.79 < c4_n(n) < 1.0


def test_increasing_in_n_and_matches_the_table_for_2_to_25():
    vals = [c4_n(n) for n in range(2, 200)]
    assert vals == sorted(vals) and len(set(vals)) == len(vals)
    for n in range(2, 26):
        assert c4_n(n) == constants.c4(n)


def test_approximation_improves_with_n():
    errs = [abs(c4_n(n) - 4 * (n - 1) / (4 * n - 3)) for n in (10, 50, 500, 5000)]
    assert errs == sorted(errs, reverse=True) and errs[-1] < 1e-8


def test_unbiasedness_s_over_c4_by_simulation():
    rng = np.random.default_rng(1)
    for n in (3, 5, 10):
        s = rng.standard_normal((300_000, n)).std(axis=1, ddof=1)
        assert_close(float(s.mean()), c4_n(n), 3e-3)            # E[s] = c4(n) sigma for sigma = 1


@pytest.mark.parametrize("bad", [1, 0, -2, 2.5, "5", None, True, float("nan")])
def test_n_below_2_or_not_an_integer_is_rejected(bad):
    with pytest.raises(ValueError):
        c4_n(bad)


# ---- GET /api/v1/constants/c4?n= ----

def test_route_arbitrary_n():
    with TestClient(app) as c:
        r = c.get("/api/v1/constants/c4", params={"n": 17})
    assert r.status_code == 200, r.text
    d, m = r.json()["data"], r.json()["meta"]
    assert d == {"n": 17, "version": "v1", "c4": c4_n(17)} and round(d["c4"], 4) == 0.9845
    assert m["query_id"] == "" and m["constants_version"] == "v1" and (m["n_used"], m["n_excluded"], m["n_null"]) == (0, 0, 0)
    assert r.headers["cache-control"] == "public, max-age=86400"


@pytest.mark.parametrize("n", [2, 25, 26, 340, 5000, 10_000_000, 10**9])
def test_route_no_upper_limit(n):
    with TestClient(app) as c:
        d = c.get("/api/v1/constants/c4", params={"n": n}).json()["data"]
    assert d["c4"] == c4_n(n) and 0.79 < d["c4"] < 1


@pytest.mark.parametrize("params", [{"n": 1}, {"n": 0}, {"n": -4}, {"n": "abc"}, {"n": 2.5}, {}])
def test_route_n_below_2_or_invalid_is_400(params):
    with TestClient(app) as c:
        r = c.get("/api/v1/constants/c4", params=params)
    assert r.status_code == 400 and r.json()["code"] == "INVALID_INPUT"
    assert "cache-control" not in r.headers


def test_route_version_parameter():
    with TestClient(app) as c:
        assert c.get("/api/v1/constants/c4", params={"n": 5, "version": "v1"}).status_code == 200
        r = c.get("/api/v1/constants/c4", params={"n": 5, "version": "v0"})
        assert r.status_code == 404 and r.json()["code"] == "CONSTANTS_VERSION_NOT_FOUND"


def test_the_literal_c4_route_does_not_shadow_the_numeric_route_and_the_table_still_has_c4():
    with TestClient(app) as c:
        assert c.get("/api/v1/constants/5").json()["data"]["c4"] == c4_n(5)
        assert c.get("/api/v1/constants/c4", params={"n": 5}).json()["data"]["c4"] == c4_n(5)
        assert c.get("/api/v1/constants/26").status_code == 400          # the table route still stops at 25
