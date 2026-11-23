import math

import pytest
from fastapi.testclient import TestClient
from scipy import integrate
from scipy.special import ndtr

from app.main import app
from app.spc import constants
from app.spc.subgroups import d2_n
from tests.helpers import assert_close


def integral(n: int) -> float:
    """d2(n) straight from the formula, independently of the module: the integral of 1 - Phi^n - (1 - Phi)^n."""
    v, _ = integrate.quad(lambda x: 1 - ndtr(x) ** n - (1 - ndtr(x)) ** n, -14, 14, epsabs=1e-13, epsrel=1e-13, limit=400)
    return v


# ---- the function: the TEST line ----

def test_d2_values_to_4_decimals():
    expected = {2: 1.1284, 3: 1.6926, 4: 2.0588, 5: 2.3259, 6: 2.5344, 7: 2.7044, 8: 2.8472, 9: 2.9700, 10: 3.0775}
    for n, v in expected.items():
        assert round(d2_n(n), 4) == v
        assert_close(d2_n(n), v, 5e-5)


@pytest.mark.parametrize("n,full", [(2, 1.1283792), (5, 2.3259289), (10, 3.0775055)])
def test_d2_full_precision_values(n, full):
    assert_close(d2_n(n), full, 1e-6)


def test_boundary_d2_2_is_two_over_root_pi():
    assert_close(d2_n(2), 2 / math.sqrt(math.pi), 1e-10)


@pytest.mark.parametrize("n", range(2, 26))
def test_matches_the_integral_for_every_n(n):
    assert_close(d2_n(n), integral(n), 1e-6)


def test_d2_n_is_the_constants_table_value_unrounded():
    for n in (2, 5, 10, 25):
        assert d2_n(n) == constants.d2(n)
        assert d2_n(n) != round(d2_n(n), 3) and d2_n(n) != round(d2_n(n), 4)       # never stored rounded
    assert abs(1.128 - d2_n(2)) > 3e-4                                              # 1.128 vs 1.128379 matters


@pytest.mark.parametrize("bad", [1, 0, -4, 26, 100, 2.5, "3", None, True])
def test_d2_n_rejects_n_outside_2_to_25(bad):
    with pytest.raises(ValueError):
        d2_n(bad)


# ---- route ----

def test_route_returns_every_constant_at_full_precision():
    with TestClient(app) as c:
        r = c.get("/api/v1/constants/5")
    assert r.status_code == 200, r.text
    d, m = r.json()["data"], r.json()["meta"]
    assert set(d) == {"n", "version", "d2", "d3", "c4", "A2", "A3", "D3", "D4", "lcl_is_clamped", "B3", "B4", "s_lcl_is_clamped", "E2", "A2_median"}
    assert d["n"] == 5 and d["version"] == "v1" and d["A2_median"] is None
    for name, fn in (("d2", constants.d2), ("d3", constants.d3), ("c4", constants.c4), ("A2", constants.A2), ("A3", constants.A3),
                     ("D3", constants.D3), ("D4", constants.D4), ("B3", constants.B3), ("B4", constants.B4), ("E2", constants.E2)):
        assert d[name] == fn(5), name
    assert_close(d["d2"], 2.3259289, 1e-6)
    assert m["query_id"] == "" and (m["n_used"], m["n_excluded"], m["n_null"]) == (0, 0, 0) and m["constants_version"] == "v1"


def test_route_n_2_and_25_are_the_bounds():
    with TestClient(app) as c:
        a, b = c.get("/api/v1/constants/2"), c.get("/api/v1/constants/25")
    assert a.status_code == 200 and b.status_code == 200
    assert_close(a.json()["data"]["d2"], 2 / math.sqrt(math.pi), 1e-10)
    assert a.json()["data"]["D3"] == 0.0


def test_route_is_cached_for_24_hours():
    with TestClient(app) as c:
        r = c.get("/api/v1/constants/7")
        bad = c.get("/api/v1/constants/1")
    assert r.headers["cache-control"] == "public, max-age=86400"
    assert "cache-control" not in bad.headers


@pytest.mark.parametrize("n,fragment", [(1, "moving range"), (0, "n must be between 2 and 25"), (-3, "n must be between 2 and 25"),
                                        (26, "S chart"), (100, "S-based sigma")])
def test_route_n_outside_2_to_25_is_400_with_advice(n, fragment):
    with TestClient(app) as c:
        r = c.get(f"/api/v1/constants/{n}")
    assert r.status_code == 400 and r.json()["code"] == "INVALID_INPUT" and fragment in r.json()["detail"]


def test_route_n_must_be_an_integer():
    with TestClient(app) as c:
        assert c.get("/api/v1/constants/abc").status_code == 400
        assert c.get("/api/v1/constants/2.5").status_code == 400


def test_route_version_parameter():
    with TestClient(app) as c:
        assert c.get("/api/v1/constants/5", params={"version": "v1"}).json()["data"]["version"] == "v1"
        r = c.get("/api/v1/constants/5", params={"version": "v0"})
        assert r.status_code == 404 and r.json()["code"] == "CONSTANTS_VERSION_NOT_FOUND"
        assert c.get("/api/v1/constants/5", params={"version": ""}).status_code == 400


def test_route_values_are_the_same_for_every_call_immutable():
    with TestClient(app) as c:
        assert c.get("/api/v1/constants/12").json()["data"] == c.get("/api/v1/constants/12").json()["data"]
