import numpy as np
import pytest
from fastapi.testclient import TestClient

from app.errors import InsufficientData
from app.main import app
from app.spc.basic_stats import sample_variance, square_unit
from tests.fakes import FakeRepo
from tests.fixtures import SAMPLE_A, SAMPLE_C, SAMPLE_E
from tests.helpers import assert_close

TOL = 1e-9  # the TEST line's absolute tolerance
URL = "/api/v1/parameters/1/stats/variance"
Q = {"from": "2026-01-01T00:00:00Z", "to": "2026-01-02T00:00:00Z", "machine_id": "M1", "product_id": "P1"}


def get(monkeypatch, values, params=None, **overrides):
    fake = FakeRepo(monkeypatch, values=values)
    fake.parameter_overrides = overrides
    with TestClient(app) as c:
        return c.get(URL, params={**Q, **(params or {})}), fake


# ---- pure function: the TEST line ----

def test_sample_a_deviations_and_variance():
    d = SAMPLE_A - SAMPLE_A.mean()
    assert SAMPLE_A.mean() == 13.5
    assert d.tolist() == [-1.5, 1.5, -2.5, 0.5, -0.5, 2.5, -1.5, 0.5, 1.5, -0.5]
    assert_close(float((d ** 2).sum()), 22.5, TOL)
    assert_close(sample_variance(SAMPLE_A), 22.5 / 9, TOL)
    assert_close(sample_variance(SAMPLE_A), 2.5, TOL)


def test_boundary_two_readings():
    assert_close(sample_variance([10, 12]), 2.0, TOL)


# ---- edge cases ----

def test_identical_readings_give_zero():
    assert sample_variance([4.2] * 6) == 0.0


def test_n_below_two_is_insufficient():
    for v, found in (([], 0), ([3.0], 1)):
        with pytest.raises(InsufficientData) as e:
            sample_variance(v)
        assert (e.value.extra["n_found"], e.value.extra["n_required"]) == (found, 2)
    with pytest.raises(ValueError):
        sample_variance([1.0, float("inf")])


def test_large_offset_with_tiny_spread_keeps_its_precision():
    x = 1_000_000.0 + np.array([-0.001, 0.0, 0.001])
    assert_close(sample_variance(x), 1e-6, 1e-12)
    naive = (np.sum(x ** 2) - len(x) * x.mean() ** 2) / (len(x) - 1)       # what the spec warns about
    assert naive == 0.0                                   # the naive sum of squares loses the spread entirely
    assert abs(sample_variance(x) - 1e-6) < 1e-12


def test_not_rounded():
    x = 1_000_000.0 + np.array([-0.0001, 0.0, 0.0001])
    v = sample_variance(x)
    assert v != 0.0 and abs(v - 1e-8) < 1e-12


def test_matches_numpy_and_is_unbiased_not_population():
    for x in (SAMPLE_C, SAMPLE_E, np.random.default_rng(1).normal(5, 3, 40)):
        assert_close(sample_variance(x), float(np.var(x, ddof=1)), 1e-12)
        assert sample_variance(x) > float(np.var(x, ddof=0))


# ---- squared unit text ----

@pytest.mark.parametrize("uom,expected", [
    ("mm", "mm²"), ("bar", "bar²"), ("°C", "°C²"), ("%", "%²"),
    ("m/s", "(m/s)²"), ("N·m", "(N·m)²"), ("kg m", "(kg m)²"), ("m3", "(m3)²"),
    ("", ""), (None, ""), ("   ", ""), ("  mm ", "mm²"),
])
def test_square_unit(uom, expected):
    assert square_unit(uom) == expected


# ---- route ----

def test_route_sample_a(monkeypatch):
    r, _ = get(monkeypatch, SAMPLE_A)                      # the fake parameter's unit is 'mm'
    assert r.status_code == 200, r.text
    d, m = r.json()["data"], r.json()["meta"]
    assert d == {"n": 10, "df": 9, "variance": 2.5, "reason_code": None, "uom_squared": "mm²"}
    assert (m["n_used"], m["n_excluded"], m["n_null"]) == (10, 0, 0)


def test_route_two_readings_and_identical(monkeypatch):
    r, _ = get(monkeypatch, [10, 12])
    assert r.json()["data"]["variance"] == 2.0 and r.json()["data"]["df"] == 1
    r, _ = get(monkeypatch, [5, 5, 5])
    assert r.json()["data"]["variance"] == 0.0


def test_route_unit_variants(monkeypatch):
    assert get(monkeypatch, SAMPLE_A, UOM="m/s")[0].json()["data"]["uom_squared"] == "(m/s)²"
    assert get(monkeypatch, SAMPLE_A, UOM=None)[0].json()["data"]["uom_squared"] == ""


def test_route_n_below_two_is_422(monkeypatch):
    r, _ = get(monkeypatch, [7.0])
    assert r.status_code == 422 and (r.json()["n_found"], r.json()["n_required"]) == (1, 2)
    r, _ = get(monkeypatch, [])
    assert r.status_code == 422 and r.json()["n_found"] == 0


@pytest.mark.parametrize("missing", ["machine_id", "product_id"])
def test_machine_and_product_are_required(monkeypatch, missing):
    FakeRepo(monkeypatch, values=SAMPLE_A)
    with TestClient(app) as c:
        r = c.get(URL, params={k: v for k, v in Q.items() if k != missing})
    assert r.status_code == 400 and missing in r.json()["detail"]


def test_route_errors(monkeypatch):
    FakeRepo(monkeypatch, values=SAMPLE_A)
    with TestClient(app) as c:
        assert c.get("/api/v1/parameters/9/stats/variance", params=Q).status_code == 404
        assert c.get(URL, params={**Q, "from": Q["to"], "to": Q["from"]}).status_code == 400
