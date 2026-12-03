import math

import numpy as np
import pytest
from fastapi.testclient import TestClient

from app.errors import InsufficientData
from app.main import app
from app.spc.basic_stats import population_variance_and_standard_deviation as pop, sample_variance
from app.spc.sigma import METHODS, estimate_sigma
from tests.fakes import FakeRepo
from tests.fixtures import SAMPLE_A, SAMPLE_C, SAMPLE_E
from tests.helpers import assert_close

TOL = 1e-9  # the TEST line's absolute tolerance
URL = "/api/v1/parameters/1/stats/population-variance"
Q = {"from": "2026-01-01T00:00:00Z", "to": "2026-01-02T00:00:00Z", "machine_id": "M1", "product_id": "P1"}


def get(monkeypatch, values, params=None):
    FakeRepo(monkeypatch, values=values)
    with TestClient(app) as c:
        return c.get(URL, params={**Q, **(params or {})})


# ---- pure function: the TEST line ----

def test_sample_a():
    assert_close(float(((SAMPLE_A - 13.5) ** 2).sum()), 22.5, TOL)
    r = pop(SAMPLE_A)
    assert r.n == 10
    assert_close(r.variance_pop, 2.25, TOL)
    assert_close(r.stddev_pop, 1.5, TOL)
    assert_close(r.variance_sample, 2.5, TOL) and r.variance_sample_reason_code is None


def test_boundary_single_value():
    r = pop([42.0])
    assert r.n == 1 and r.variance_pop == 0.0 and r.stddev_pop == 0.0
    assert r.variance_sample is None and r.variance_sample_reason_code == "N_TOO_SMALL"


# ---- edge cases ----

def test_identical_values_give_zero():
    r = pop([3.3] * 5)
    assert r.variance_pop == 0.0 and r.stddev_pop == 0.0 and r.variance_sample == 0.0


def test_empty_is_insufficient_and_invalid_input():
    with pytest.raises(InsufficientData) as e:
        pop([])
    assert (e.value.extra["n_found"], e.value.extra["n_required"]) == (0, 1)
    with pytest.raises(ValueError):
        pop([1.0, float("nan")])


@pytest.mark.parametrize("x", [SAMPLE_A, SAMPLE_C, SAMPLE_E, np.random.default_rng(2).normal(size=25), [1.0, 2.0]])
def test_relation_to_the_sample_form(x):
    r = pop(x)
    n = len(x)
    assert_close(r.variance_pop, sample_variance(x) * (n - 1) / n, 1e-12)
    assert_close(r.stddev_pop, math.sqrt(r.variance_pop), 1e-15)
    assert r.variance_pop < r.variance_sample


def test_large_offset_small_spread():
    x = 1_000_000.0 + np.array([-0.001, 0.0, 0.001])
    assert_close(pop(x).variance_pop, (2e-6) / 3, 1e-12)


def test_estimate_sigma_has_no_population_method_by_design():
    assert "population" not in METHODS
    with pytest.raises(ValueError):
        estimate_sigma(SAMPLE_A, "population")


# ---- route ----

def test_route_sample_a(monkeypatch):
    r = get(monkeypatch, SAMPLE_A)
    assert r.status_code == 200, r.text
    d, m = r.json()["data"], r.json()["meta"]
    assert d == {"n": 10, "variance_pop": 2.25, "stddev_pop": 1.5, "variance_sample": 2.5,
                 "variance_sample_reason_code": None, "basis": "population", "hint": None}
    assert (m["n_used"], m["n_excluded"], m["n_null"]) == (10, 0, 0)


def test_route_single_value(monkeypatch):
    d = get(monkeypatch, [42.0]).json()["data"]
    assert d == {"n": 1, "variance_pop": 0.0, "stddev_pop": 0.0, "variance_sample": None,
                 "variance_sample_reason_code": "N_TOO_SMALL", "basis": "population", "hint": "single reading"}


def test_route_identical_and_no_readings(monkeypatch):
    assert get(monkeypatch, [5, 5, 5]).json()["data"]["variance_pop"] == 0.0
    r = get(monkeypatch, [])
    assert r.status_code == 422 and (r.json()["n_found"], r.json()["n_required"]) == (0, 1)


@pytest.mark.parametrize("missing", ["machine_id", "product_id"])
def test_machine_and_product_are_required(monkeypatch, missing):
    FakeRepo(monkeypatch, values=SAMPLE_A)
    with TestClient(app) as c:
        r = c.get(URL, params={k: v for k, v in Q.items() if k != missing})
    assert r.status_code == 400 and missing in r.json()["detail"]


def test_route_errors(monkeypatch):
    FakeRepo(monkeypatch, values=SAMPLE_A)
    with TestClient(app) as c:
        assert c.get("/api/v1/parameters/9/stats/population-variance", params=Q).status_code == 404
        assert c.get(URL, params={**Q, "from": Q["to"], "to": Q["from"]}).status_code == 400
