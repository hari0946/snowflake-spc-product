import math

import numpy as np
import pytest
from fastapi.testclient import TestClient

from app.errors import InsufficientData
from app.main import app
from app.spc.basic_stats import sample_standard_deviation, standard_error_of_the_mean as sem
from tests.fakes import FakeRepo
from tests.fixtures import SAMPLE_A
from tests.helpers import assert_close

TOL = 1e-6  # the TEST line's absolute tolerance
URL = "/api/v1/parameters/1/stats/sem"
Q = {"from": "2026-01-01T00:00:00Z", "to": "2026-01-02T00:00:00Z", "machine_id": "M1", "product_id": "P1"}


def get(monkeypatch, values, params=None):
    FakeRepo(monkeypatch, values=values)
    with TestClient(app) as c:
        return c.get(URL, params={**Q, **(params or {})})


def walk(n, seed=0):
    """Strongly autocorrelated series (random walk)."""
    return np.cumsum(np.random.default_rng(seed).normal(size=n))


# ---- pure function: the TEST line ----
# The TEST line quotes 4-decimal displays (1.5811, 0.5000, 1.4142, 1.0000); exact values are checked at 1e-6.

def test_sample_a():
    r = sem(SAMPLE_A)
    assert r.n == 10
    assert_close(r.s, math.sqrt(2.5), TOL) and round(r.s, 4) == 1.5811
    assert_close(r.sem, 0.5, TOL)
    assert_close(r.sem, r.s / math.sqrt(10), 1e-12)


def test_boundary_two_readings():
    r = sem([10, 12])
    assert_close(r.s, math.sqrt(2), TOL) and round(r.s, 4) == 1.4142
    assert_close(r.sem, 1.0, TOL)


# ---- edge cases ----

def test_n_below_two_is_insufficient():
    for v, found in (([], 0), ([3.0], 1)):
        with pytest.raises(InsufficientData) as e:
            sem(v)
        assert (e.value.extra["n_found"], e.value.extra["n_required"]) == (found, 2)


def test_zero_spread_gives_zero_sem():
    r = sem([5.0] * 6)
    assert r.s == 0.0 and r.sem == 0.0
    r40 = sem([5.0] * 40)
    assert r40.sem == 0.0 and r40.r1 is None and r40.r1_reason_code == "ZERO_VARIANCE" and r40.independence_warning is False


def test_r1_is_null_below_10_readings():
    r = sem(walk(9))
    assert r.r1 is None and r.r1_reason_code == "N_TOO_SMALL" and r.independence_warning is False


def test_autocorrelated_data_sets_the_warning_but_is_not_inflated():
    x = walk(40)
    r = sem(x)
    assert r.r1 is not None and r.r1 > 0.5 and r.r1_reason_code is None and r.independence_warning is True
    assert_close(r.sem, sample_standard_deviation(x) / math.sqrt(40), 1e-12)     # plain s / sqrt(n)


def test_negative_autocorrelation_also_warns():
    x = np.array([1.0, -1.0] * 20)
    r = sem(x)
    assert r.r1 < -0.5 and r.independence_warning is True


def test_independent_data_does_not_warn():
    r = sem(np.random.default_rng(11).normal(size=60))
    assert abs(r.r1) < 0.5 and r.independence_warning is False and r.r1_reason_code is None


def test_threshold_is_exactly_10_readings():
    assert sem(walk(10)).r1 is not None
    assert sem(walk(9)).r1 is None


def test_r1_formula_matches_the_stated_definition():
    x = walk(35, seed=3)
    d = x - x.mean()
    assert_close(sem(x).r1, float((d[:-1] * d[1:]).sum() / (d * d).sum()), 1e-12)


# ---- route ----

def test_route_sample_a(monkeypatch):
    r = get(monkeypatch, SAMPLE_A)
    assert r.status_code == 200, r.text
    d, m = r.json()["data"], r.json()["meta"]
    assert d["n"] == 10 and abs(d["r1"] - (-0.5889)) < 1e-3 and d["r1_reason_code"] is None and d["independence_warning"] is False   # negative r1 below n = 30 does not warn
    assert_close(d["s"], math.sqrt(2.5), TOL)
    assert_close(d["sem"], 0.5, TOL)
    assert set(d) == {"n", "s", "sem", "r1", "r1_reason_code", "independence_warning", "hint"}
    assert (m["n_used"], m["n_excluded"], m["n_null"]) == (10, 0, 0)


def test_route_two_readings(monkeypatch):
    assert_close(get(monkeypatch, [10, 12]).json()["data"]["sem"], 1.0, TOL)


def test_route_autocorrelated_series_warns(monkeypatch):
    d = get(monkeypatch, walk(40).tolist()).json()["data"]
    assert d["independence_warning"] is True and d["r1"] > 0.5


def test_route_n_below_two_is_422(monkeypatch):
    r = get(monkeypatch, [7.0])
    assert r.status_code == 422 and (r.json()["n_found"], r.json()["n_required"]) == (1, 2)
    assert get(monkeypatch, []).status_code == 422


@pytest.mark.parametrize("missing", ["machine_id", "product_id"])
def test_machine_and_product_are_required(monkeypatch, missing):
    FakeRepo(monkeypatch, values=SAMPLE_A)
    with TestClient(app) as c:
        r = c.get(URL, params={k: v for k, v in Q.items() if k != missing})
    assert r.status_code == 400 and missing in r.json()["detail"]


def test_route_errors(monkeypatch):
    FakeRepo(monkeypatch, values=SAMPLE_A)
    with TestClient(app) as c:
        assert c.get("/api/v1/parameters/9/stats/sem", params=Q).status_code == 404
        assert c.get(URL, params={**Q, "from": Q["to"], "to": Q["from"]}).status_code == 400
