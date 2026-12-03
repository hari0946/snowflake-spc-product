import numpy as np
import pytest
from fastapi.testclient import TestClient

from app.errors import InsufficientData
from app.main import app
from app.spc.basic_stats import mean, median
from tests.fakes import FakeRepo
from tests.fixtures import SAMPLE_A, SAMPLE_E
from tests.helpers import assert_close

TOL = 1e-9  # the TEST line's absolute tolerance
URL = "/api/v1/parameters/1/stats/median"
Q = {"from": "2026-01-01T00:00:00Z", "to": "2026-01-02T00:00:00Z", "machine_id": "M1", "product_id": "P1"}


def get(monkeypatch, values, params=None, excluded=()):
    fake = FakeRepo(monkeypatch, values=values)
    fake.excluded_ids = list(excluded)
    with TestClient(app) as c:
        return c.get(URL, params={**Q, **(params or {})}), fake


# ---- pure function: the TEST line ----

def test_sample_a_even_n():
    assert sorted(SAMPLE_A.tolist()) == [11, 12, 12, 13, 13, 14, 14, 15, 15, 16]
    assert_close(median(SAMPLE_A), 13.5, TOL)        # middle pair 13 and 14


def test_sample_e_odd_n():
    assert len(SAMPLE_E) == 9
    assert_close(median(SAMPLE_E), 12.0, TOL)        # the 5th value


# ---- edge cases ----

def test_single_and_identical_readings():
    assert_close(median([7.25]), 7.25, TOL)
    assert_close(median([4.2] * 8), 4.2, TOL)


def test_even_n_can_be_a_value_never_measured():
    assert_close(median([1.0, 2.0]), 1.5, TOL)
    assert_close(median([3, 1, 4, 2.5]), 2.75, TOL)


def test_input_order_does_not_matter():
    shuffled = np.random.default_rng(4).permutation(SAMPLE_A)
    assert_close(median(shuffled), 13.5, TOL)


@pytest.mark.parametrize("n", [1, 2, 3, 8, 9, 50, 51])
def test_equals_type7_50th_percentile(n):
    x = np.random.default_rng(n).normal(size=n)
    assert_close(median(x), float(np.percentile(x, 50, method="linear")), TOL)


def test_not_rounded():
    assert_close(median([0.1, 0.2000004]), 0.1500002, 1e-12)   # full precision (quality gate 2.6)


def test_empty_and_invalid():
    with pytest.raises(InsufficientData) as e:
        median([])
    assert (e.value.extra["n_found"], e.value.extra["n_required"]) == (0, 1)
    with pytest.raises(ValueError):
        median([1.0, float("inf")])
    with pytest.raises(ValueError):
        median([[1.0]])


# ---- route ----

def test_route_sample_a(monkeypatch):
    r, _ = get(monkeypatch, SAMPLE_A)
    assert r.status_code == 200, r.text
    assert r.json()["data"] == {"n": 10, "median": 13.5, "mean": 13.5, "mean_minus_median": 0.0, "is_interpolated": True}
    m = r.json()["meta"]
    assert (m["n_used"], m["n_excluded"], m["n_null"]) == (10, 0, 0)


def test_route_sample_e_mean_differs_from_median(monkeypatch):
    r, _ = get(monkeypatch, SAMPLE_E)
    d = r.json()["data"]
    assert d["n"] == 9 and d["median"] == 12.0
    assert_close(d["mean"], mean(SAMPLE_E), TOL) and d["mean"] == 12.888889
    assert d["mean_minus_median"] == 0.888889       # round(12.888889 - 12, 6)


def test_route_single_reading(monkeypatch):
    r, _ = get(monkeypatch, [7.25])
    assert r.json()["data"] == {"n": 1, "median": 7.25, "mean": 7.25, "mean_minus_median": 0.0, "is_interpolated": False}


def test_route_excluded_row_is_ignored(monkeypatch):
    r, _ = get(monkeypatch, [12, 15, 99], excluded=[1002])
    d, m = r.json()["data"], r.json()["meta"]
    assert d["n"] == 2 and d["median"] == 13.5
    assert m["n_excluded"] == 1


def test_route_no_readings_is_422(monkeypatch):
    r, _ = get(monkeypatch, [])
    assert r.status_code == 422
    assert r.json() == {"code": "INSUFFICIENT_DATA", "detail": "Found 0 usable rows, at least 1 required",
                        "n_found": 0, "n_required": 1}


def test_route_filters_and_errors(monkeypatch):
    r, fake = get(monkeypatch, SAMPLE_A, {"product_id": "P9"})
    assert r.status_code == 200 and fake.last_measurement_args == (1, "M1", "P9")
    FakeRepo(monkeypatch, values=SAMPLE_A)
    with TestClient(app) as c:
        assert c.get("/api/v1/parameters/9/stats/median", params=Q).status_code == 404
        assert c.get(URL, params={**Q, "from": Q["to"], "to": Q["from"]}).status_code == 400
        assert c.get(URL, params={"from": Q["from"], "machine_id": "M1", "product_id": "P1"}).status_code == 400


@pytest.mark.parametrize("missing", ["machine_id", "product_id"])
def test_machine_and_product_are_required(monkeypatch, missing):
    FakeRepo(monkeypatch, values=SAMPLE_A)
    params = {k: v for k, v in Q.items() if k != missing}
    with TestClient(app) as c:
        r = c.get(URL, params=params)
    assert r.status_code == 400 and r.json()["code"] == "INVALID_INPUT" and missing in r.json()["detail"]


@pytest.mark.parametrize("empty", ["machine_id", "product_id"])
def test_empty_machine_or_product_is_rejected(monkeypatch, empty):
    FakeRepo(monkeypatch, values=SAMPLE_A)
    with TestClient(app) as c:
        assert c.get(URL, params={**Q, empty: ""}).status_code == 400
