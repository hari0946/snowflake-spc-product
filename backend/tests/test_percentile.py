import numpy as np
import pytest
from fastapi.testclient import TestClient

from app.errors import InsufficientData
from app.main import app
from app.spc.basic_stats import median, percentile
from tests.fakes import FakeRepo
from tests.fixtures import SAMPLE_A, SAMPLE_C, SAMPLE_E
from tests.helpers import assert_close

TOL = 1e-9  # the TEST line's absolute tolerance
URL = "/api/v1/parameters/1/stats/percentile"
Q = {"from": "2026-01-01T00:00:00Z", "to": "2026-01-02T00:00:00Z", "machine_id": "M1", "product_id": "P1"}


def get(monkeypatch, values, p, extra=None):
    FakeRepo(monkeypatch, values=values)
    with TestClient(app) as c:
        return c.get(URL, params={**Q, "p": p, **(extra or {})})


def val(x, p):
    return percentile(x, [p]).values[0].value


# ---- pure function: the TEST line ----

def test_sample_a_p25_p75():
    assert sorted(SAMPLE_A.tolist()) == [11, 12, 12, 13, 13, 14, 14, 15, 15, 16]
    assert_close(val(SAMPLE_A, 25), 12.25, TOL)      # h = 9 * 0.25 + 1 = 3.25 -> 12 + 0.25 * (13 - 12)
    assert_close(val(SAMPLE_A, 75), 14.75, TOL)      # h = 7.75 -> 14 + 0.75 * (15 - 14)


def test_boundary_p0_is_min_and_p100_is_max():
    assert_close(val(SAMPLE_A, 0), 11.0, TOL)
    assert_close(val(SAMPLE_A, 100), 16.0, TOL)


# ---- the method ----

@pytest.mark.parametrize("x", [SAMPLE_A, SAMPLE_C, SAMPLE_E, [3.0, 9.0], np.random.default_rng(7).normal(size=101)])
def test_equals_numpy_linear_for_many_p(x):
    ps = [0, 0.135, 1, 5, 10, 25, 33.3, 50, 66.6, 75, 90, 95, 99, 99.865, 100]
    got = [v.value for v in percentile(x, ps).values]
    assert_close(max(abs(a - b) for a, b in zip(got, np.percentile(x, ps, method="linear"))), 0.0, 1e-9)


def test_median_is_the_50th_percentile():
    for x in (SAMPLE_A, SAMPLE_E, SAMPLE_C):
        assert_close(val(x, 50), median(x), 1e-6)       # median() is rounded to 6 decimals


def test_input_order_does_not_matter_and_result_order_follows_the_request():
    r = percentile([5, 1, 9, 3, 7], [75, 25, 75, 0])
    assert [v.p for v in r.values] == [75.0, 25.0, 75.0, 0.0]
    assert [v.value for v in r.values] == [7.0, 3.0, 7.0, 1.0]
    assert r.method == "linear_type7" and r.n == 5


def test_identical_readings_give_that_value_for_every_p():
    r = percentile([4.2] * 6, [0, 10.5, 50, 99.865, 100])
    assert [v.value for v in r.values] == [4.2] * 5


def test_two_readings_interpolate_between_them():
    assert_close(val([10, 20], 50), 15.0, TOL)
    assert_close(val([10, 20], 25), 12.5, TOL)


# ---- extrapolation risk ----

def test_extrapolation_risk_flag_n_10():
    # 100/(n-1) = 11.11..., 100 - 100/(n-1) = 88.88...
    flags = {v.p: v.is_extrapolation_risk for v in percentile(SAMPLE_A, [0, 5, 11.1, 11.2, 50, 88.8, 88.9, 95, 100]).values}
    assert flags == {0: True, 5: True, 11.1: True, 11.2: False, 50: False, 88.8: False, 88.9: True, 95: True, 100: True}


def test_extrapolation_risk_for_the_capability_tails():
    x = np.random.default_rng(1).normal(size=50)
    r = percentile(x, [0.135, 99.865])
    assert all(v.is_extrapolation_risk for v in r.values)                       # 0.135 < 100/49
    big = percentile(np.random.default_rng(1).normal(size=2000), [0.135, 99.865])
    assert not any(v.is_extrapolation_risk for v in big.values)                 # 0.135 > 100/1999


# ---- edge cases ----

def test_n_below_two_is_insufficient():
    for v, found in (([], 0), ([3.0], 1)):
        with pytest.raises(InsufficientData) as e:
            percentile(v, [50])
        assert (e.value.extra["n_found"], e.value.extra["n_required"]) == (found, 2)


@pytest.mark.parametrize("bad", [-0.001, 100.001, float("nan"), float("inf")])
def test_p_outside_range_is_rejected(bad):
    with pytest.raises(ValueError):
        percentile(SAMPLE_A, [25, bad])
    with pytest.raises(ValueError):
        percentile(SAMPLE_A, [])


# ---- route ----

def test_route_sample_a(monkeypatch):
    r = get(monkeypatch, SAMPLE_A, [25, 75])
    assert r.status_code == 200, r.text
    d, m = r.json()["data"], r.json()["meta"]
    assert d == {"n": 10, "method": "linear_type7",
                 "values": [{"p": 25.0, "value": 12.25, "is_extrapolation_risk": False},
                            {"p": 75.0, "value": 14.75, "is_extrapolation_risk": False}]}
    assert (m["n_used"], m["n_excluded"], m["n_null"]) == (10, 0, 0)


def test_route_boundaries_and_single_p(monkeypatch):
    d = get(monkeypatch, SAMPLE_A, [0, 100]).json()["data"]
    assert [(v["p"], v["value"]) for v in d["values"]] == [(0.0, 11.0), (100.0, 16.0)]
    assert get(monkeypatch, SAMPLE_A, 50).json()["data"]["values"][0]["value"] == 13.5


def test_route_p_outside_range_is_400(monkeypatch):
    for bad in ([101], [-1], [25, 150], ["abc"], ["nan"], ["inf"]):
        r = get(monkeypatch, SAMPLE_A, bad)
        assert r.status_code == 400 and r.json()["code"] == "INVALID_INPUT", bad


def test_route_p_is_required(monkeypatch):
    FakeRepo(monkeypatch, values=SAMPLE_A)
    with TestClient(app) as c:
        r = c.get(URL, params=Q)
    assert r.status_code == 400 and "p" in r.json()["detail"]


def test_route_n_below_two_is_422(monkeypatch):
    r = get(monkeypatch, [7.0], [50])
    assert r.status_code == 422 and (r.json()["n_found"], r.json()["n_required"]) == (1, 2)
    assert get(monkeypatch, [], [50]).status_code == 422


@pytest.mark.parametrize("missing", ["machine_id", "product_id"])
def test_machine_and_product_are_required(monkeypatch, missing):
    FakeRepo(monkeypatch, values=SAMPLE_A)
    with TestClient(app) as c:
        r = c.get(URL, params={**{k: v for k, v in Q.items() if k != missing}, "p": 50})
    assert r.status_code == 400 and missing in r.json()["detail"]


def test_route_errors(monkeypatch):
    FakeRepo(monkeypatch, values=SAMPLE_A)
    with TestClient(app) as c:
        assert c.get("/api/v1/parameters/9/stats/percentile", params={**Q, "p": 50}).status_code == 404
        assert c.get(URL, params={**Q, "p": 50, "from": Q["to"], "to": Q["from"]}).status_code == 400
