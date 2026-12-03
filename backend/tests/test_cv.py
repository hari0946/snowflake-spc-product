import math

import numpy as np
import pytest
from fastapi.testclient import TestClient

from app.errors import InsufficientData
from app.main import app
from app.spc.basic_stats import INTERVAL_SCALE_UNITS, coefficient_of_variation as cv_stat
from tests.fakes import FakeRepo
from tests.fixtures import SAMPLE_A
from tests.helpers import assert_close

TOL = 1e-4  # the TEST line's absolute tolerance
URL = "/api/v1/parameters/1/stats/cv"
Q = {"from": "2026-01-01T00:00:00Z", "to": "2026-01-02T00:00:00Z", "machine_id": "M1", "product_id": "P1"}


def get(monkeypatch, values, **overrides):
    fake = FakeRepo(monkeypatch, values=values)
    fake.parameter_overrides = overrides
    with TestClient(app) as c:
        return c.get(URL, params=Q)


# ---- pure function: the TEST line ----
# The TEST line quotes displays (0.1171, 11.71). The exact values (0.117121, 11.7121) are checked against the
# formula at 1e-9; cv is within the stated 1e-4 of 0.1171 and cv_pct matches 11.71 at 2 decimals.

def test_sample_a():
    r = cv_stat(SAMPLE_A)
    assert r.n == 10 and r.reason_code is None
    assert_close(r.mean, 13.5, 1e-12)
    assert_close(r.s, math.sqrt(2.5), 1e-12)
    assert_close(r.cv, math.sqrt(2.5) / 13.5, 1e-9)
    assert_close(r.cv_pct, 100 * math.sqrt(2.5) / 13.5, 1e-9)
    assert_close(r.cv, 0.1171, TOL) and round(r.cv_pct, 2) == 11.71 and round(r.cv, 4) == 0.1171


def test_boundary_mean_zero_is_null_with_mean_near_zero():
    r = cv_stat([-1, 0, 1])                       # also non-positive data, but MEAN_NEAR_ZERO comes first
    assert r.mean == 0.0 and r.s == 1.0
    assert r.cv is None and r.cv_pct is None and r.reason_code == "MEAN_NEAR_ZERO"


# ---- reasons and their order ----

def test_mean_below_resolution_is_near_zero():
    r = cv_stat([0.004, 0.006, 0.005], resolution=0.01)
    assert r.reason_code == "MEAN_NEAR_ZERO" and r.cv is None
    assert cv_stat([0.004, 0.006, 0.005], resolution=0.001).reason_code is None      # mean 0.005 >= 0.001


def test_tiny_mean_never_gives_a_huge_number():
    assert cv_stat([1e-13, 3e-13]).reason_code == "MEAN_NEAR_ZERO"
    assert cv_stat([1e-13, 3e-13]).cv is None


@pytest.mark.parametrize("res", [None, 0, -1.0])
def test_unusable_resolution_is_ignored(res):
    assert cv_stat([0.004, 0.006, 0.005], resolution=res).reason_code is None


def test_non_positive_reading_gives_non_positive_data():
    r = cv_stat([0, 10, 20])
    assert r.cv is None and r.reason_code == "NON_POSITIVE_DATA" and r.mean == 10.0
    assert cv_stat([-5, -6]).reason_code == "NON_POSITIVE_DATA"          # negative but far from zero


@pytest.mark.parametrize("uom", ["°C", "°c", " degC ", "Celsius", "deg F", "°F", "fahrenheit"])
def test_interval_scale_units_are_not_ratio_scale(uom):
    assert uom.strip().casefold() in INTERVAL_SCALE_UNITS
    r = cv_stat([20.0, 21.0, 22.0], uom=uom)
    assert r.reason_code == "NOT_RATIO_SCALE" and r.cv is None and r.cv_pct is None


def test_not_ratio_scale_wins_over_the_other_reasons():
    assert cv_stat([-1, 0, 1], uom="°C").reason_code == "NOT_RATIO_SCALE"


@pytest.mark.parametrize("uom", ["mm", "K", "kg", "", None])
def test_other_units_are_ratio_scale(uom):
    assert cv_stat([20.0, 21.0, 22.0], uom=uom).reason_code is None


def test_zero_spread_gives_cv_zero():
    r = cv_stat([5.0] * 4)
    assert r.cv == 0.0 and r.cv_pct == 0.0 and r.reason_code is None


def test_n_below_two_is_insufficient():
    for v, found in (([], 0), ([3.0], 1)):
        with pytest.raises(InsufficientData) as e:
            cv_stat(v)
        assert (e.value.extra["n_found"], e.value.extra["n_required"]) == (found, 2)


def test_large_offset_small_spread():
    r = cv_stat(1_000_000.0 + np.array([-0.001, 0.0, 0.001]))
    assert_close(r.cv, 1e-3 / 1_000_000.0, 1e-12)


# ---- route ----

def test_route_sample_a(monkeypatch):
    r = get(monkeypatch, SAMPLE_A)
    assert r.status_code == 200, r.text
    d, m = r.json()["data"], r.json()["meta"]
    assert d["n"] == 10 and d["reason_code"] is None and d["mean"] == 13.5
    assert_close(d["cv"], 0.1171, TOL) and round(d["cv_pct"], 2) == 11.71
    assert set(d) == {"n", "mean", "s", "cv", "cv_pct", "reason_code", "hint"}
    assert (m["n_used"], m["n_excluded"], m["n_null"]) == (10, 0, 0)


def test_route_boundary(monkeypatch):
    d = get(monkeypatch, [-1, 0, 1]).json()["data"]
    assert d["cv"] is None and d["cv_pct"] is None and d["reason_code"] == "MEAN_NEAR_ZERO"
    assert d["mean"] == 0.0 and d["s"] == 1.0


def test_route_uses_the_parameter_unit_and_resolution(monkeypatch):
    assert get(monkeypatch, [20.0, 21.0, 22.0], UOM="°C").json()["data"]["reason_code"] == "NOT_RATIO_SCALE"
    assert get(monkeypatch, [0.004, 0.006, 0.005], RESOLUTION=0.01).json()["data"]["reason_code"] == "MEAN_NEAR_ZERO"
    assert get(monkeypatch, [0.004, 0.006, 0.005], RESOLUTION=None).json()["data"]["reason_code"] is None
    assert get(monkeypatch, [0, 10, 20]).json()["data"]["reason_code"] == "NON_POSITIVE_DATA"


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
        assert c.get("/api/v1/parameters/9/stats/cv", params=Q).status_code == 404
        assert c.get(URL, params={**Q, "from": Q["to"], "to": Q["from"]}).status_code == 400
