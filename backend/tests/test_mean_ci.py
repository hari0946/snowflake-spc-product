import math

import numpy as np
import pytest
from fastapi.testclient import TestClient
from scipy import stats

from app.errors import InsufficientData
from app.main import app
from app.spc.basic_stats import confidence_interval_for_the_mean as ci
from tests.fakes import FakeRepo
from tests.fixtures import SAMPLE_A, SAMPLE_E
from tests.helpers import assert_close

TOL = 1e-4  # the TEST line's absolute tolerance
URL = "/api/v1/parameters/1/stats/mean-ci"
Q = {"from": "2026-01-01T00:00:00Z", "to": "2026-01-02T00:00:00Z", "machine_id": "M1", "product_id": "P1"}


def walk(n, seed=0):
    return np.cumsum(np.random.default_rng(seed).normal(size=n))


# ---- pure function: the TEST line ----

def test_sample_a_95_percent():
    r = ci(SAMPLE_A, 0.95)
    assert (r.n, r.df) == (10, 9)
    assert_close(r.mean, 13.5, TOL)
    assert_close(r.s, 1.5811, TOL)
    assert_close(r.t_crit, 2.2622, TOL)
    assert_close(r.half_width, 1.1311, TOL)
    assert_close(r.lower, 12.3689, TOL)
    assert_close(r.upper, 14.6311, TOL)
    assert_close(r.half_width, r.t_crit * r.s / math.sqrt(10), 1e-12)


def test_boundary_two_readings():
    r = ci([10, 12], 0.95)
    assert r.df == 1
    assert_close(r.t_crit, 12.7062, TOL)
    assert_close(r.half_width, 12.7062, TOL)
    assert_close(r.lower, -1.7062, TOL)
    assert_close(r.upper, 23.7062, TOL)


# ---- the method ----

@pytest.mark.parametrize("conf", [0.8, 0.9, 0.95, 0.99, 0.999])
def test_quantile_comes_from_scipy_t_ppf(conf):
    r = ci(SAMPLE_E, conf)
    assert_close(r.t_crit, float(stats.t.ppf(1 - (1 - conf) / 2, 8)), 1e-12)
    ref = stats.t.interval(conf, 8, loc=SAMPLE_E.mean(), scale=stats.sem(SAMPLE_E))
    assert_close(r.lower, float(ref[0]), 1e-9)
    assert_close(r.upper, float(ref[1]), 1e-9)


def test_higher_confidence_gives_a_wider_interval_and_it_is_symmetric():
    a, b = ci(SAMPLE_A, 0.90), ci(SAMPLE_A, 0.99)
    assert b.half_width > a.half_width and a.lower > b.lower and a.upper < b.upper
    assert_close(a.mean - a.lower, a.upper - a.mean, 1e-12)


def test_interval_shrinks_with_n():
    x = np.random.default_rng(1).normal(size=400)
    assert ci(x, 0.95).half_width < ci(x[:25], 0.95).half_width


def test_zero_spread_gives_a_zero_width_interval():
    r = ci([5.0] * 6, 0.95)
    assert r.half_width == 0.0 and r.lower == r.upper == 5.0 and r.s == 0.0 and r.t_crit > 0


@pytest.mark.parametrize("bad", [0.0, 1.0, -0.1, 1.5, float("nan"), float("inf")])
def test_confidence_must_be_strictly_between_0_and_1(bad):
    with pytest.raises(ValueError):
        ci(SAMPLE_A, bad)


def test_n_below_two_is_insufficient():
    for v, found in (([], 0), ([3.0], 1)):
        with pytest.raises(InsufficientData) as e:
            ci(v)
        assert (e.value.extra["n_found"], e.value.extra["n_required"]) == (found, 2)


# ---- target and independence ----

def test_target_inside_is_null_without_a_target_and_inclusive_at_the_bounds():
    assert ci(SAMPLE_A, 0.95).target_inside is None and ci(SAMPLE_A, 0.95).target is None
    r = ci(SAMPLE_A, 0.95, target=13.0)
    assert r.target == 13.0 and r.target_inside is True
    assert ci(SAMPLE_A, 0.95, target=20.0).target_inside is False
    assert ci(SAMPLE_A, 0.95, target=12.0).target_inside is False
    low = ci(SAMPLE_A, 0.95).lower
    assert ci(SAMPLE_A, 0.95, target=low).target_inside is True


def test_autocorrelated_data_sets_the_warning_without_widening():
    x = walk(40)
    r = ci(x, 0.95)
    assert r.independence_warning is True
    assert_close(r.half_width, float(stats.t.ppf(0.975, 39)) * x.std(ddof=1) / math.sqrt(40), 1e-12)


def test_no_warning_for_independent_or_small_samples():
    assert ci(np.random.default_rng(11).normal(size=60)).independence_warning is False
    assert ci(walk(9)).independence_warning is False             # the check only starts at 10 readings
    assert ci(SAMPLE_A).independence_warning is False            # r1 < 0 below n = 30 does not warn


# ---- route ----

def get(monkeypatch, values, params=None, **overrides):
    fake = FakeRepo(monkeypatch, values=values)
    fake.parameter_overrides = overrides
    with TestClient(app) as c:
        return c.get(URL, params={**Q, **(params or {})})


def test_route_sample_a_default_confidence(monkeypatch):
    r = get(monkeypatch, SAMPLE_A)                           # confidence defaults to 0.95
    assert r.status_code == 200, r.text
    d, m = r.json()["data"], r.json()["meta"]
    assert set(d) == {"n", "df", "mean", "s", "t_crit", "half_width", "lower", "upper", "target", "target_inside",
                      "independence_warning", "note", "reason_code"}
    assert (d["n"], d["df"], d["target"], d["target_inside"], d["independence_warning"]) == (10, 9, None, None, False)
    assert_close(d["lower"], 12.3689, TOL)
    assert_close(d["upper"], 14.6311, TOL)
    assert (m["n_used"], m["n_excluded"], m["n_null"]) == (10, 0, 0)


def test_route_explicit_confidence_and_boundary(monkeypatch):
    d = get(monkeypatch, [10, 12], {"confidence": 0.95}).json()["data"]
    assert_close(d["lower"], -1.7062, TOL)
    assert_close(d["upper"], 23.7062, TOL)
    wide = get(monkeypatch, SAMPLE_A, {"confidence": 0.99}).json()["data"]
    assert wide["half_width"] > get(monkeypatch, SAMPLE_A, {"confidence": 0.9}).json()["data"]["half_width"]


def test_route_target_from_the_parameter(monkeypatch):
    d = get(monkeypatch, SAMPLE_A, TARGET=13.0).json()["data"]
    assert d["target"] == 13.0 and d["target_inside"] is True
    assert get(monkeypatch, SAMPLE_A, TARGET=20.0).json()["data"]["target_inside"] is False


def test_route_autocorrelated_series_warns(monkeypatch):
    assert get(monkeypatch, walk(40).tolist()).json()["data"]["independence_warning"] is True


@pytest.mark.parametrize("bad", ["0", "1", "-0.5", "1.2", "abc", "nan"])
def test_route_confidence_outside_0_1_is_400(monkeypatch, bad):
    r = get(monkeypatch, SAMPLE_A, {"confidence": bad})
    assert r.status_code == 400 and r.json()["code"] == "INVALID_INPUT"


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
        assert c.get("/api/v1/parameters/9/stats/mean-ci", params=Q).status_code == 404
        assert c.get(URL, params={**Q, "from": Q["to"], "to": Q["from"]}).status_code == 400
