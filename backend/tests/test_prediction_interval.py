import math

import numpy as np
import pytest
from fastapi.testclient import TestClient
from scipy import stats

from app.errors import InsufficientData
from app.main import app
from app.spc.basic_stats import confidence_interval_for_the_mean, prediction_interval as pi
from tests.fakes import FakeRepo
from tests.fixtures import SAMPLE_A, SAMPLE_E
from tests.helpers import assert_close

TOL = 1e-4  # the TEST line's absolute tolerance
URL = "/api/v1/parameters/1/stats/prediction-interval"
Q = {"from": "2026-01-01T00:00:00Z", "to": "2026-01-02T00:00:00Z", "machine_id": "M1", "product_id": "P1"}


# ---- pure function: the TEST line ----

def test_sample_a_95_percent():
    r = pi(SAMPLE_A, 0.95)
    assert (r.n, r.df) == (10, 9)
    assert_close(r.t_crit, 2.2622, TOL)
    assert_close(r.s, 1.5811, TOL)
    assert_close(math.sqrt(1.1), 1.0488, TOL)
    assert_close(r.half_width, 3.7514, TOL)
    assert_close(r.lower, 9.7486, TOL)
    assert_close(r.upper, 17.2514, TOL)
    assert_close(r.half_width, r.t_crit * r.s * math.sqrt(1 + 1 / 10), 1e-12)


def test_boundary_two_readings():
    r = pi([10, 12], 0.95)
    assert_close(r.half_width, 22.0078, TOL)
    assert_close(12.7062 * 1.4142 * math.sqrt(1.5), 22.0078, 1e-3)      # the TEST line's inputs are rounded to 4 decimals
    assert_close(r.lower, -11.0078, TOL)
    assert_close(r.upper, 33.0078, TOL)


# ---- the method ----

@pytest.mark.parametrize("conf", [0.8, 0.9, 0.95, 0.99])
def test_matches_scipy(conf):
    x = SAMPLE_E
    r = pi(x, conf)
    ref = stats.t.interval(conf, 8, loc=x.mean(), scale=x.std(ddof=1) * math.sqrt(1 + 1 / 9))
    assert_close(r.lower, float(ref[0]), 1e-9)
    assert_close(r.upper, float(ref[1]), 1e-9)


def test_prediction_interval_is_wider_than_the_mean_interval_by_sqrt_n_plus_1():
    r, c = pi(SAMPLE_A, 0.95), confidence_interval_for_the_mean(SAMPLE_A, 0.95)
    assert r.half_width > c.half_width
    assert_close(r.half_width / c.half_width, math.sqrt(11), 1e-9)          # sqrt(1 + 1/n) / (1/sqrt(n)) = sqrt(n + 1)


def test_wider_with_confidence_and_it_does_not_vanish_with_n():
    assert pi(SAMPLE_A, 0.99).half_width > pi(SAMPLE_A, 0.90).half_width
    x = np.random.default_rng(1).normal(size=20000)
    assert pi(x, 0.95).half_width > 1.9 * x.std(ddof=1)                      # tends to 1.96 s, not to 0


def test_covers_the_next_reading_with_the_stated_confidence():
    rng = np.random.default_rng(0)
    hits = 0
    for _ in range(3000):
        x = rng.normal(5, 2, size=15)
        r = pi(x, 0.95)
        hits += r.lower <= rng.normal(5, 2) <= r.upper
    assert 0.93 < hits / 3000 < 0.97


def test_zero_spread_gives_a_zero_width_band():
    r = pi([5.0] * 6, 0.95)
    assert r.half_width == 0.0 and r.lower == r.upper == 5.0 and r.normality_warning is False


@pytest.mark.parametrize("bad", [0.0, 1.0, -0.2, 1.4, float("nan"), float("inf")])
def test_confidence_must_be_strictly_between_0_and_1(bad):
    with pytest.raises(ValueError):
        pi(SAMPLE_A, bad)


def test_n_below_two_is_insufficient():
    for v, found in (([], 0), ([3.0], 1)):
        with pytest.raises(InsufficientData) as e:
            pi(v)
        assert (e.value.extra["n_found"], e.value.extra["n_required"]) == (found, 2)


# ---- spec, normality, stability gate ----

def test_inside_spec():
    assert pi(SAMPLE_A, 0.95, 0.0, 30.0, False).inside_spec is True
    assert pi(SAMPLE_A, 0.95, 10.0, 30.0, False).inside_spec is False        # lower 9.7486 < 10
    assert pi(SAMPLE_A, 0.95, 0.0, 17.0, False).inside_spec is False         # upper 17.2514 > 17


@pytest.mark.parametrize("lsl,usl,one,reason", [
    (8.0, 19.0, True, "ONE_SIDED_SPEC"), (None, 19.0, False, "SPEC_LIMITS_MISSING"), (None, None, None, "SPEC_LIMITS_MISSING"),
    (19.0, 8.0, False, "INVALID_SPEC_LIMITS"),
])
def test_inside_spec_null_with_reason(lsl, usl, one, reason):
    r = pi(SAMPLE_A, 0.95, lsl, usl, one)
    assert r.inside_spec is None and r.reason_code == reason and r.lower < r.upper


def test_normality_warning():
    assert pi(SAMPLE_E).normality_warning is True                              # Shapiro p = 0.015
    assert pi(SAMPLE_A).normality_warning is False
    assert pi([10, 12]).normality_warning is False                             # the test needs 3 readings
    assert pi(np.random.default_rng(2).exponential(size=80)).normality_warning is True


def test_stability_gate_is_filled_by_the_service_not_the_pure_function():
    assert pi(SAMPLE_A).stability_gate is None


# ---- route ----

def get(monkeypatch, values, params=None, **overrides):
    fake = FakeRepo(monkeypatch, values=values)
    fake.parameter_overrides = overrides
    with TestClient(app) as c:
        return c.get(URL, params={**Q, **(params or {})})


def test_route_sample_a(monkeypatch):
    r = get(monkeypatch, SAMPLE_A, {"confidence": 0.95}, LSL=0.0, USL=30.0, IS_ONE_SIDED=False)
    assert r.status_code == 200, r.text
    d, m = r.json()["data"], r.json()["meta"]
    assert set(d) == {"n", "df", "mean", "s", "t_crit", "half_width", "lower", "upper", "inside_spec", "reason_code",
                      "normality_warning", "stability_gate", "label", "stability_result"}
    assert (d["n"], d["df"], d["inside_spec"], d["reason_code"], d["normality_warning"], d["stability_gate"]) == \
        (10, 9, True, None, False, "unknown")
    assert_close(d["half_width"], 3.7514, TOL)
    assert_close(d["lower"], 9.7486, TOL)
    assert_close(d["upper"], 17.2514, TOL)
    assert (m["n_used"], m["n_excluded"], m["n_null"]) == (10, 0, 0)


def test_route_default_confidence_boundary_and_specs(monkeypatch):
    d = get(monkeypatch, [10, 12]).json()["data"]                              # default confidence 0.95
    assert_close(d["lower"], -11.0078, TOL)
    assert_close(d["upper"], 33.0078, TOL)
    assert d["inside_spec"] is False                                           # the fake parameter's limits are 1 and 9
    d = get(monkeypatch, SAMPLE_A, LSL=None, USL=None).json()["data"]
    assert d["inside_spec"] is None and d["reason_code"] == "SPEC_LIMITS_MISSING"
    d = get(monkeypatch, SAMPLE_A, LSL=8.0, USL=None, IS_ONE_SIDED=True).json()["data"]
    assert d["inside_spec"] is None and d["reason_code"] == "ONE_SIDED_SPEC"


def test_route_normality_warning(monkeypatch):
    assert get(monkeypatch, SAMPLE_E).json()["data"]["normality_warning"] is True


@pytest.mark.parametrize("bad", ["0", "1", "-1", "2", "abc", "nan"])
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
        assert c.get("/api/v1/parameters/9/stats/prediction-interval", params=Q).status_code == 404
        assert c.get(URL, params={**Q, "from": Q["to"], "to": Q["from"]}).status_code == 400
