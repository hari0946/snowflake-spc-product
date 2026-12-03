import math

import numpy as np
import pytest
from fastapi.testclient import TestClient
from scipy import stats

from app.errors import InsufficientData
from app.main import app
from app.spc.basic_stats import confidence_interval_for_the_standard_deviation as sci
from tests.fakes import FakeRepo
from tests.fixtures import SAMPLE_A, SAMPLE_E
from tests.helpers import assert_close

TOL = 1e-3  # the TEST line's absolute tolerance
URL = "/api/v1/parameters/1/stats/sigma-ci"
Q = {"from": "2026-01-01T00:00:00Z", "to": "2026-01-02T00:00:00Z", "machine_id": "M1", "product_id": "P1"}


# ---- pure function: the TEST line ----

def test_sample_a_95_percent():
    r = sci(SAMPLE_A, 0.95)
    assert (r.n, r.df) == (10, 9)
    assert_close(r.s ** 2, 2.5, 1e-9)
    assert_close(9 * r.s ** 2, 22.5, 1e-9)
    assert_close(r.chi2_upper, 19.0228, TOL)
    assert_close(r.chi2_lower, 2.7004, TOL)
    assert_close(r.lower, 1.0876, TOL)
    assert_close(r.upper, 2.8865, TOL)
    assert_close(r.lower, math.sqrt(22.5 / r.chi2_upper), 1e-12)
    assert_close(r.upper, math.sqrt(22.5 / r.chi2_lower), 1e-12)
    assert r.reason_code is None


def test_boundary_two_readings():
    r = sci([10, 12], 0.95)
    assert r.df == 1
    assert_close(r.s, 1.4142, TOL)
    assert_close(r.chi2_upper, 5.0239, TOL)
    assert_close(r.chi2_lower, 0.000982, 1e-6)
    assert_close(r.lower, 0.6310, TOL)
    assert_close(r.upper, 45.1278, TOL)        # the TEST value uses the rounded chi2 0.000982
    assert_close(r.upper, math.sqrt(2.0 / float(stats.chi2.ppf(0.025, 1))), 1e-9)


# ---- the method ----

@pytest.mark.parametrize("conf", [0.8, 0.9, 0.95, 0.99])
def test_quantiles_come_from_scipy_chi2_ppf(conf):
    r = sci(SAMPLE_E, conf)
    a = 1 - conf
    assert_close(r.chi2_upper, float(stats.chi2.ppf(1 - a / 2, 8)), 1e-12)
    assert_close(r.chi2_lower, float(stats.chi2.ppf(a / 2, 8)), 1e-12)
    ss = 8 * float(np.var(SAMPLE_E, ddof=1))
    assert_close(r.lower, math.sqrt(ss / r.chi2_upper), 1e-12)
    assert_close(r.upper, math.sqrt(ss / r.chi2_lower), 1e-12)


def test_interval_contains_s_and_is_not_symmetric():
    r = sci(SAMPLE_A, 0.95)
    assert r.lower < r.s < r.upper
    assert abs((r.s - r.lower) - (r.upper - r.s)) > 0.1                       # clearly asymmetric about s
    assert_close(r.upper_over_lower, r.upper / r.lower, 1e-12)


def test_higher_confidence_is_wider_and_more_data_is_narrower():
    a, b = sci(SAMPLE_A, 0.90), sci(SAMPLE_A, 0.99)
    assert b.lower < a.lower and b.upper > a.upper
    x = np.random.default_rng(1).normal(size=400)
    assert sci(x).upper_over_lower < sci(x[:12]).upper_over_lower


def test_coverage_is_close_to_nominal_for_normal_data():
    rng = np.random.default_rng(0)
    hits = 0
    for _ in range(800):
        r = sci(rng.normal(0, 3.0, size=12), 0.95)
        hits += r.lower <= 3.0 <= r.upper
    assert 0.92 < hits / 800 < 0.98


def test_zero_variance():
    r = sci([5.0] * 6, 0.95)
    assert (r.s, r.lower, r.upper) == (0.0, 0.0, 0.0)
    assert r.upper_over_lower is None and r.reason_code == "ZERO_VARIANCE" and r.normality_warning is False
    assert r.chi2_upper > r.chi2_lower > 0


@pytest.mark.parametrize("bad", [0.0, 1.0, -0.2, 1.1, float("nan"), float("inf")])
def test_confidence_must_be_strictly_between_0_and_1(bad):
    with pytest.raises(ValueError):
        sci(SAMPLE_A, bad)


def test_n_below_two_is_insufficient():
    for v, found in (([], 0), ([3.0], 1)):
        with pytest.raises(InsufficientData) as e:
            sci(v)
        assert (e.value.extra["n_found"], e.value.extra["n_required"]) == (found, 2)


# ---- normality warning (Shapiro-Wilk p < 0.05) ----

def test_normality_warning_for_clearly_non_normal_data():
    assert sci(SAMPLE_E).normality_warning is True                                    # Shapiro p = 0.015
    assert sci(np.random.default_rng(2).exponential(size=80)).normality_warning is True


def test_no_normality_warning_for_normal_data_or_when_the_test_cannot_run():
    assert sci(np.random.default_rng(3).normal(size=80)).normality_warning is False
    assert sci(SAMPLE_A).normality_warning is False                                   # Shapiro p = 0.7
    assert sci([10, 12]).normality_warning is False                                   # n = 2: the test needs 3 readings
    assert sci([5.0, 5.0, 5.0]).normality_warning is False                            # no spread


# ---- route ----

def get(monkeypatch, values, params=None):
    FakeRepo(monkeypatch, values=values)
    with TestClient(app) as c:
        return c.get(URL, params={**Q, **(params or {})})


def test_route_sample_a_default_confidence(monkeypatch):
    r = get(monkeypatch, SAMPLE_A)
    assert r.status_code == 200, r.text
    d, m = r.json()["data"], r.json()["meta"]
    assert set(d) == {"n", "df", "s", "chi2_upper", "chi2_lower", "lower", "upper", "upper_over_lower",
                      "normality_warning", "reason_code", "note"}
    assert (d["n"], d["df"], d["normality_warning"], d["reason_code"]) == (10, 9, False, None)
    assert_close(d["lower"], 1.0876, TOL)
    assert_close(d["upper"], 2.8865, TOL)
    assert_close(d["chi2_upper"], 19.0228, TOL)
    assert (m["n_used"], m["n_excluded"], m["n_null"]) == (10, 0, 0)


def test_route_boundary_zero_variance_and_warning(monkeypatch):
    d = get(monkeypatch, [10, 12], {"confidence": 0.95}).json()["data"]
    assert_close(d["lower"], 0.6310, TOL)
    z = get(monkeypatch, [4, 4, 4, 4]).json()["data"]
    assert (z["lower"], z["upper"], z["upper_over_lower"], z["reason_code"]) == (0.0, 0.0, None, "ZERO_VARIANCE")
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
        assert c.get("/api/v1/parameters/9/stats/sigma-ci", params=Q).status_code == 404
        assert c.get(URL, params={**Q, "from": Q["to"], "to": Q["from"]}).status_code == 400
