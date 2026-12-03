import math

import numpy as np
import pytest
from fastapi.testclient import TestClient
from scipy import stats
from scipy.special import ndtr

from app.errors import InsufficientData
from app.main import app
from app.spc.basic_stats import (distribution_free_min_n, tolerance_factor_exact, tolerance_factor_howe,
                                 tolerance_interval as ti)
from tests.fakes import FakeRepo
from tests.fixtures import SAMPLE_A, SAMPLE_E
from tests.helpers import assert_close

TOL = 1e-3  # the TEST line's absolute tolerance
URL = "/api/v1/parameters/1/stats/tolerance-interval"
Q = {"from": "2026-01-01T00:00:00Z", "to": "2026-01-02T00:00:00Z", "machine_id": "M1", "product_id": "P1"}


# ---- pure function: the TEST line ----

def test_sample_a_howe():
    assert_close(stats.norm.ppf(0.995), 2.5758, TOL)
    assert_close(stats.chi2.ppf(0.05, 9), 3.3251, TOL)
    assert_close(2.5758 * math.sqrt(9 * 1.1 / 3.3251), 4.4446, TOL)
    r = ti(SAMPLE_A, 0.99, 0.95, method="howe", lsl=8.0, usl=19.0, is_one_sided=False)
    assert (r.n, r.k_method) == (10, "howe")
    assert_close(r.mean, 13.5, TOL)
    assert_close(r.s, 1.5811, TOL)
    assert_close(r.k, 4.4446, TOL)
    assert_close(r.k_howe, 4.4446, TOL)
    assert_close(r.k_exact, 4.4369, TOL)
    assert_close(r.lower, 6.4725, TOL)
    assert_close(r.upper, 20.5275, TOL)
    assert r.inside_spec is False                       # 6.47 < LSL 8 and 20.53 > USL 19


def test_sample_a_exact_is_the_default_below_30():
    r = ti(SAMPLE_A, 0.99, 0.95, lsl=8.0, usl=19.0)
    assert r.k_method == "exact_iso16269_6"
    assert_close(r.k, 4.4369, TOL)
    assert_close(r.k_howe, 4.4446, TOL)
    assert_close(r.lower, 13.5 - 4.4369 * math.sqrt(2.5), TOL)
    assert r.lower < 8 and r.inside_spec is False


def test_boundary_n_100_k_is_about_2_934():
    x = np.random.default_rng(0).normal(size=100)
    r = ti(x, 0.99, 0.95)
    assert r.k_method == "howe"                         # auto: Howe from n = 30
    assert_close(r.k, 2.934, TOL)
    assert_close(r.k_exact, 2.9356, 2e-3)


# ---- the factors ----

@pytest.mark.parametrize("n,expected", [(5, 6.598), (10, 4.4369), (29, 3.3733), (100, 2.9356), (1000, 2.6759)])
def test_exact_factor_known_values(n, expected):
    assert_close(tolerance_factor_exact(n, 0.99, 0.95), expected, 1e-3)


def test_exact_factor_agrees_with_a_simulation_of_its_definition():
    """Coverage >= P must happen with probability gamma when sigma and mu are unknown."""
    n, P, g = 10, 0.99, 0.95
    k = tolerance_factor_exact(n, P, g)
    rng = np.random.default_rng(1)
    x = rng.normal(0, 1, size=(20000, n))
    xbar, s = x.mean(axis=1), x.std(axis=1, ddof=1)
    coverage = ndtr(xbar + k * s) - ndtr(xbar - k * s)          # true (mu = 0, sigma = 1) coverage of each interval
    assert abs(float((coverage >= P).mean()) - g) < 0.01


def test_howe_is_close_to_exact_and_both_grow_with_coverage_and_confidence():
    for n in (10, 30, 200):
        assert abs(tolerance_factor_howe(n, 0.95, 0.95) - tolerance_factor_exact(n, 0.95, 0.95)) < 0.02 * n ** -0.2 + 0.02
    assert tolerance_factor_exact(10, 0.999, 0.95) > tolerance_factor_exact(10, 0.99, 0.95) > tolerance_factor_exact(10, 0.9, 0.95)
    assert tolerance_factor_exact(10, 0.99, 0.99) > tolerance_factor_exact(10, 0.99, 0.95)
    assert tolerance_factor_exact(10, 0.99, 0.95) > tolerance_factor_exact(100, 0.99, 0.95) > tolerance_factor_exact(10000, 0.99, 0.95)


def test_factor_tends_to_the_normal_quantile_for_huge_n():
    assert_close(tolerance_factor_exact(200000, 0.99, 0.95), float(stats.norm.ppf(0.995)), 0.01)


def test_distribution_free_minimum_n():
    assert distribution_free_min_n(0.99, 0.95) == 473
    assert distribution_free_min_n(0.95, 0.95) == 93
    assert distribution_free_min_n(0.99, 0.95) > distribution_free_min_n(0.95, 0.95)


# ---- method selection ----

def test_method_auto_howe_and_exact():
    x = np.random.default_rng(3).normal(size=40)
    assert ti(x).k_method == "howe" and ti(x[:29]).k_method == "exact_iso16269_6"
    assert ti(x, method="exact").k_method == "exact_iso16269_6" and ti(x[:10], method="howe").k_method == "howe"
    r = ti(x[:12], method="howe")
    assert r.k == r.k_howe and r.k_exact != r.k_howe                       # both always present


def test_invalid_arguments():
    for bad in (0.0, 1.0, -0.2, 1.5, float("nan")):
        with pytest.raises(ValueError):
            ti(SAMPLE_A, coverage=bad)
        with pytest.raises(ValueError):
            ti(SAMPLE_A, confidence=bad)
    with pytest.raises(ValueError):
        ti(SAMPLE_A, method="other")


def test_n_below_five_is_insufficient():
    for v, found in (([], 0), ([1.0], 1), ([1.0, 2.0, 3.0], 3), ([1.0, 2.0, 3.0, 4.0], 4)):
        with pytest.raises(InsufficientData) as e:
            ti(v)
        assert (e.value.extra["n_found"], e.value.extra["n_required"]) == (found, 5)
    assert ti([1.0, 2.0, 3.0, 4.0, 5.0]).n == 5


# ---- spec comparison ----

def test_inside_spec_when_the_interval_fits():
    r = ti(SAMPLE_A, lsl=-10.0, usl=40.0, is_one_sided=False)
    assert r.inside_spec is True
    assert ti(SAMPLE_A, lsl=-10.0, usl=19.0).inside_spec is False          # upper limit too tight
    assert ti(SAMPLE_A, lsl=8.0, usl=40.0).inside_spec is False            # lower limit too tight


@pytest.mark.parametrize("lsl,usl,one,reason", [
    (8.0, 19.0, True, "ONE_SIDED_SPEC"), (None, 19.0, False, "SPEC_LIMITS_MISSING"), (8.0, None, None, "SPEC_LIMITS_MISSING"),
    (None, None, None, "SPEC_LIMITS_MISSING"), (19.0, 8.0, False, "INVALID_SPEC_LIMITS"),
])
def test_inside_spec_is_null_with_a_reason(lsl, usl, one, reason):
    r = ti(SAMPLE_A, lsl=lsl, usl=usl, is_one_sided=one)
    assert r.inside_spec is None and r.reason_code == reason
    assert r.lower < r.upper                                                # the interval itself is still returned


def test_zero_spread():
    r = ti([5.0] * 6, lsl=4.0, usl=6.0)
    assert r.s == 0.0 and r.lower == r.upper == 5.0 and r.inside_spec is True and r.normality_warning is False


# ---- normality and the distribution-free offer ----

def test_normality_warning_and_distribution_free_flag():
    assert ti(SAMPLE_E).normality_warning is True and ti(SAMPLE_E).distribution_free_available is False   # n = 9 < 473
    assert ti(SAMPLE_A).normality_warning is False
    normal = np.random.default_rng(4).normal(size=600)
    assert ti(normal).normality_warning is False and ti(normal).distribution_free_available is False
    skewed = np.random.default_rng(5).exponential(size=600)
    r = ti(skewed)
    assert r.normality_warning is True and r.distribution_free_available is True
    assert ti(skewed[:300]).distribution_free_available is False             # non-normal but n < 473
    assert ti(skewed, coverage=0.95).distribution_free_available is True      # minimum for P = 0.95 is 93


# ---- route ----

def get(monkeypatch, values, params=None, **overrides):
    fake = FakeRepo(monkeypatch, values=values)
    fake.parameter_overrides = overrides
    with TestClient(app) as c:
        return c.get(URL, params={**Q, **(params or {})})


def test_route_sample_a_howe_with_spec(monkeypatch):
    r = get(monkeypatch, SAMPLE_A, {"method": "howe", "coverage": 0.99, "confidence": 0.95}, LSL=8.0, USL=19.0, IS_ONE_SIDED=False)
    assert r.status_code == 200, r.text
    d, m = r.json()["data"], r.json()["meta"]
    assert set(d) == {"n", "mean", "s", "k", "k_method", "k_howe", "k_exact", "lower", "upper", "lsl", "usl", "inside_spec",
                      "reason_code", "normality_warning", "distribution_free_available", "method_fallback", "distribution_free_min_n"}
    assert d["k_method"] == "howe" and d["n"] == 10 and d["inside_spec"] is False and d["reason_code"] is None
    assert_close(d["k"], 4.4446, TOL)
    assert_close(d["lower"], 6.4725, TOL)
    assert_close(d["upper"], 20.5275, TOL)
    assert (d["lsl"], d["usl"]) == (8.0, 19.0)
    assert (m["n_used"], m["n_excluded"], m["n_null"]) == (10, 0, 0)


def test_route_defaults_are_099_095_and_auto(monkeypatch):
    d = get(monkeypatch, SAMPLE_A, LSL=None, USL=None).json()["data"]          # the fake parameter's default limits are 1 and 9
    assert d["k_method"] == "exact_iso16269_6"
    assert_close(d["k"], 4.4369, TOL)
    assert d["inside_spec"] is None and d["reason_code"] == "SPEC_LIMITS_MISSING"
    wide = get(monkeypatch, SAMPLE_A, {"coverage": 0.999}, LSL=None, USL=None).json()["data"]
    assert wide["k"] > d["k"]


def test_route_one_sided_spec(monkeypatch):
    d = get(monkeypatch, SAMPLE_A, LSL=8.0, USL=None, IS_ONE_SIDED=True).json()["data"]
    assert d["inside_spec"] is None and d["reason_code"] == "ONE_SIDED_SPEC" and d["lsl"] == 8.0 and d["usl"] is None


def test_route_n_100_boundary(monkeypatch):
    d = get(monkeypatch, np.random.default_rng(0).normal(size=100).tolist()).json()["data"]
    assert d["k_method"] == "howe" and abs(d["k"] - 2.934) < TOL


@pytest.mark.parametrize("params", [{"coverage": 0}, {"coverage": 1}, {"confidence": 1.2}, {"confidence": "x"},
                                    {"coverage": "nan"}, {"method": "other"}])
def test_route_bad_arguments_are_400(monkeypatch, params):
    r = get(monkeypatch, SAMPLE_A, params)
    assert r.status_code == 400 and r.json()["code"] == "INVALID_INPUT"


def test_route_n_below_five_is_422(monkeypatch):
    r = get(monkeypatch, [1.0, 2.0, 3.0, 4.0])
    assert r.status_code == 422 and (r.json()["n_found"], r.json()["n_required"]) == (4, 5)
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
        assert c.get("/api/v1/parameters/9/stats/tolerance-interval", params=Q).status_code == 404
        assert c.get(URL, params={**Q, "from": Q["to"], "to": Q["from"]}).status_code == 400
