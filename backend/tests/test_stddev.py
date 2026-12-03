import math

import numpy as np
import pytest
from fastapi.testclient import TestClient
from scipy.special import gammaln

from app.errors import InsufficientData
from app.main import app
from app.spc import constants
from app.spc.basic_stats import sample_standard_deviation, standard_deviation_summary
from tests.fakes import FakeRepo
from tests.fixtures import SAMPLE_A, SAMPLE_C
from tests.helpers import assert_close

TOL = 1e-6  # the TEST line's absolute tolerance
URL = "/api/v1/parameters/1/stats/stddev"
Q = {"from": "2026-01-01T00:00:00Z", "to": "2026-01-02T00:00:00Z", "machine_id": "M1", "product_id": "P1"}
SPEC_8_19 = {"LSL": 8.0, "USL": 19.0, "IS_ONE_SIDED": False}


def get(monkeypatch, values, params=None, **overrides):
    fake = FakeRepo(monkeypatch, values=values)
    fake.parameter_overrides = overrides
    with TestClient(app) as c:
        return c.get(URL, params={**Q, **(params or {})}), fake


# ---- pure function: the TEST line ----
# The TEST line quotes 4-decimal displays (1.5811, 9.4868, 0.8624, 1.4142); the exact values are checked at 1e-6
# and the displays at 4 decimals.

def test_sample_a_s_six_s_and_ratio():
    assert_close(sample_standard_deviation(SAMPLE_A) ** 2, 2.5, TOL)
    r = standard_deviation_summary(SAMPLE_A, 8.0, 19.0, False)
    assert_close(r.s, math.sqrt(2.5), TOL) and round(r.s, 4) == 1.5811
    assert_close(r.six_s, 6 * math.sqrt(2.5), TOL) and round(r.six_s, 4) == 9.4868
    assert r.tolerance == 11.0
    assert_close(r.six_s_over_tolerance, 6 * math.sqrt(2.5) / 11, TOL) and round(r.six_s_over_tolerance, 4) == 0.8624
    assert r.n == 10 and r.low_confidence is True


def test_boundary_two_readings():
    s = sample_standard_deviation([10, 12])
    assert_close(s, math.sqrt(2), TOL) and round(s, 4) == 1.4142


# ---- edge cases ----

def test_n_below_two_is_insufficient():
    for v, found in (([], 0), ([3.0], 1)):
        with pytest.raises(InsufficientData) as e:
            sample_standard_deviation(v)
        assert (e.value.extra["n_found"], e.value.extra["n_required"]) == (found, 2)


def test_identical_readings_s_zero_ratio_null_not_infinite():
    r = standard_deviation_summary([5, 5, 5, 5], 8.0, 19.0, False)
    assert r.s == 0.0 and r.six_s == 0.0 and r.unbiased == 0.0
    assert r.six_s_over_tolerance is None and r.six_s_over_tolerance_reason_code == "ZERO_VARIANCE"


@pytest.mark.parametrize("lsl,usl,one,reason", [
    (8.0, 19.0, True, "ONE_SIDED_SPEC"),
    (None, 19.0, False, "SPEC_LIMITS_MISSING"),
    (8.0, None, False, "SPEC_LIMITS_MISSING"),
    (None, None, None, "SPEC_LIMITS_MISSING"),
    (19.0, 8.0, False, "INVALID_SPEC_LIMITS"),
    (8.0, 8.0, False, "INVALID_SPEC_LIMITS"),
    (8.0, float("inf"), False, "INVALID_SPEC_LIMITS"),
])
def test_tolerance_and_ratio_are_null_with_a_reason(lsl, usl, one, reason):
    r = standard_deviation_summary(SAMPLE_A, lsl, usl, one)
    assert r.tolerance is None and r.six_s_over_tolerance is None
    assert (r.tolerance_reason_code, r.six_s_over_tolerance_reason_code) == (reason, reason)
    assert r.s > 0                                   # s itself is still reported


def test_reason_codes_are_null_when_values_exist():
    r = standard_deviation_summary(SAMPLE_A, 8.0, 19.0, False)
    assert r.tolerance_reason_code is None and r.six_s_over_tolerance_reason_code is None


@pytest.mark.parametrize("n,low", [(2, True), (29, True), (30, False), (31, False)])
def test_low_confidence_below_30(n, low):
    x = np.random.default_rng(n).normal(size=n)
    assert standard_deviation_summary(x, None, None, None).low_confidence is low


@pytest.mark.parametrize("n", [2, 5, 25, 26, 40, 200])
def test_unbiased_is_s_over_exact_c4_for_any_n(n):
    x = np.random.default_rng(n).normal(size=n)
    s = sample_standard_deviation(x)
    exact = math.sqrt(2 / (n - 1)) * math.exp(gammaln(n / 2) - gammaln((n - 1) / 2))
    assert_close(standard_deviation_summary(x, None, None, None).unbiased, s / exact, 1e-12)
    if n <= 25:
        assert_close(exact, constants.c4(n), 1e-12)          # same formula as the table


def test_plain_s_is_not_divided_by_c4():
    r = standard_deviation_summary(SAMPLE_C, None, None, None)
    assert_close(r.s, float(np.std(SAMPLE_C, ddof=1)), 1e-12) and r.unbiased > r.s


def test_large_offset_small_spread():
    x = 1_000_000.0 + np.array([-0.001, 0.0, 0.001])
    assert_close(sample_standard_deviation(x), 1e-3, 1e-9)


def test_c4_exact_validates():
    for bad in (1, 0, 2.5, True, "3"):
        with pytest.raises(ValueError):
            constants.c4_exact(bad)


# ---- route ----

def test_route_sample_a(monkeypatch):
    r, _ = get(monkeypatch, SAMPLE_A, {"include_unbiased": "true"}, **SPEC_8_19)
    assert r.status_code == 200, r.text
    d, m = r.json()["data"], r.json()["meta"]
    assert d["n"] == 10 and d["low_confidence"] is True and d["tolerance"] == 11.0
    assert_close(d["s"], math.sqrt(2.5), TOL)
    assert round(d["six_s"], 4) == 9.4868 and round(d["six_s_over_tolerance"], 4) == 0.8624
    assert d["tolerance_reason_code"] is None and d["six_s_over_tolerance_reason_code"] is None
    assert_close(d["unbiased"], d["s"] / constants.c4(10), 1e-12)
    assert set(d) == {"n", "s", "six_s", "tolerance", "tolerance_reason_code", "six_s_over_tolerance",
                      "six_s_over_tolerance_reason_code", "low_confidence", "unbiased"}
    assert (m["n_used"], m["n_excluded"], m["n_null"]) == (10, 0, 0)


def test_route_two_readings(monkeypatch):
    r, _ = get(monkeypatch, [10, 12], **SPEC_8_19)
    assert round(r.json()["data"]["s"], 4) == 1.4142


def test_route_one_sided_and_missing_specs(monkeypatch):
    d = get(monkeypatch, SAMPLE_A, LSL=8.0, USL=None, IS_ONE_SIDED=True)[0].json()["data"]
    assert d["tolerance"] is None and d["six_s_over_tolerance"] is None
    assert d["tolerance_reason_code"] == "ONE_SIDED_SPEC" and d["s"] is not None
    d = get(monkeypatch, SAMPLE_A, LSL=None, USL=None, IS_ONE_SIDED=False)[0].json()["data"]
    assert d["tolerance_reason_code"] == "SPEC_LIMITS_MISSING"


def test_route_zero_spread(monkeypatch):
    d = get(monkeypatch, [5, 5, 5], **SPEC_8_19)[0].json()["data"]
    assert (d["s"], d["six_s"], d["six_s_over_tolerance"]) == (0.0, 0.0, None)
    assert d["six_s_over_tolerance_reason_code"] == "ZERO_VARIANCE"


def test_route_n_below_two_is_422(monkeypatch):
    r, _ = get(monkeypatch, [7.0])
    assert r.status_code == 422 and (r.json()["n_found"], r.json()["n_required"]) == (1, 2)
    assert get(monkeypatch, [])[0].status_code == 422


@pytest.mark.parametrize("missing", ["machine_id", "product_id"])
def test_machine_and_product_are_required(monkeypatch, missing):
    FakeRepo(monkeypatch, values=SAMPLE_A)
    with TestClient(app) as c:
        r = c.get(URL, params={k: v for k, v in Q.items() if k != missing})
    assert r.status_code == 400 and missing in r.json()["detail"]


def test_route_errors(monkeypatch):
    FakeRepo(monkeypatch, values=SAMPLE_A)
    with TestClient(app) as c:
        assert c.get("/api/v1/parameters/9/stats/stddev", params=Q).status_code == 404
        assert c.get(URL, params={**Q, "from": Q["to"], "to": Q["from"]}).status_code == 400
