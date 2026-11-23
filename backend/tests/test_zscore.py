import math

import numpy as np
import pytest
from fastapi.testclient import TestClient
from scipy import stats

from app.errors import InsufficientData
from app.main import app
from app.spc.basic_stats import descriptive_reference, z_score
from tests.fakes import FakeRepo, chart_row
from tests.fixtures import SAMPLE_A
from tests.helpers import assert_close

TOL = 1e-4  # the TEST line's absolute tolerance
URL = "/api/v1/parameters/1/zscores"
W = {"from": "2026-01-01T00:00:00Z", "to": "2026-01-02T00:00:00Z", "machine_id": "M1", "product_id": "P1"}
S_A = math.sqrt(2.5)                       # sample standard deviation of Sample A (1.5811)


def limit_row(lid, valid_from, valid_to=None, cl=13.5, sigma=S_A, chart_id=10):
    return {"LIMIT_ID": lid, "CHART_ID": chart_id, "CL": cl, "UCL": cl + 3 * sigma, "LCL": cl - 3 * sigma, "SIGMA": sigma,
            "SIGMA_METHOD": "mr", "N_POINTS": 10, "LIMIT_SOURCE": "BASELINE", "VALID_FROM": valid_from, "VALID_TO": valid_to,
            "LOCKED_BY": "a", "LOCKED_AT": "2026-01-01", "CONSTANTS_VERSION": None, "SOURCE_QUERY_ID": "q"}


def get(monkeypatch, values, params, limits=None, chart=None):
    FakeRepo(monkeypatch, values=values, chart=chart_row() if chart is None else chart, limits=limits)
    with TestClient(app) as c:
        return c.get(URL, params={**W, **params})


# ---- pure function: the TEST line ----

def test_reference_sample_a_new_reading_17():
    mean, s = descriptive_reference(SAMPLE_A)
    assert_close(mean, 13.5, TOL)
    assert_close(s, 1.5811, TOL)
    assert_close(z_score(17, 13.5, S_A), 3.5 / S_A, 1e-12)
    assert_close(z_score(17, 13.5, 1.5811), 2.2136, TOL)


def test_boundary_reading_equal_to_the_mean_and_zero_sigma():
    assert z_score(13.5, 13.5, S_A) == 0.0 and str(z_score(13.5, 13.5, S_A)) == "0.0"
    assert z_score(13.5, 13.5, 0.0) is None and z_score(99.0, 13.5, 0.0) is None
    assert z_score([1.0, 2.0], 1.5, 0.0) == [None, None]


# ---- the function ----

def test_sign_and_many_readings():
    assert z_score([10.0, 13.5, 17.0], 13.5, S_A) == [pytest.approx(-3.5 / S_A), 0.0, pytest.approx(3.5 / S_A)]
    assert z_score(10.0, 13.5, S_A) < 0 < z_score(17.0, 13.5, S_A)


def test_descriptive_matches_scipy_zscore_with_ddof_1():
    x = np.random.default_rng(3).normal(size=25)
    mean, s = descriptive_reference(x)
    assert_close(max(abs(a - b) for a, b in zip(z_score(x, mean, s), stats.zscore(x, ddof=1))), 0.0, 1e-12)


def test_a_reading_cannot_exceed_n_minus_1_over_root_n_in_descriptive_mode():
    for n in (3, 10, 50):
        x = np.array([0.0] * (n - 1) + [1.0])
        mean, s = descriptive_reference(x)
        zmax = max(z_score(x, mean, s))
        assert_close(zmax, (n - 1) / math.sqrt(n), 1e-9)
    assert round(9 / math.sqrt(10), 3) == 2.846                                    # the figure in the spec for n = 10
    rng = np.random.default_rng(5)
    for _ in range(50):
        x = rng.standard_cauchy(size=10)
        mean, s = descriptive_reference(x)
        assert max(abs(v) for v in z_score(x, mean, s)) <= 9 / math.sqrt(10) + 1e-9


def test_descriptive_reference_needs_two_readings():
    for v, found in (([], 0), ([3.0], 1)):
        with pytest.raises(InsufficientData) as e:
            descriptive_reference(v)
        assert (e.value.extra["n_found"], e.value.extra["n_required"]) == (found, 2)


@pytest.mark.parametrize("args", [(float("nan"), 0.0, 1.0), (1.0, float("inf"), 1.0), (1.0, 0.0, -1.0), (1.0, 0.0, float("nan"))])
def test_invalid_arguments(args):
    with pytest.raises(ValueError):
        z_score(*args)


# ---- route: baseline ----

def test_route_baseline_scores_against_the_frozen_limits(monkeypatch):
    r = get(monkeypatch, [17, 13.5, 10], {"mode": "baseline", "chart_id": 10}, limits=[limit_row(1, "2026-01-01")])
    assert r.status_code == 200, r.text
    d, m = r.json()["data"], r.json()["meta"]
    assert d["mode"] == "baseline" and d["mean"] == 13.5
    assert_close(d["sigma"], S_A, 1e-12) and d["reason_code"] is None
    assert [p["value"] for p in d["points"]] == [17.0, 13.5, 10.0]
    assert [p["measurement_id"] for p in d["points"]] == [1000, 1001, 1002]
    assert d["points"][0]["measured_at"] == "2026-01-01T00:00:00.000000Z"
    assert_close(d["points"][0]["z"], 2.2136, TOL) and d["points"][1]["z"] == 0.0
    assert_close(d["points"][2]["z"], -2.2136, TOL)
    assert set(d["points"][0]) == {"measurement_id", "measured_at", "value", "z"}
    assert (m["n_used"], m["n_excluded"], m["n_null"]) == (3, 0, 0)


def test_route_baseline_uses_the_row_valid_at_the_window_end(monkeypatch):
    rows = [limit_row(1, "2025-12-01", "2026-01-01 12:00", cl=10.0, sigma=2.0),
            limit_row(2, "2026-01-01 12:00", None, cl=20.0, sigma=4.0)]
    d = get(monkeypatch, [12], {"mode": "baseline", "chart_id": 10}, limits=rows).json()["data"]       # window ends 2026-01-02
    assert (d["mean"], d["sigma"]) == (20.0, 4.0) and d["points"][0]["z"] == -2.0
    early = {"to": "2026-01-01T06:00:00Z"}                                                           # a past window
    d = get(monkeypatch, [12], {"mode": "baseline", "chart_id": 10, **early}, limits=rows).json()["data"]
    assert (d["mean"], d["sigma"]) == (10.0, 2.0) and d["points"][0]["z"] == 1.0


def test_route_baseline_errors(monkeypatch):
    row = [limit_row(1, "2026-01-01")]
    r = get(monkeypatch, [1.0], {"mode": "baseline"}, limits=row)
    assert r.status_code == 400 and "chart_id" in r.json()["detail"]
    r = get(monkeypatch, [1.0], {"mode": "baseline", "chart_id": 99}, limits=row)
    assert r.status_code == 404 and r.json()["code"] == "CHART_NOT_FOUND"
    r = get(monkeypatch, [1.0], {"mode": "baseline", "chart_id": 10}, limits=row, chart=chart_row(PARAM_ID=2))
    assert r.status_code == 404 and r.json()["code"] == "CHART_NOT_FOUND"          # the chart belongs to another parameter
    r = get(monkeypatch, [1.0], {"mode": "baseline", "chart_id": 10}, limits=[])
    assert r.status_code == 404 and r.json()["code"] == "LIMITS_NOT_FOUND"
    r = get(monkeypatch, [1.0], {"mode": "baseline", "chart_id": 10}, limits=[limit_row(1, "2027-01-01")])   # not yet valid
    assert r.status_code == 404 and r.json()["code"] == "LIMITS_NOT_FOUND"
    r = get(monkeypatch, [], {"mode": "baseline", "chart_id": 10}, limits=row)
    assert r.status_code == 422 and (r.json()["n_found"], r.json()["n_required"]) == (0, 1)


def test_route_baseline_zero_sigma(monkeypatch):
    d = get(monkeypatch, [5, 6], {"mode": "baseline", "chart_id": 10}, limits=[limit_row(1, "2026-01-01", sigma=0.0)]).json()["data"]
    assert d["sigma"] == 0.0 and d["reason_code"] == "ZERO_VARIANCE" and [p["z"] for p in d["points"]] == [None, None]


# ---- route: descriptive ----

def test_route_descriptive_uses_the_window_itself(monkeypatch):
    d = get(monkeypatch, SAMPLE_A, {"mode": "descriptive"}).json()["data"]
    assert d["mode"] == "descriptive" and d["mean"] == 13.5
    assert_close(d["sigma"], S_A, 1e-12)
    assert len(d["points"]) == 10 and d["reason_code"] is None
    assert_close(d["points"][5]["z"], (16 - 13.5) / S_A, 1e-12)                  # the reading 16
    assert abs(sum(p["z"] for p in d["points"])) < 1e-9                          # z-scores of a window sum to 0


def test_route_descriptive_ignores_chart_id(monkeypatch):
    assert get(monkeypatch, SAMPLE_A, {"mode": "descriptive", "chart_id": 999}).status_code == 200


def test_route_descriptive_zero_variance_and_small_n(monkeypatch):
    d = get(monkeypatch, [4, 4, 4], {"mode": "descriptive"}).json()["data"]
    assert d["sigma"] == 0.0 and d["reason_code"] == "ZERO_VARIANCE" and all(p["z"] is None for p in d["points"])
    r = get(monkeypatch, [4.0], {"mode": "descriptive"})
    assert r.status_code == 422 and (r.json()["n_found"], r.json()["n_required"]) == (1, 2)
    assert get(monkeypatch, [], {"mode": "descriptive"}).status_code == 422


# ---- route: arguments ----

@pytest.mark.parametrize("params", [{}, {"mode": "other"}])
def test_route_mode_is_required_and_validated(monkeypatch, params):
    FakeRepo(monkeypatch, values=SAMPLE_A)
    with TestClient(app) as c:
        r = c.get(URL, params={**W, **params})
    assert r.status_code == 400 and r.json()["code"] == "INVALID_INPUT"


@pytest.mark.parametrize("missing", ["machine_id", "product_id"])
def test_machine_and_product_are_required(monkeypatch, missing):
    FakeRepo(monkeypatch, values=SAMPLE_A)
    with TestClient(app) as c:
        r = c.get(URL, params={**{k: v for k, v in W.items() if k != missing}, "mode": "descriptive"})
    assert r.status_code == 400 and missing in r.json()["detail"]


def test_route_unknown_parameter_and_window(monkeypatch):
    FakeRepo(monkeypatch, values=SAMPLE_A)
    with TestClient(app) as c:
        assert c.get("/api/v1/parameters/9/zscores", params={**W, "mode": "descriptive"}).status_code == 404
        assert c.get(URL, params={**W, "mode": "descriptive", "from": W["to"], "to": W["from"]}).status_code == 400
