import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient
from jsonschema import Draft202012Validator

from app.errors import InsufficientData, SlopeUndefined, ZeroVariance
from app.main import app
from app.models.charts import SeriesOut
from app.spc.charts_variables import (parts_since_reset, projected_spec_crossing, trend_regression_chart as trend)
from tests.fakes import FakeRepo, chart_row
from tests.fixtures import SAMPLE_C
from tests.helpers import assert_close
from tests.test_charts_api import Q, frozen_row

H = {"X-User": "alice", "X-Role": "quality_engineer"}
T = list(range(1, 11))


def test_the_row_example():
    r = trend(T, SAMPLE_C)
    assert_close(r.slope, 0.1442)
    assert_close(r.intercept, 4.8467)
    assert_close(r.sse, 0.007515)
    assert_close(r.s_e, 0.0306)
    assert_close(3 * r.s_e, 0.0919)
    assert_close(max(abs(e) for e in r.residuals), 0.0448)
    assert_close(r.intercept + r.slope * 11, 6.4333)
    assert r.n == 10 and r.sigma == r.s_e and r.sigma_method == "trend_se" and r.is_trial is True
    assert 0.99 < r.r_squared <= 1.0 and r.slope_significant is True


def test_mr_of_residuals_from_20_readings():
    rng = np.random.default_rng(4)
    t = np.arange(1, 31)
    y = 5 + 0.1 * t + rng.normal(0, 0.05, 30)
    r = trend(t, y)
    assert r.sigma_method == "trend_mr_residuals"
    assert_close(r.sigma, float(np.mean(np.abs(np.diff(r.residuals)))) / 1.1283791670955126, 1e-12)
    assert trend(t[:19], y[:19]).sigma_method == "trend_se"


def test_slope_not_significant_and_runs_test():
    rng = np.random.default_rng(1)
    y = rng.normal(10, 1, 12)
    assert trend(np.arange(1, 13), y).slope_significant is False
    wave = 5 + 0.3 * np.arange(1, 21) - np.sin(np.arange(1, 21) / 3.0) * 1.0                # curvature -> long residual runs
    assert trend(np.arange(1, 21), wave).residual_pattern is True


def test_edges():
    with pytest.raises(InsufficientData) as e:
        trend([1, 2], [1.0, 2.0])
    assert (e.value.extra["n_found"], e.value.extra["n_required"]) == (2, 3)
    with pytest.raises(SlopeUndefined):
        trend([3, 3, 3], [1.0, 2.0, 4.0])
    with pytest.raises(ZeroVariance):
        trend([1, 2, 3, 4], [2.0, 4.0, 6.0, 8.0])                    # perfect line
    with pytest.raises(ZeroVariance):
        trend([1, 2, 3], [5.0, 5.0, 5.0])
    with pytest.raises(ValueError):
        trend([1, 2, 3], [1.0, np.nan, 2.0])


def test_parts_since_reset():
    t = pd.date_range("2026-01-01 08:00", periods=7, freq="min")
    assert parts_since_reset(t, []) == [1, 2, 3, 4, 5, 6, 7]
    assert parts_since_reset(t, [pd.Timestamp("2026-01-01 08:03")]) == [1, 2, 3, 1, 2, 3, 4]      # reset at 08:03 -> that reading is 1
    assert parts_since_reset(t, [pd.Timestamp("2026-01-01 08:02:30"), pd.Timestamp("2026-01-01 08:05")]) == [1, 2, 3, 1, 2, 1, 2]
    assert parts_since_reset([], []) == []


def test_projected_spec_crossing():
    assert projected_spec_crossing(4.8467, 0.1442, 1.0, 9.0) == (29, "USL")
    assert projected_spec_crossing(10.0, -0.5, 4.0, 20.0) == (12, "LSL")
    assert projected_spec_crossing(10.0, 0.5, 4.0, None) == (None, None)
    assert projected_spec_crossing(10.0, 0.0, 4.0, 20.0) == (None, None)
    assert projected_spec_crossing(10.0, 1.0, 0.0, 5.0) == (1, "USL")                            # already past the USL at t = 1


# ---- routes ----

def chart(**kw):
    base = dict(CHART_TYPE="TREND", SUBGROUP_MODE="column", RULE_SET="WE",
                BASELINE_FROM=pd.Timestamp("2026-01-01 00:00"), BASELINE_TO=pd.Timestamp("2026-01-01 00:10"))
    return chart_row(**{**base, **kw})


def test_freeze(monkeypatch):
    FakeRepo(monkeypatch, values=SAMPLE_C, chart=chart())
    with TestClient(app) as c:
        r = c.post("/api/v1/charts/10/limits/freeze", headers=H)
    d = r.json()["data"]
    assert r.status_code == 201, r.text
    assert_close(d["cl"], 4.8467 + 0.1442 * 10, 1e-3)
    assert_close(d["ucl"] - d["cl"], 0.0919)
    assert_close(d["sigma"], 0.0306)
    assert (d["sigma_method"], d["n_points"]) == ("trend_se", 10)


def series(monkeypatch, values, **fake):
    f = FakeRepo(monkeypatch, values=values, chart=chart(), limits=[
        {**frozen_row("2026-01-01 00:10", None, 1, cl=6.2889, sigma=0.030649534), "UCL": 6.38, "LCL": 6.2, "N_POINTS": 10,
         "SIGMA_METHOD": "trend_se"}])
    for k, v in fake.items():
        setattr(f, k, v)
    with TestClient(app) as c:
        return c.get("/api/v1/charts/10/series", params=Q)


def test_series_points_model_and_crossing(monkeypatch):
    r = series(monkeypatch, list(SAMPLE_C) + [6.5, 6.8])
    assert r.status_code == 200, r.text
    d = r.json()["data"]
    Draft202012Validator(SeriesOut.model_json_schema()).validate(d)
    m = d["model"]
    assert_close(m["slope"], 0.1442)
    assert_close(m["intercept"], 4.8467)
    assert_close(m["s_e"], 0.0306)
    assert m["n"] == 10 and 0.99 < m["r_squared"] <= 1
    p = d["points"]
    assert [x["t_index"] for x in p] == list(range(1, 13))
    assert_close(p[10]["fitted"], 6.4333)
    assert_close(p[10]["residual"], 6.5 - 6.4333)
    assert_close(p[10]["ucl"] - p[10]["fitted"], 0.0919)
    assert_close(max(abs(x["residual"]) for x in p[:10]), 0.0448)
    assert all(x["signals"] == [] for x in p[:10])
    assert [s["rule_code"] for s in p[11]["signals"] if s["rule_code"] == "beyond_limit"] == ["beyond_limit"]             # 6.8 > fitted(12) 6.5771 + 0.0919
    assert [s["rule_code"] for s in p[10]["signals"]] == []                           # 6.5 residual 0.0667 < 0.0919
    assert d["projected_spec_crossing"] == {"t_index": 29, "limit": "USL", "extrapolation_warning": True}      # 29 > 2 x the fitted t range (1..10)
    assert d["limits"][0]["sigma_method"] == "trend_se"


def test_tool_change_resets_t_index_and_the_baseline_keeps_its_own_count(monkeypatch):
    ev = [[1, "M1", "tool_change", "2026-01-01 00:10", None, None]]
    d = series(monkeypatch, list(SAMPLE_C) + [5.0, 5.1, 5.3], events=ev).json()["data"]
    assert [x["t_index"] for x in d["points"]] == list(range(1, 11)) + [1, 2, 3]
    assert_close(d["points"][10]["fitted"], 4.8467 + 0.1442, 1e-3)
    assert all(x["signals"] == [] for x in d["points"])                                # 5.0 is on the fresh tool's line


def test_warnings(monkeypatch):
    flat = [10.0, 10.2, 9.9, 10.1, 10.0, 10.3, 9.8, 10.1, 10.0, 10.2]
    FakeRepo(monkeypatch, values=flat, chart=chart(), limits=[])
    with TestClient(app) as c:
        d = c.get("/api/v1/charts/10/series", params=Q).json()["data"]
    assert "SLOPE_NOT_SIGNIFICANT" in d["warnings"] and d["limits"][0]["is_trial"] is True
    assert all(p["signals"] == [] for p in d["points"])
    d = series(monkeypatch, SAMPLE_C).json()["data"]
    assert "SLOPE_NOT_SIGNIFICANT" not in d["warnings"]


def test_series_errors(monkeypatch):
    FakeRepo(monkeypatch, values=[5.0, 5.1], chart=chart(), limits=[])
    with TestClient(app) as c:
        r = c.get("/api/v1/charts/10/series", params=Q)
        assert r.status_code == 422 and r.json()["code"] == "INSUFFICIENT_DATA"
        assert c.post("/api/v1/charts/10/limits/trial").status_code == 400
    FakeRepo(monkeypatch, values=[2.0, 4.0, 6.0, 8.0], chart=chart(), limits=[])
    with TestClient(app) as c:
        r = c.post("/api/v1/charts/10/limits/freeze", headers=H)
    assert r.status_code == 422 and r.json()["code"] == "ZERO_VARIANCE"


def test_signals_route(monkeypatch):
    FakeRepo(monkeypatch, values=list(SAMPLE_C) + [6.6], chart=chart(), limits=[
        {**frozen_row("2026-01-01 00:10", None, 1, cl=6.2889, sigma=0.030649534), "UCL": 6.38, "LCL": 6.2, "N_POINTS": 10,
         "SIGMA_METHOD": "trend_se"}])
    with TestClient(app) as c:
        d = c.get("/api/v1/charts/10/signals", params=Q).json()["data"]
    assert [(int(s["point_id"]), s["rule_code"], s["side"]) for s in d["signals"]] == [(1010, "beyond_limit", "high")]
