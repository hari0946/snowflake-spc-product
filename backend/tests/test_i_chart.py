import math

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient
from jsonschema import Draft202012Validator

from app.errors import InsufficientData, ZeroVariance
from app.main import app
from app.models.charts import SeriesOut
from app.spc import constants
from app.spc.charts_variables import (autocorrelation_check, i_chart_individuals as ic, lag1_autocorrelation,
                                      readings_normality_warning)
from tests.fakes import FakeRepo, chart_row, measurements_frame
from tests.fixtures import SAMPLE_A
from tests.helpers import assert_close
from tests.test_charts_api import Q, frozen_row

H = {"X-User": "alice", "X-Role": "quality_engineer"}


def test_sample_a():
    r = ic(SAMPLE_A)
    assert_close(r.cl, 13.5000)
    assert_close(r.mrbar, 2.5556)
    assert_close(r.sigma, 2.2648)
    assert_close(r.ucl, 20.2944)
    assert_close(r.lcl, 6.7056)
    assert len(r.mr) == 9 and r.sigma_method == "mr" and r.is_trial is True
    assert abs(r.sigma - r.mrbar / 1.128) > 5e-4                       # the rounded constant gives 2.2656: not allowed
    assert abs(r.ucl - 20.2967) > 1e-3


def test_median_mr_method():
    r = ic(SAMPLE_A, "median_mr")
    assert_close(r.sigma, float(np.median(np.abs(np.diff(SAMPLE_A)))) / 0.954, 1e-12)
    assert r.sigma_method == "median_mr"
    assert_close(r.ucl, 13.5 + 3 * r.sigma, 1e-12)
    jump = list(SAMPLE_A) + [60.0]                                     # one jump: median_mr resists it, mr does not
    assert ic(jump, "median_mr").sigma < ic(jump, "mr").sigma


def test_edges():
    with pytest.raises(InsufficientData) as e:
        ic([5.0])
    assert (e.value.extra["n_found"], e.value.extra["n_required"]) == (1, 2)
    with pytest.raises(ZeroVariance):
        ic([5.0, 5.0, 5.0])
    with pytest.raises(ZeroVariance):
        ic([5.0, 5.0, 5.0], "median_mr")
    with pytest.raises(ValueError):
        ic(SAMPLE_A, "other")


def test_lag1_autocorrelation():
    x = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
    c = x - 3
    assert_close(lag1_autocorrelation(x), float(np.sum(c[:-1] * c[1:]) / np.sum(c * c)), 1e-12)   # = 0.4
    assert_close(lag1_autocorrelation(x), 0.4, 1e-12)
    assert_close(lag1_autocorrelation([1.0, -1.0, 1.0, -1.0]), -0.75, 1e-12)
    assert lag1_autocorrelation([5.0]) is None and lag1_autocorrelation([3.0, 3.0, 3.0]) is None


def test_autocorrelation_warning_needs_30_readings():
    trend = np.arange(40, dtype=float) + np.random.default_rng(0).normal(0, 1, 40)
    r1, warn = autocorrelation_check(trend)
    assert r1 > 0.5 and warn is True
    assert autocorrelation_check(trend[:29])[1] is False                  # |r1| > 0.5 but only 29 readings
    noise = np.random.default_rng(3).normal(0, 1, 60)
    assert autocorrelation_check(noise)[1] is False


def test_normality():
    rng = np.random.default_rng(2)
    assert readings_normality_warning(rng.normal(0, 1, 80)) is False
    assert readings_normality_warning(rng.exponential(1, 80)) is True
    assert readings_normality_warning([1, 2]) is None and readings_normality_warning([4.0] * 5) is None


# ---- routes ----

def series(monkeypatch, values, chart=None, rows="frozen", frame_fn=None):
    lim = ic(SAMPLE_A)
    row = frozen_row("2026-01-01 00:10", None, 1, cl=lim.cl, sigma=lim.sigma)
    row.update(UCL=lim.ucl, LCL=lim.lcl, N_POINTS=10, SIGMA_METHOD="mr")
    fake = FakeRepo(monkeypatch, values=values, chart=chart or chart_row(), limits=[row] if rows == "frozen" else [])
    with TestClient(app) as c:
        return c.get("/api/v1/charts/10/series", params=Q)


def test_series_boundary_20_30_flagged_20_29_not(monkeypatch):
    d = series(monkeypatch, list(SAMPLE_A) + [20.29, 20.30]).json()["data"]
    Draft202012Validator(SeriesOut.model_json_schema()).validate(d)
    assert [s for s in d["points"][10]["signals"] if s["rule_code"] == "beyond_limit"] == [] and d["points"][10]["value"] == 20.29
    assert [(s["rule_code"], s["side"]) for s in d["points"][11]["signals"] if s["rule_code"] == "beyond_limit"] == [("beyond_limit", "high")]
    assert d["points"][11]["measurement_id"] == d["points"][11]["point_id"] == "1011"
    assert_close(d["points"][11]["mr"], 0.01, 1e-9)
    assert d["points"][0]["mr"] is None
    assert_close(d["points"][1]["mr"], 3.0)
    assert isinstance(d["points"][11]["z"], float)
    assert d["autocorrelation"]["warning"] is False and -1 <= d["autocorrelation"]["r1"] <= 1
    assert d["normality_warning"] in (True, False)
    assert d["limits"][0]["sigma_method"] == "mr"


def test_mr_bridges_an_excluded_point(monkeypatch):
    fake = FakeRepo(monkeypatch, values=[10.0, 12.0, 30.0, 11.0], chart=chart_row(), limits=[])
    fake.exclusion_reasons = {1002: "bad batch 17"}
    with TestClient(app) as c:
        d = c.get("/api/v1/charts/10/series", params=Q).json()["data"]
    assert [p["mr"] for p in d["points"]] == [None, 2.0, None, 1.0]       # 11 - 12 across the excluded 30


def test_freeze_with_median_mr(monkeypatch):
    for q, method in (("", "mr"), ("?sigma_method=median_mr", "median_mr")):
        FakeRepo(monkeypatch, values=SAMPLE_A, chart=chart_row())
        with TestClient(app) as c:
            r = c.post("/api/v1/charts/10/limits/freeze" + q, headers=H)
        d = r.json()["data"]
        assert r.status_code == 201 and d["sigma_method"] == method
        assert_close(d["ucl"], ic(SAMPLE_A, method).ucl, 1e-9)
    assert_close(ic(SAMPLE_A).ucl, 20.2944)


def test_freeze_single_reading_422_and_zero_variance(monkeypatch):
    FakeRepo(monkeypatch, values=[5.0], chart=chart_row())
    with TestClient(app) as c:
        r = c.post("/api/v1/charts/10/limits/freeze", headers=H)
    assert r.status_code == 422 and r.json()["code"] == "INSUFFICIENT_DATA"
    FakeRepo(monkeypatch, values=[5.0] * 6, chart=chart_row())
    with TestClient(app) as c:
        r = c.post("/api/v1/charts/10/limits/freeze", headers=H)
    assert r.status_code == 422 and r.json()["code"] == "ZERO_VARIANCE"


def test_mixed_streams_rejected(monkeypatch):
    fake = FakeRepo(monkeypatch, values=SAMPLE_A, chart=chart_row(), limits=[])
    orig = fake._fetch_measurements

    async def two_streams(*a, **k):
        res = await orig(*a, **k)
        df = res.frame.copy()
        df.loc[df.index[:3], "MACHINE_ID"] = "M2"
        return type(res)(df, res.query_id)

    monkeypatch.setattr("app.db.repo.fetch_measurements", two_streams)
    with TestClient(app) as c:
        a = c.get("/api/v1/charts/10/series", params=Q)
        b = c.post("/api/v1/charts/10/limits/freeze", headers=H)
    for r in (a, b):
        assert r.status_code == 400 and r.json()["code"] == "MIXED_STREAMS"


def test_subgroup_charts_have_no_individuals_fields(monkeypatch):
    FakeRepo(monkeypatch, values=SAMPLE_A, chart=chart_row(CHART_TYPE="XBAR_R", SUBGROUP_MODE="size", SUBGROUP_SIZE=5), limits=[])
    with TestClient(app) as c:
        d = c.get("/api/v1/charts/10/series", params=Q).json()["data"]
    assert d["autocorrelation"] is None and d["points"][0]["mr"] is None and d["points"][0]["measurement_id"] is None
