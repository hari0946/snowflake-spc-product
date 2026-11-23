import json
import math

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient
from jsonschema import Draft202012Validator

from app import appconfig
from app.main import app
from app.models.charts import SeriesOut
from app.spc.charts_variables import i_chart_individuals, moving_average_chart_mamr as mamr
from tests.fakes import FakeRepo, chart_row
from tests.fixtures import SAMPLE_A
from tests.helpers import assert_close
from tests.test_charts_api import Q, frozen_row

H = {"X-User": "alice", "X-Role": "quality_engineer"}
TIMES = pd.date_range("2026-01-01 08:00", periods=10, freq="min")
SIGMA = i_chart_individuals(SAMPLE_A).sigma                                   # 2.2648


def test_sample_a_w3():
    r = mamr(SAMPLE_A, TIMES, 3)
    assert_close(r.ma[2], 12.6667)
    assert_close(r.ma[3], 13.3333)
    assert_close(r.ma[4], 12.6667)
    assert r.w_eff == [1, 2, 3, 3, 3, 3, 3, 3, 3, 3]                           # the early points are never dropped
    assert r.ma[0] == 12.0
    assert_close(r.ma[1], 13.5)


def test_start_up_and_full_window_half_widths():
    assert_close(SIGMA, 2.2648)
    assert_close(3 * SIGMA / math.sqrt(1), 6.7944)
    assert_close(3 * SIGMA / math.sqrt(2), 4.8044)
    assert_close(13.5 - 3 * SIGMA / math.sqrt(3), 9.5773)
    assert_close(13.5 + 3 * SIGMA / math.sqrt(3), 17.4227)
    rounded = 13.5 + 3 * (2.5556 / 1.128) / math.sqrt(3)                       # 17.4241 with the rounded 1.128: not allowed
    assert abs(rounded - 17.4227) > 1e-3


def test_gap_restarts_the_window():
    t = list(pd.date_range("2026-01-01 08:00", periods=5, freq="min")) + list(pd.date_range("2026-01-01 09:00", periods=3, freq="min"))
    r = mamr([1.0, 2.0, 3.0, 4.0, 5.0, 10.0, 20.0, 30.0], t, 3, 3.0)           # 55 min gap > 3 x 1 min
    assert r.restarted == [False] * 5 + [True, False, False]
    assert r.w_eff == [1, 2, 3, 3, 3, 1, 2, 3] and r.ma[5] == 10.0 and r.ma[6] == 15.0 and r.ma[7] == 20.0
    r = mamr([1.0, 2.0, 3.0, 4.0, 5.0, 10.0, 20.0, 30.0], t, 3, 100.0)         # large multiple: no restart
    assert r.w_eff[5] == 3


def test_bad_arguments():
    with pytest.raises(ValueError):
        mamr([1.0, 2.0], TIMES[:2], 1)
    with pytest.raises(ValueError):
        mamr([1.0, 2.0], TIMES[:2], 3, 0)
    with pytest.raises(ValueError):
        mamr([1.0, 2.0], TIMES[:3], 3)
    assert mamr([], [], 3).ma == []


def test_gap_multiple_config(monkeypatch):
    monkeypatch.delenv("APP_CONFIG", raising=False)
    assert appconfig.get_mamr_gap_multiple() == 3.0
    monkeypatch.setenv("APP_CONFIG", json.dumps({"MAMR_GAP_MULTIPLE": 5}))
    assert appconfig.get_mamr_gap_multiple() == 5.0
    monkeypatch.setenv("APP_CONFIG", json.dumps({"MAMR_GAP_MULTIPLE": 0}))
    with pytest.raises(appconfig.AppConfigError):
        appconfig.get_mamr_gap_multiple()


# ---- routes ----

def chart(w=3, **kw):
    base = dict(CHART_TYPE="MAMR", SUBGROUP_MODE="column", SUBGROUP_SIZE=w, RULE_SET="WE",
                BASELINE_FROM=pd.Timestamp("2026-01-01 00:00"), BASELINE_TO=pd.Timestamp("2026-01-01 00:10"))
    return chart_row(**{**base, **kw})


def test_freeze_stores_sigma_and_full_window_limits(monkeypatch):
    FakeRepo(monkeypatch, values=SAMPLE_A, chart=chart())
    with TestClient(app) as c:
        r = c.post("/api/v1/charts/10/limits/freeze", headers=H)
    d = r.json()["data"]
    assert r.status_code == 201, r.text
    assert_close(d["cl"], 13.5)
    assert_close(d["sigma"], 2.2648)
    assert_close(d["lcl"], 9.5773)
    assert_close(d["ucl"], 17.4227)
    assert d["sigma_method"] == "mr" and d["n_points"] == 10


def series(monkeypatch, values, ch=None, cl=13.5, sigma=SIGMA, params=None):
    row = frozen_row("2026-01-01 00:00", None, 1, cl=cl, sigma=sigma)
    row.update(UCL=cl + 3 * sigma / math.sqrt(3), LCL=cl - 3 * sigma / math.sqrt(3), N_POINTS=10, SIGMA_METHOD="mr")
    FakeRepo(monkeypatch, values=values, chart=ch or chart(), limits=[row])
    with TestClient(app) as c:
        return c.get("/api/v1/charts/10/series", params=params or Q)


def test_series_sample_a(monkeypatch):
    r = series(monkeypatch, SAMPLE_A)
    assert r.status_code == 200, r.text
    d = r.json()["data"]
    Draft202012Validator(SeriesOut.model_json_schema()).validate(d)
    p = d["points"]
    assert [x["w_eff"] for x in p[:4]] == [1, 2, 3, 3]
    assert_close(p[2]["value"], 12.6667)
    assert_close(p[3]["value"], 13.3333)
    assert p[3]["raw"] == 14.0 and p[0]["measurement_id"] == p[0]["point_id"] == "1000"
    assert_close(p[0]["ucl"] - 13.5, 6.7944)
    assert_close(p[1]["ucl"] - 13.5, 4.8044)
    assert_close(p[2]["ucl"], 17.4227)
    assert_close(p[2]["lcl"], 9.5773)
    assert d["limits"][0]["span"] == 3 and d["limits"][0]["is_trial"] is True
    assert all(x["signals"] == [] for x in p)


def test_series_boundary_exactly_on_the_limit_is_not_flagged(monkeypatch):
    # cl 0, sigma 2, w = 4: at w_eff = 4 the limit is exactly 3.0
    d = series(monkeypatch, [3.0] * 4, ch=chart(w=4), cl=0.0, sigma=2.0).json()["data"]
    assert d["points"][3]["value"] == 3.0 and d["points"][3]["ucl"] == 3.0 and d["points"][3]["signals"] == []
    d = series(monkeypatch, [3.0, 3.0, 3.0, 3.0, 3.0000001], ch=chart(w=4), cl=0.0, sigma=2.0).json()["data"]
    assert [(s["rule_code"], s["side"]) for s in d["points"][4]["signals"]] == [("beyond_limit", "high")]


def test_early_points_have_wider_limits(monkeypatch):
    d = series(monkeypatch, [7.0, 7.0, 7.0]).json()["data"]                    # 7.0 is 6.5 below CL: inside +/- 6.79 at w_eff = 1
    assert [len(p["signals"]) for p in d["points"]] == [0, 1, 1]               # but beyond +/- 4.80 and +/- 3.92 later
    assert d["points"][0]["ucl"] > d["points"][2]["ucl"]


def test_excluded_readings_are_skipped(monkeypatch):
    fake = FakeRepo(monkeypatch, values=[10.0, 12.0, 100.0, 14.0], chart=chart(w=3), limits=[])
    fake.excluded_ids = [1002]
    with TestClient(app) as c:
        d = c.get("/api/v1/charts/10/series", params=Q).json()["data"]
    assert [p["raw"] for p in d["points"]] == [10.0, 12.0, 14.0] and d["points"][2]["value"] == 12.0


def test_span_required_trial_route_and_edges(monkeypatch):
    for ch in (chart(SUBGROUP_SIZE=None), chart(SUBGROUP_SIZE=1)):
        FakeRepo(monkeypatch, values=SAMPLE_A, chart=ch)
        with TestClient(app) as c:
            assert c.post("/api/v1/charts/10/limits/freeze", headers=H).status_code == 400
    FakeRepo(monkeypatch, values=[5.0] * 8, chart=chart())
    with TestClient(app) as c:
        r = c.post("/api/v1/charts/10/limits/freeze", headers=H)
        assert r.status_code == 422 and r.json()["code"] == "ZERO_VARIANCE"
        assert c.post("/api/v1/charts/10/limits/trial").status_code == 400


def test_signals_route_stores_mamr_signals(monkeypatch):
    fake = FakeRepo(monkeypatch, values=[3.0, 3.0, 3.0, 3.0, 3.0000001], chart=chart(w=4), limits=[
        {**frozen_row("2026-01-01 00:00", None, 1, cl=0.0, sigma=2.0), "UCL": 3.0, "LCL": -3.0, "N_POINTS": 10, "SIGMA_METHOD": "mr"}])
    with TestClient(app) as c:
        d = c.get("/api/v1/charts/10/signals", params=Q).json()["data"]
    assert [(int(s["point_id"]), s["rule_code"], s["side"]) for s in d["signals"]] == [(1004, "beyond_limit", "high")]
