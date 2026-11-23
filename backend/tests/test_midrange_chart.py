import math

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from app.errors import InsufficientData, InvalidInput, PreconditionFailed, ZeroVariance
from app.main import app
from app.spc import charts as chart_types
from app.spc import constants
from app.spc.charts_variables import midrange_chart as mid
from tests.fakes import FakeRepo, chart_row, measurements_frame
from tests.fixtures import SAMPLE_B
from tests.helpers import assert_close
from tests.test_charts_api import Q, frozen_row

H = {"X-User": "alice", "X-Role": "quality_engineer"}
M, R, N = [13.0, 14.0, 12.0, 15.0], [4.0] * 4, [5] * 4
TOL = 1e-3


def test_e_m_values():
    for n, v in {2: 0.7071, 3: 0.601, 4: 0.546, 5: 0.511, 6: 0.486}.items():
        assert_close(constants.midrange_sd(n), v, 1.5e-3)                 # the row's three-decimal values
    assert_close(constants.midrange_sd(2), 1 / math.sqrt(2), 1e-10)
    assert_close(constants.midrange_sd(5), 0.5107589, 1e-6)


def test_sample_b_within_sigma():
    r = mid(M, R, N)
    assert r.sigma_method == "midrange_within"
    assert_close(r.cl, 13.5, TOL)
    assert_close(r.sigma_w, 1.7197, TOL)
    assert_close(3 * constants.midrange_sd(5) * r.sigma_w, 2.6348, TOL)
    assert_close(r.lcl, 10.8652, TOL)
    assert_close(r.ucl, 16.1348, TOL)
    assert_close(r.sigma, constants.midrange_sd(5) * 4 / constants.d2(5), 1e-9)
    assert r.is_trial is True


def test_sample_b_between_option():
    r = mid(M, R, N, "midrange_between")
    assert_close(r.sigma, 1.2910, TOL)
    assert_close(r.lcl, 9.6270, TOL)
    assert_close(r.ucl, 17.3730, TOL)


def test_edges():
    with pytest.raises(InvalidInput):
        mid([1.0, 2.0], [1.0, 1.0], [7, 7])                               # n = 7
    assert mid([1.0, 2.0], [1.0, 1.0], [6, 6]).n == 6
    with pytest.raises(InvalidInput):
        mid([1.0, 2.0], [0.0, 0.0], [1, 1])
    with pytest.raises(PreconditionFailed):
        mid([1.0, 2.0], [1.0, 1.0], [5, 4])
    with pytest.raises(ZeroVariance):
        mid([1.0, 2.0], [0.0, 0.0], [5, 5])
    with pytest.raises(ZeroVariance):
        mid([5.0, 5.0, 5.0], [1.0] * 3, [5] * 3, "midrange_between")
    with pytest.raises(InsufficientData):
        mid([5.0], [1.0], [5], "midrange_between")
    with pytest.raises(ValueError):
        mid(M, R, N, "x")


def test_plot_points_are_midranges():
    f = measurements_frame([1, 2, 9, 4, 5, 0])
    f["SUBGROUP_KEY"] = ["a"] * 3 + ["b"] * 3
    f["SUBGROUP_INCOMPLETE"] = False
    p = chart_types.CHART_TYPES["MIDRANGE"].plot_points(f)
    assert p.values.tolist() == [5.0, 2.5] and p.r.tolist() == [8.0, 5.0]


def chart(**kw):
    base = dict(CHART_TYPE="MIDRANGE", SUBGROUP_MODE="size", SUBGROUP_SIZE=5, RULE_SET="WE",
                BASELINE_FROM=pd.Timestamp("2026-01-01 00:00"), BASELINE_TO=pd.Timestamp("2026-01-01 00:20"))
    return chart_row(**{**base, **kw})


def freeze(monkeypatch, query=""):
    FakeRepo(monkeypatch, values=SAMPLE_B, chart=chart())
    with TestClient(app) as c:
        return c.post("/api/v1/charts/10/limits/freeze" + query, headers=H)


def test_freeze_default_and_between(monkeypatch):
    d = freeze(monkeypatch).json()["data"]
    assert d["sigma_method"] == "midrange_within"
    assert_close(d["lcl"], 10.8652, TOL)
    assert_close(d["ucl"], 16.1348, TOL)
    d = freeze(monkeypatch, "?sigma_method=midrange_between").json()["data"]
    assert d["sigma_method"] == "midrange_between"
    assert_close(d["ucl"], 17.3730, TOL)
    assert freeze(monkeypatch, "?sigma_method=x").status_code == 400


def series(monkeypatch, values, method="midrange_within"):
    r = mid(M, R, N, method)
    row = frozen_row("2026-01-01 00:00", None, 1, cl=r.cl, sigma=r.sigma)
    row.update(UCL=r.ucl, LCL=r.lcl, N_POINTS=4, SIGMA_METHOD=method)
    FakeRepo(monkeypatch, values=values, chart=chart(), limits=[row])
    with TestClient(app) as c:
        resp = c.get("/api/v1/charts/10/series", params=Q)
    assert resp.status_code == 200, resp.text
    return resp.json()["data"]


def test_series_values_signal_and_no_outlier(monkeypatch):
    d = series(monkeypatch, list(SAMPLE_B) + [17, 17, 18, 18, 18])        # midrange 17.5 > 16.1351, range 1
    assert [p["value"] for p in d["points"]] == [13.0, 14.0, 12.0, 15.0, 17.5]
    assert [s["rule_code"] for s in d["points"][4]["signals"]] == ["beyond_limit"]
    assert all(p["range_out_of_control"] is None for p in d["points"]) and d["warnings"] == [] or "RANGE_OUTLIER_IN_SUBGROUP" not in d["warnings"]


def test_outlier_subgroup_is_flagged_not_blocked(monkeypatch):
    d = series(monkeypatch, list(SAMPLE_B) + [10, 10, 10, 10, 40])        # midrange 25, range 30 > D4 * 4 = 8.458
    p = d["points"][4]
    assert p["range_out_of_control"] is True and "RANGE_OUTLIER_IN_SUBGROUP" in d["warnings"]
    assert [s["rule_code"] for s in p["signals"]] == ["beyond_limit"]     # NOT blocked
    assert d["interpretation_blocked"] is False and d["spread_chart_in_control"] is True
    assert [q.get("range_out_of_control") for q in d["points"][:4]] == [None] * 4


def test_between_row_takes_rbar_from_the_baseline_for_the_flag(monkeypatch):
    d = series(monkeypatch, list(SAMPLE_B) + [10, 10, 10, 10, 40], "midrange_between")
    assert d["points"][4]["range_out_of_control"] is True


def test_n7_400_unequal_409(monkeypatch):
    FakeRepo(monkeypatch, values=list(range(28)), chart=chart(SUBGROUP_SIZE=7, BASELINE_TO=pd.Timestamp("2026-01-01 00:28")))
    with TestClient(app) as c:
        assert c.get("/api/v1/charts/10/series", params=Q).status_code == 400
        assert c.post("/api/v1/charts/10/limits/freeze", headers=H).status_code == 400
    FakeRepo(monkeypatch, values=SAMPLE_B, chart=chart(SUBGROUP_MODE="time", SUBGROUP_SECONDS=420))
    with TestClient(app) as c:
        assert c.get("/api/v1/charts/10/series", params=Q).status_code == 409
