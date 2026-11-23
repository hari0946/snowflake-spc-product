import math

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from app.errors import InsufficientData, ZeroVariance
from app.main import app
from app.spc import charts as chart_types
from app.spc.subgroups import c4_n, limits_for_variable_subgroup_sizes as limits
from tests.fakes import FakeRepo, chart_row, measurements_frame
from tests.helpers import assert_close
from tests.test_charts_api import Q, frozen_row

H = {"X-User": "alice", "X-Role": "quality_engineer"}
TOL = 1e-3


# ---- pure function: TEST of row 13 ----

def test_sizes_4_5_6_5_with_sp_1_7230():
    r = limits([4, 5, 6, 5], [10, 11, 9, 10], [1.7230] * 4)
    assert r.d == 17
    assert_close(r.s_p, 1.7230, 1e-9)
    assert_close(r.c4, 0.9845, TOL)
    assert_close(r.sigma, 1.7501, TOL)
    for i, half in enumerate([2.6252, 2.3480, 2.1434, 2.3480]):
        assert_close(r.ucl[i] - r.cl, half, TOL)
        assert_close(r.cl - r.lcl[i], half, TOL)


def test_size_one_gets_the_widest_limits_and_adds_nothing_to_sp():
    base = limits([4, 5, 6, 5], [10, 11, 9, 10], [1.7230] * 4)
    r = limits([4, 5, 6, 5, 1], [10, 11, 9, 10, 20], [1.7230] * 4 + [None])
    assert (r.d, r.s_p) == (17, base.s_p) and r.sigma == base.sigma
    assert_close(r.ucl[4] - r.cl, 5.2503, TOL)
    assert_close(r.cl - r.lcl[4], 5.2503, TOL)
    assert all(r.ucl[4] - r.cl > r.ucl[i] - r.cl for i in range(4))


def test_centre_is_weighted_by_size_and_sp_by_degrees_of_freedom():
    r = limits([2, 4], [10.0, 20.0], [1.0, 3.0])
    assert_close(r.cl, (2 * 10 + 4 * 20) / 6, 1e-12)
    assert_close(r.s_p, math.sqrt((1 * 1.0 + 3 * 9.0) / 4), 1e-12)
    assert r.d == 5
    assert_close(r.sigma, r.s_p / c4_n(5), 1e-12)


def test_edges():
    with pytest.raises(ZeroVariance):
        limits([3, 4], [1, 2], [0.0, 0.0])
    with pytest.raises(InsufficientData) as e:
        limits([1, 1, 1], [1, 2, 3], [None, None, None])
    assert (e.value.extra["n_found"], e.value.extra["n_required"]) == (0, 1)
    with pytest.raises(InsufficientData):
        limits([], [], [])
    with pytest.raises(ValueError):
        limits([0, 2], [1, 2], [None, 1.0])
    assert limits([4, 4], [1, 2], [1.0, 1.0]).suggest_standardised is False
    r = limits([5, 5, 2], [1, 2, 3], [1.0, 1.0, 1.0])
    assert r.size_ratio == 2.5 and r.suggest_standardised is True
    assert limits([4, 2], [1, 2], [1.0, 1.0]).suggest_standardised is False      # ratio exactly 2 is not > 2


# ---- plotted points ----

def frame_with(sizes):
    vals, keys = [], []
    for g, n in enumerate(sizes, start=1):
        vals += [float(g * 10 + j) for j in range(n)]
        keys += [f"g{g}"] * n
    f = measurements_frame(vals)
    f["SUBGROUP_KEY"] = keys
    return f


def test_plot_points():
    pts = chart_types.xbar_s_variable_plot_points(frame_with([3, 1, 2]))
    assert pts.n.tolist() == [3, 1, 2] and pts.subgroup_ids.tolist() == [1, 2, 3]
    assert pts.point_ids.tolist() == [1002, 1003, 1005]                 # last reading of each subgroup
    assert_close(pts.values[0], 11.0, 1e-12)
    assert_close(pts.s[0], 1.0, 1e-12) and np.isnan(pts.s[1])
    assert pts.times.iloc[0] == pd.Timestamp("2026-01-01 00:02")


# ---- routes ----

def chart(**kw):
    return chart_row(CHART_TYPE="XBAR_S_VARIABLE", SUBGROUP_MODE="time", SUBGROUP_SECONDS=300, **kw)


def get_series(monkeypatch, values, rows):
    FakeRepo(monkeypatch, values=values, chart=chart(), limits=rows)
    with TestClient(app) as c:
        r = c.get("/api/v1/charts/10/series", params=Q)
    assert r.status_code == 200, r.text
    return r.json()["data"]


def test_series_points_have_per_subgroup_limits_z_and_rules_on_z(monkeypatch):
    # three subgroups of 5, 5 and 2 readings: means 1.7, 0.0, 1.7
    values = [1.7] * 5 + [0.0] * 5 + [1.7] * 2
    row = frozen_row("2026-01-01 00:00", None, 1, cl=0.0, sigma=1.0) | {"SIGMA_METHOD": "pooled_s_variable"}
    d = get_series(monkeypatch, values, [row])
    p = d["points"]
    assert [x["n"] for x in p] == [5, 5, 2] and [x["subgroup_id"] for x in p] == [1, 2, 3]
    assert [x["xbar"] for x in p] == [x["value"] for x in p]
    for x in p:
        half = 3.0 / math.sqrt(x["n"])
        assert_close(x["ucl"], half)
        assert_close(x["lcl"], -half)
        assert x["cl"] == 0.0
    assert_close(p[0]["z"], 1.7 / (1 / math.sqrt(5)))
    assert_close(p[2]["z"], 1.7 / (1 / math.sqrt(2)))
    sig = [[s["rule_code"] for s in x["signals"] if s["rule_code"] == "beyond_limit"] for x in p]
    assert sig == [["beyond_limit"], [], []]            # 1.7 is beyond 3/sqrt(5) = 1.34 but inside 3/sqrt(2) = 2.12
    assert d["size_ratio_warning"] is True


def test_equal_sizes_do_not_warn(monkeypatch):
    row = frozen_row("2026-01-01 00:00", None, 1, cl=0.0, sigma=1.0) | {"SIGMA_METHOD": "pooled_s_variable"}
    d = get_series(monkeypatch, [0.0, 1.0, 0.5, 0.2, 0.1] * 2, [row])
    assert d["size_ratio_warning"] is False


def test_single_reading_subgroup_has_the_widest_limits(monkeypatch):
    row = frozen_row("2026-01-01 00:00", None, 1, cl=0.0, sigma=1.0) | {"SIGMA_METHOD": "pooled_s_variable"}
    d = get_series(monkeypatch, [0.0] * 5 + [2.5], [row])            # subgroups of 5 and 1
    one = d["points"][1]
    assert one["n"] == 1
    assert_close(one["ucl"], 3.0)
    assert one["signals"] == []                                      # 2.5 < 3


def test_freeze_stores_cl_and_sigma(monkeypatch):
    values = [10, 12, 11, 13, 9, 20, 22, 21, 23, 19]
    fake = FakeRepo(monkeypatch, values=values, chart=chart())
    with TestClient(app) as c:
        r = c.post("/api/v1/charts/10/limits/freeze", headers=H)
    assert r.status_code == 201, r.text
    d = r.json()["data"]
    ref = limits([5, 5], [11.0, 21.0], [np.std(values[:5], ddof=1), np.std(values[5:], ddof=1)])
    assert_close(d["cl"], ref.cl)
    assert_close(d["sigma"], ref.sigma)
    assert_close(d["ucl"] - d["cl"], 3 * ref.sigma / math.sqrt(5))
    assert d["sigma_method"] == "pooled_s_variable" and d["n_points"] == 2


def test_zero_variance_422_on_freeze_and_no_limits_in_series(monkeypatch):
    FakeRepo(monkeypatch, values=[5.0] * 10, chart=chart())
    with TestClient(app) as c:
        r = c.post("/api/v1/charts/10/limits/freeze", headers=H)
        assert r.status_code == 422 and r.json()["code"] == "ZERO_VARIANCE"
        s = c.get("/api/v1/charts/10/series", params=Q)
    assert s.status_code == 200 and s.json()["data"]["limits"] == []
    assert all(p["cl"] is None and p["signals"] == [] for p in s.json()["data"]["points"])


def test_trial_route_is_not_available_for_this_chart_type(monkeypatch):
    FakeRepo(monkeypatch, values=[1, 2, 3, 4, 5, 6, 7, 8, 9, 10], chart=chart())
    with TestClient(app) as c:
        r = c.post("/api/v1/charts/10/limits/trial")
    assert r.status_code == 400 and r.json()["code"] == "INVALID_INPUT"
