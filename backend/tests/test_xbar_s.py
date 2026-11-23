import math

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from app.errors import InsufficientData, InvalidInput, ZeroVariance
from app.main import app
from app.spc import constants
from app.spc.charts_variables import x_bar_chart_with_s as xs
from app.spc.subgroups import c4_n, limits_for_variable_subgroup_sizes as var
from tests.fakes import FakeRepo, chart_row
from tests.fixtures import SAMPLE_B
from tests.helpers import assert_close
from tests.test_charts_api import Q, frozen_row

H = {"X-User": "alice", "X-Role": "quality_engineer"}
B_XBAR, B_S = [13.0, 14.0, 12.0, 15.0], [math.sqrt(2.5)] * 4          # S = 1.5811 in every subgroup


def test_sample_b_n5():
    r = xs(B_XBAR, B_S, [5] * 4)
    assert r.per_point is False and r.sigma_method == "sbar" and r.is_trial is True
    assert_close(r.cl, 13.5)
    assert_close(r.sbar, 1.5811)
    assert_close(r.a3, 1.4273)
    assert_close(r.a3 * r.sbar, 2.2568)
    assert_close(r.ucl, 15.7568)
    assert_close(r.lcl, 11.2432)
    assert_close(r.sigma, 0.7523)
    assert_close(r.sigma_within, 1.5811 / c4_n(5), 1e-4)


def test_differs_slightly_from_the_range_method():
    from app.spc.charts_variables import x_bar_chart_with_r
    assert_close(x_bar_chart_with_r(B_XBAR, [4.0] * 4, [5] * 4).ucl, 15.8073)
    assert xs(B_XBAR, B_S, [5] * 4).ucl < 15.8073


def test_large_n_beyond_the_table():
    r = xs([10.0, 11.0], [2.0, 2.0], [30, 30])
    assert_close(r.a3, 3 / (c4_n(30) * math.sqrt(30)), 1e-12)


def test_unequal_n_uses_the_pooled_per_point_form():
    r = xs([10.0, 12.0, 11.0], [1.0, 2.0, 1.5], [4, 5, 6])
    v = var([4, 5, 6], [10.0, 12.0, 11.0], [1.0, 2.0, 1.5])
    assert r.per_point is True and r.sigma_method == "pooled_s_variable" and r.n is None
    assert_close(r.sigma, v.sigma, 1e-12)
    assert_close(r.cl, v.cl, 1e-12)


def test_edges():
    with pytest.raises(InvalidInput):
        xs([1, 2], [None, None], [1, 1])
    with pytest.raises(ZeroVariance):
        xs([1, 2], [0.0, 0.0], [5, 5])
    with pytest.raises(InsufficientData):
        xs([], [], [])
    assert xs([1.0] * 20, [1.0] * 20, [5] * 20).is_trial is False


# ---- routes ----

def chart(**kw):
    base = dict(CHART_TYPE="XBAR_S", SUBGROUP_MODE="size", SUBGROUP_SIZE=5, RULE_SET="WE",
                BASELINE_FROM=pd.Timestamp("2026-01-01 00:00"), BASELINE_TO=pd.Timestamp("2026-01-01 00:20"))
    return chart_row(**{**base, **kw})


def test_freeze_stores_sbar_limits(monkeypatch):
    FakeRepo(monkeypatch, values=SAMPLE_B, chart=chart())
    with TestClient(app) as c:
        r = c.post("/api/v1/charts/10/limits/freeze", headers=H)
    assert r.status_code == 201, r.text
    d = r.json()["data"]
    assert_close(d["ucl"], 15.7568)
    assert_close(d["lcl"], 11.2432)
    assert_close(d["sigma"], 0.7523)
    assert (d["sigma_method"], d["n_points"]) == ("sbar", 4)


def frozen_series(monkeypatch, values, ucl=None, **kw):
    r = xs(B_XBAR, B_S, [5] * 4)
    row = frozen_row("2026-01-01 00:00", None, 1, cl=r.cl, sigma=r.sigma)
    row.update(UCL=r.ucl if ucl is None else ucl, LCL=r.lcl, N_POINTS=4, SIGMA_METHOD="sbar")
    FakeRepo(monkeypatch, values=values, chart=chart(**kw), limits=[row])
    with TestClient(app) as c:
        resp = c.get("/api/v1/charts/10/series", params=Q)
    assert resp.status_code == 200, resp.text
    return resp.json()["data"]


def test_series_inside_then_beyond(monkeypatch):
    d = frozen_series(monkeypatch, list(SAMPLE_B) + [17, 18, 16, 17, 18])
    assert d["chart_type"] == "XBAR_S" and d["limits"][0]["is_trial"] is True
    assert all(p["signals"] == [] for p in d["points"][:4])
    assert [s["rule_code"] for s in d["points"][4]["signals"]] == ["beyond_limit"]
    assert d["spread_chart_in_control"] is True


def test_mean_exactly_on_the_ucl_is_not_flagged(monkeypatch):
    vals = [15.0, 15.5, 16.0, 16.5, 15.5]                       # mean 15.7
    ucl = float(np.mean(vals))
    d = frozen_series(monkeypatch, list(SAMPLE_B) + vals, ucl=ucl)
    assert d["points"][4]["value"] == ucl and d["points"][4]["ucl"] == ucl
    assert [s for s in d["points"][4]["signals"] if s["rule_code"] == "beyond_limit"] == []     # (the zone rules may fire on the earlier high points)


def test_s_chart_gate_blocks_signals(monkeypatch):
    # subgroup 30,10,30,10,30: mean 22 beyond the UCL, s = 10.95 > B4 * 1.5811 = 3.30
    d = frozen_series(monkeypatch, list(SAMPLE_B) + [30, 10, 30, 10, 30])
    assert d["spread_chart_in_control"] is False and d["interpretation_blocked"] is True
    assert d["out_of_control_subgroup_ids"] == [5] and all(p["signals"] == [] for p in d["points"])


def test_unequal_sizes_get_per_point_limits_from_the_baseline_n(monkeypatch):
    # time mode: 7-minute buckets -> sizes 7,7,6 over 20 readings; the row was frozen from equal-n subgroups of 5 (sbar)
    r = xs(B_XBAR, B_S, [5] * 4)
    row = frozen_row("2026-01-01 00:03", None, 1, cl=r.cl, sigma=r.sigma)
    row.update(UCL=r.ucl, LCL=r.lcl, N_POINTS=4, SIGMA_METHOD="sbar")
    FakeRepo(monkeypatch, values=SAMPLE_B, limits=[row],
             chart=chart_row(CHART_TYPE="XBAR_S", SUBGROUP_MODE="time", SUBGROUP_SECONDS=420,
                             BASELINE_FROM=pd.Timestamp("2026-01-01 00:00"), BASELINE_TO=pd.Timestamp("2026-01-01 00:20")))
    with TestClient(app) as c:
        d = c.get("/api/v1/charts/10/series", params=Q).json()["data"]
    pts = d["points"]                                        # 420 s buckets: sizes 7, 7, 6; n_ref = baseline's first size 7
    assert [p["n"] for p in pts] == [7, 7, 6]
    same, other = pts[1], pts[2]
    assert_close(same["ucl"], r.ucl)                  # n = n_ref: the stored limits as they are
    w = r.sigma * math.sqrt(7)                                  # within sigma recovered from sigma_xbar and n_ref
    assert_close(other["ucl"] - other["cl"], 3 * w / math.sqrt(6))
    assert_close(other["z"], (other["xbar"] - other["cl"]) / (w / math.sqrt(6)))


def test_n1_is_400_and_zero_variance_422(monkeypatch):
    FakeRepo(monkeypatch, values=SAMPLE_B, chart=chart(SUBGROUP_SIZE=1))
    with TestClient(app) as c:
        assert c.get("/api/v1/charts/10/series", params=Q).status_code == 400
    FakeRepo(monkeypatch, values=[5.0] * 20, chart=chart())
    with TestClient(app) as c:
        r = c.post("/api/v1/charts/10/limits/freeze", headers=H)
    assert r.status_code == 422 and r.json()["code"] == "ZERO_VARIANCE"
