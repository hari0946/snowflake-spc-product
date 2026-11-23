import math

import numpy as np
import pytest
from fastapi.testclient import TestClient

from app.errors import InsufficientData, InvalidInput, PreconditionFailed, ZeroVariance
from app.main import app
from app.spc import constants
from app.spc.charts_variables import x_bar_chart_with_r as xr
from tests.fakes import FakeRepo, chart_row
from tests.fixtures import SAMPLE_B
from tests.helpers import assert_close
from tests.test_charts_api import Q, frozen_row

H = {"X-User": "alice", "X-Role": "quality_engineer"}
B_XBAR, B_R = [13.0, 14.0, 12.0, 15.0], [4.0, 4.0, 4.0, 4.0]


def test_sample_b_n5():
    r = xr(B_XBAR, B_R, [5] * 4)
    assert_close(r.cl, 13.5)
    assert_close(r.rbar, 4.0)
    assert_close(r.a2, 0.5768)
    assert_close(r.ucl, 15.8073)
    assert_close(r.lcl, 11.1927)
    assert_close(r.sigma_xbar, 0.7691)
    assert_close(r.sigma_within, 4 / constants.d2(5), 1e-9)
    assert r.is_trial is True and r.k == 4 and r.use_xbar_s_advised is False


def test_boundary_extra_subgroup_is_beyond_the_frozen_limits():
    r = xr(B_XBAR, B_R, [5] * 4)
    assert_close(np.mean([17, 18, 16, 17, 18]), 17.2) and 17.2 > r.ucl


def test_edges():
    with pytest.raises(PreconditionFailed) as e:
        xr([1, 2], [1, 1], [5, 4])
    assert e.value.code == "UNEQUAL_SUBGROUP_SIZE" and "XBAR_S_VARIABLE" in e.value.detail
    with pytest.raises(InvalidInput):
        xr([1, 2], [0, 0], [1, 1])                      # n = 1
    with pytest.raises(InvalidInput):
        xr([1, 2], [1, 1], [26, 26])
    with pytest.raises(ZeroVariance):
        xr([1, 2], [0, 0], [5, 5])
    with pytest.raises(InsufficientData):
        xr([], [], [])
    assert xr([1.0] * 20, [1.0] * 20, [5] * 20).is_trial is False                 # 20 subgroups: not trial
    assert xr([1.0] * 19, [1.0] * 19, [5] * 19).is_trial is True
    assert xr([1, 2], [1, 1], [11, 11]).use_xbar_s_advised is True and xr([1, 2], [1, 1], [10, 10]).use_xbar_s_advised is False


# ---- routes: Sample B, subgroups of 5 (time ids 1000..1019), baseline = first 20 readings ----

def chart(**kw):
    return chart_row(CHART_TYPE="XBAR_R", SUBGROUP_MODE="size", SUBGROUP_SIZE=5, RULE_SET="WE",
                     BASELINE_FROM=__import__("pandas").Timestamp("2026-01-01 00:00"),
                     BASELINE_TO=__import__("pandas").Timestamp("2026-01-01 00:20"), **kw)


def freeze(monkeypatch, values):
    fake = FakeRepo(monkeypatch, values=values, chart=chart())
    with TestClient(app) as c:
        r = c.post("/api/v1/charts/10/limits/freeze", headers=H)
    return r, fake


def test_freeze_stores_cl_ucl_lcl_sigma(monkeypatch):
    r, fake = freeze(monkeypatch, SAMPLE_B)
    assert r.status_code == 201, r.text
    d = r.json()["data"]
    assert_close(d["cl"], 13.5)
    assert_close(d["ucl"], 15.8073)
    assert_close(d["lcl"], 11.1927)
    assert_close(d["sigma"], 0.7691)
    assert (d["sigma_method"], d["n_points"]) == ("rbar", 4)


def frozen_series(monkeypatch, values):
    lim = xr(B_XBAR, B_R, [5] * 4)
    row = frozen_row("2026-01-01 00:00", None, 1, cl=lim.cl, sigma=lim.sigma_xbar)
    row.update(UCL=lim.ucl, LCL=lim.lcl, N_POINTS=4, SIGMA_METHOD="rbar")
    FakeRepo(monkeypatch, values=values, chart=chart(), limits=[row])
    with TestClient(app) as c:
        r = c.get("/api/v1/charts/10/series", params=Q)
    assert r.status_code == 200, r.text
    return r.json()["data"]


def test_series_four_points_inside(monkeypatch):
    d = frozen_series(monkeypatch, SAMPLE_B)
    assert d["chart_type"] == "XBAR_R" and len(d["points"]) == 4
    assert [p["value"] for p in d["points"]] == B_XBAR and [p["n"] for p in d["points"]] == [5] * 4
    assert all(p["signals"] == [] for p in d["points"])
    assert d["spread_chart_in_control"] is True and d["interpretation_blocked"] is False
    assert d["limits"][0]["is_trial"] is True                      # 4 baseline subgroups < 20
    assert_close(d["limits"][0]["sigma"], 0.7691)
    z = d["points"][3]["z"]
    assert_close(z, (15 - 13.5) / 0.7691, 1e-3)                    # z uses sigma_xbar, not sigma / sqrt(n) again


def test_series_new_subgroup_beyond_ucl_signals(monkeypatch):
    d = frozen_series(monkeypatch, list(SAMPLE_B) + [17, 18, 16, 17, 18])
    p = d["points"][4]
    assert_close(p["value"], 17.2)
    assert [(s["rule_code"], s["side"]) for s in p["signals"]] == [("beyond_limit", "high")]
    assert all(q["signals"] == [] for q in d["points"][:4])
    assert d["spread_chart_in_control"] is True


def test_range_out_of_control_blocks_the_signals(monkeypatch):
    # new subgroup 17,18,16,17,18 has range 2 (fine); use 5,25,..: range 20 > D4 * 4 = 8.46
    d = frozen_series(monkeypatch, list(SAMPLE_B) + [30, 10, 30, 10, 30])    # mean 22 (beyond UCL) but range 20
    assert d["spread_chart_in_control"] is False and d["interpretation_blocked"] is True
    assert d["interpretation_blocked_reason"] == "RANGE_OUT_OF_CONTROL" and d["out_of_control_subgroup_ids"] == [5]
    assert all(p["signals"] == [] for p in d["points"])


def test_incomplete_trailing_subgroup_is_ignored(monkeypatch):
    d = frozen_series(monkeypatch, list(SAMPLE_B) + [17, 18])             # 2 of 5 readings: not a subgroup
    assert len(d["points"]) == 4


def test_zero_variance_and_unequal_and_n1(monkeypatch):
    r, _ = freeze(monkeypatch, [5.0] * 20)
    assert r.status_code == 422 and r.json()["code"] == "ZERO_VARIANCE"
    FakeRepo(monkeypatch, values=SAMPLE_B, chart=chart_row(CHART_TYPE="XBAR_R", SUBGROUP_MODE="time", SUBGROUP_SECONDS=420))
    with TestClient(app) as c:
        r = c.get("/api/v1/charts/10/series", params=Q)
    assert r.status_code == 409 and r.json()["code"] == "UNEQUAL_SUBGROUP_SIZE"
    FakeRepo(monkeypatch, values=SAMPLE_B, chart=chart_row(CHART_TYPE="XBAR_R", SUBGROUP_MODE="size", SUBGROUP_SIZE=1))
    with TestClient(app) as c:
        r = c.get("/api/v1/charts/10/series", params=Q)
    assert r.status_code == 400 and r.json()["code"] == "INVALID_INPUT"


def test_other_chart_types_keep_the_gate_open(monkeypatch):
    FakeRepo(monkeypatch, values=[1, 2, 3, 4, 5], chart=chart_row())
    with TestClient(app) as c:
        d = c.get("/api/v1/charts/10/series", params=Q).json()["data"]
    assert d["chart_type"] == "I_MR" and d["spread_chart_in_control"] is True and d["warnings"] == []
