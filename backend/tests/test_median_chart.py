import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from app.errors import InsufficientData, InvalidInput, PreconditionFailed, ZeroVariance
from app.main import app
from app.spc import charts as chart_types
from app.spc.charts_variables import A2_MEDIAN, median_chart_x_r as med
from tests.fakes import FakeRepo, chart_row, measurements_frame
from tests.fixtures import SAMPLE_B
from tests.helpers import assert_close
from tests.test_charts_api import Q, frozen_row

H = {"X-User": "alice", "X-Role": "quality_engineer"}
MEDIANS, RANGES = [13.0, 14.0, 12.0, 15.0], [4.0] * 4


def test_sample_b_n5():
    r = med(MEDIANS, RANGES, [5] * 4)
    assert_close(r.cl, 13.5, 1e-3)
    assert_close(r.rbar, 4.0, 1e-3)
    assert_close(r.a2_median, 0.691, 1e-3)
    assert_close(r.ucl, 16.2640, 1e-3)
    assert_close(r.lcl, 10.7360, 1e-3)
    assert_close(r.sigma, 0.691 * 4 / 3, 1e-9)
    assert r.is_trial is True


def test_the_aiag_table():
    assert A2_MEDIAN == {2: 1.880, 3: 1.187, 4: 0.796, 5: 0.691, 6: 0.548, 7: 0.508, 8: 0.433, 9: 0.412, 10: 0.362}
    for n, a in A2_MEDIAN.items():
        assert_close(med([10.0, 11.0], [2.0, 2.0], [n, n]).ucl - 10.5, a * 2.0, 1e-9)


def test_edges():
    with pytest.raises(InvalidInput):
        med([1.0, 2.0], [1.0, 1.0], [11, 11])                      # n = 11
    assert med([1.0, 2.0], [1.0, 1.0], [10, 10]).n == 10
    with pytest.raises(InvalidInput):
        med([1.0, 2.0], [0.0, 0.0], [1, 1])
    with pytest.raises(PreconditionFailed) as e:
        med([1.0, 2.0], [1.0, 1.0], [5, 4])
    assert e.value.code == "UNEQUAL_SUBGROUP_SIZE"
    with pytest.raises(ZeroVariance):
        med([1.0, 2.0], [0.0, 0.0], [5, 5])
    with pytest.raises(InsufficientData):
        med([], [], [])
    assert med([1.0] * 20, [1.0] * 20, [5] * 20).is_trial is False


def test_plot_points_use_the_median_and_for_even_n_the_middle_pair():
    f = measurements_frame([1, 2, 10, 20, 3, 4, 5, 30])
    f["SUBGROUP_KEY"] = ["a"] * 4 + ["b"] * 4
    f["SUBGROUP_INCOMPLETE"] = False
    p = chart_types.CHART_TYPES["MEDIAN_XR"].plot_points(f)
    assert p.values.tolist() == [6.0, 4.5] and p.r.tolist() == [19.0, 27.0]            # (2+10)/2, (4+5)/2


# ---- routes ----

def chart(**kw):
    base = dict(CHART_TYPE="MEDIAN_XR", SUBGROUP_MODE="size", SUBGROUP_SIZE=5, RULE_SET="WE",
                BASELINE_FROM=pd.Timestamp("2026-01-01 00:00"), BASELINE_TO=pd.Timestamp("2026-01-01 00:20"))
    return chart_row(**{**base, **kw})


def test_freeze(monkeypatch):
    FakeRepo(monkeypatch, values=SAMPLE_B, chart=chart())
    with TestClient(app) as c:
        r = c.post("/api/v1/charts/10/limits/freeze", headers=H)
    d = r.json()["data"]
    assert r.status_code == 201, r.text
    assert_close(d["cl"], 13.5, 1e-3)
    assert_close(d["ucl"], 16.2640, 1e-3)
    assert_close(d["lcl"], 10.7360, 1e-3)
    assert_close(d["sigma"], 0.691 * 4 / 3, 1e-9)
    assert (d["sigma_method"], d["n_points"]) == ("median_rbar", 4)


def series(monkeypatch, values, params=None, ch=None):
    lim = med(MEDIANS, RANGES, [5] * 4)
    row = frozen_row("2026-01-01 00:00", None, 1, cl=lim.cl, sigma=lim.sigma)
    row.update(UCL=lim.ucl, LCL=lim.lcl, N_POINTS=4, SIGMA_METHOD="median_rbar")
    FakeRepo(monkeypatch, values=values, chart=ch or chart(), limits=[row])
    with TestClient(app) as c:
        return c.get("/api/v1/charts/10/series", params=params or Q)


def test_series_points_are_medians_and_signal_beyond_the_limits(monkeypatch):
    d = series(monkeypatch, list(SAMPLE_B) + [18, 18, 18, 18, 18]).json()["data"]
    assert d["chart_type"] == "MEDIAN_XR" and [p["value"] for p in d["points"]] == [13.0, 14.0, 12.0, 15.0, 18.0]
    assert all(p["signals"] == [] for p in d["points"][:4])
    assert [(s["rule_code"], s["side"]) for s in d["points"][4]["signals"]] == [("beyond_limit", "high")]
    assert_close(d["points"][4]["ucl"], 16.2640, 1e-3)
    assert d["limits"][0]["is_trial"] is True and d["spread_chart_in_control"] is True


def test_range_gate_blocks_the_median_signals(monkeypatch):
    # median 18, but the range 20 is beyond D4 * R_bar = 8.458 (R_bar recovered as 3 sigma / A2~)
    d = series(monkeypatch, list(SAMPLE_B) + [18, 18, 18, 8, 28]).json()["data"]
    assert d["points"][4]["value"] == 18.0 and d["spread_chart_in_control"] is False
    assert d["interpretation_blocked"] is True and d["out_of_control_subgroup_ids"] == [5]
    assert all(p["signals"] == [] for p in d["points"])


def test_spread_panel_recovers_rbar_from_the_median_row(monkeypatch):
    d = series(monkeypatch, list(SAMPLE_B) + [10, 10, 10, 10, 19], params={**Q, "panel": "spread"}).json()["data"]
    lim = d["limits"][0]
    assert_close(lim["cl"], 4.0, 1e-9)
    assert_close(lim["ucl"], 8.4580, 1e-4)
    assert lim["lcl"] == 0.0 and lim["lcl_is_clamped"] is True
    p = d["points"][4]
    assert p["value"] == 9.0 and [s["rule_code"] for s in p["signals"]] == ["beyond_limit"] and d["in_control"] is False


def test_n11_unequal_and_zero_variance(monkeypatch):
    FakeRepo(monkeypatch, values=list(range(44)), chart=chart(SUBGROUP_SIZE=11, BASELINE_TO=pd.Timestamp("2026-01-01 00:44")))
    with TestClient(app) as c:
        a = c.post("/api/v1/charts/10/limits/freeze", headers=H)
        b = c.get("/api/v1/charts/10/series", params=Q)
    assert a.status_code == 400 and b.status_code == 400
    FakeRepo(monkeypatch, values=SAMPLE_B, chart=chart(SUBGROUP_MODE="time", SUBGROUP_SECONDS=420))
    with TestClient(app) as c:
        r = c.get("/api/v1/charts/10/series", params=Q)
    assert r.status_code == 409 and r.json()["code"] == "UNEQUAL_SUBGROUP_SIZE"
    FakeRepo(monkeypatch, values=[5.0] * 20, chart=chart())
    with TestClient(app) as c:
        r = c.post("/api/v1/charts/10/limits/freeze", headers=H)
    assert r.status_code == 422 and r.json()["code"] == "ZERO_VARIANCE"
