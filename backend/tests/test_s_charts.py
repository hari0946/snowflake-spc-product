import json
import math

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient
from jsonschema import Draft202012Validator
from scipy.stats import chi2

from app.errors import InsufficientData, InvalidInput, ZeroVariance
from app.main import app
from app.models.charts import SeriesOut, SpreadSeriesOut
from app.spc import constants
from app.spc.charts_variables import (normality_warning, s2_variance_chart as s2, s_chart, x_bar_chart_with_s)
from tests.fakes import FakeRepo, chart_row
from tests.fixtures import SAMPLE_B
from tests.helpers import assert_close
from tests.test_charts_api import Q, frozen_row

H = {"X-User": "alice", "X-Role": "quality_engineer"}
S5 = math.sqrt(2.5)                                   # Sample B: every subgroup s = 1.5811
SPREAD = {**Q, "panel": "spread"}


# ---------------- S chart ----------------

def test_s_chart_sample_b():
    r = s_chart([S5] * 4, [5] * 4)
    assert_close(r.sbar, 1.5811) and r.n == 5
    assert_close(r.cl[0], 1.5811)
    assert_close(constants.B4(5), 2.0890)
    assert_close(r.ucl[0], 3.3030)
    assert r.lcl[0] == 0.0 and r.lcl_is_clamped[0] is True
    assert_close(r.sigma, S5 / constants.c4(5), 1e-9)
    assert r.is_trial is True


def test_s_chart_n10_lcl():
    r = s_chart([S5] * 4, [10] * 4)
    assert_close(constants.B3(10), 0.2837)
    assert_close(r.lcl[0], 0.4486) and r.lcl_is_clamped[0] is False


def test_s_chart_zone_sigma():
    r = s_chart([S5] * 4, [5] * 4)
    c4 = constants.c4(5)
    assert_close(r.sigma_s[0], S5 * math.sqrt(1 - c4 ** 2) / c4, 1e-9)
    assert_close(r.zone_upper[1][0], r.cl[0] + 2 * r.sigma_s[0], 1e-9)


def test_s_chart_unequal_n_per_point_with_pooled_sigma():
    sizes, sd = [4, 6, 9], [1.0, 2.0, 1.5]
    r = s_chart(sd, sizes)
    dof = sum(n - 1 for n in sizes)
    pooled = math.sqrt(sum((n - 1) * s * s for n, s in zip(sizes, sd)) / dof) / constants.c4_exact(dof + 1)
    assert r.n is None
    assert_close(r.sigma, pooled, 1e-9)
    for i, n in enumerate(sizes):
        c4 = constants.c4(n)
        assert_close(r.cl[i], c4 * pooled, 1e-9)
        assert_close(r.ucl[i], (c4 + 3 * math.sqrt(1 - c4 ** 2)) * pooled, 1e-9)
        assert_close(r.lcl[i], max(0.0, c4 - 3 * math.sqrt(1 - c4 ** 2)) * pooled, 1e-9)
    assert r.lcl_is_clamped == [True, False, False]                  # B3 = 0 for n <= 5, positive from n = 6


def test_s_chart_edges():
    with pytest.raises(InvalidInput):
        s_chart([float("nan")] * 2, [1, 1])
    with pytest.raises(ZeroVariance):
        s_chart([0.0, 0.0], [5, 5])
    with pytest.raises(ZeroVariance):
        s_chart([0.0, 0.0], [5, 6])
    with pytest.raises(InsufficientData):
        s_chart([], [])
    assert s_chart([np.nan, 1.0], [1, 5], 1.0).valid == [False, True]


def chart_s(**kw):
    base = dict(CHART_TYPE="XBAR_S", SUBGROUP_MODE="size", SUBGROUP_SIZE=5, RULE_SET="WE",
                BASELINE_FROM=pd.Timestamp("2026-01-01 00:00"), BASELINE_TO=pd.Timestamp("2026-01-01 00:20"))
    return chart_row(**{**base, **kw})


def spread_s(monkeypatch, values, params=None, ch=None, rows=True):
    lim = x_bar_chart_with_s([13, 14, 12, 15], [S5] * 4, [5] * 4)
    row = frozen_row("2026-01-01 00:00", None, 1, cl=lim.cl, sigma=lim.sigma)
    row.update(UCL=lim.ucl, LCL=lim.lcl, N_POINTS=4, SIGMA_METHOD="sbar")
    FakeRepo(monkeypatch, values=values, chart=ch or chart_s(), limits=[row] if rows else [])
    with TestClient(app) as c:
        return c.get("/api/v1/charts/10/series", params=params or SPREAD)


def group(sd):                      # five readings with sample standard deviation sd (centred, symmetric)
    base = np.array([-1.0, 1.0, -1.0, 1.0, 0.0])
    x = base / np.std(base, ddof=1) * sd
    return (10.0 + x).tolist()


def test_s_panel_in_control_and_limits(monkeypatch):
    r = spread_s(monkeypatch, SAMPLE_B)
    assert r.status_code == 200, r.text
    d = r.json()["data"]
    Draft202012Validator(SpreadSeriesOut.model_json_schema()).validate(d)
    assert d["panel"] == "spread" and d["chart_type"] == "XBAR_S" and d["in_control"] is True
    assert_close(d["points"][0]["value"], 1.5811)
    lim = d["limits"][0]
    assert_close(lim["cl"], 1.5811)
    assert_close(lim["ucl"], 3.3030)
    assert lim["lcl"] == 0.0 and lim["lcl_is_clamped"] is True and lim["is_trial"] is True
    assert_close(lim["sigma"], S5 / constants.c4(5), 1e-9)
    assert d["warnings"] == []                                            # no resolution test for the S chart


def test_s_panel_signals(monkeypatch):
    d = spread_s(monkeypatch, list(SAMPLE_B) + group(3.5)).json()["data"]
    p = d["points"][4]
    assert_close(p["value"], 3.5)
    assert [(s["rule_code"], s["side"]) for s in p["signals"]] == [("beyond_limit", "high")] and d["in_control"] is False
    d = spread_s(monkeypatch, list(SAMPLE_B) + [10.0] * 5).json()["data"]
    assert d["points"][4]["value"] == 0.0 and d["points"][4]["signals"] == [] and d["in_control"] is True  # clamped floor


def test_s_panel_unequal_sizes_get_their_own_limits(monkeypatch):
    # frozen from n = 5; the window has 7-minute buckets of sizes 7, 7, 6: each size gets c4(n) sigma hat limits
    lim = x_bar_chart_with_s([13, 14, 12, 15], [S5] * 4, [5] * 4)
    row = frozen_row("2026-01-01 00:00", None, 1, cl=lim.cl, sigma=lim.sigma)
    row.update(UCL=lim.ucl, LCL=lim.lcl, N_POINTS=4, SIGMA_METHOD="sbar")
    FakeRepo(monkeypatch, values=SAMPLE_B, limits=[row],
             chart=chart_s(SUBGROUP_MODE="time", SUBGROUP_SECONDS=420))
    with TestClient(app) as c:
        d = c.get("/api/v1/charts/10/series", params=SPREAD).json()["data"]
    assert [p["n"] for p in d["points"]] == [7, 7, 6]
    w = lim.sigma * math.sqrt(7)                                          # n_ref = 7: the baseline window's first size
    for p in d["points"]:
        c4 = constants.c4(p["n"])
        assert_close(p["cl"], c4 * w, 1e-9)
        assert_close(p["ucl"], (c4 + 3 * math.sqrt(1 - c4 ** 2)) * w, 1e-9)


def test_s_panel_rejects_other_chart_types_and_n1(monkeypatch):
    r = spread_s(monkeypatch, SAMPLE_B, ch=chart_row(CHART_TYPE="XBAR_BETWEEN"))
    assert r.status_code == 400 and "XBAR_S" in r.json()["detail"]
    assert spread_s(monkeypatch, SAMPLE_B, ch=chart_s(SUBGROUP_SIZE=1)).status_code == 400


# ---------------- S2 chart ----------------

def test_s2_sample_b():
    r = s2([2.5] * 4, [5] * 4)
    assert_close(chi2.ppf(0.99865, 4), 17.8004, 1e-3)
    assert_close(chi2.ppf(0.00135, 4), 0.1058, 1e-3)
    assert_close(r.cl, 2.5, 1e-3)
    assert_close(r.ucl, 11.1253, 1e-3)
    assert_close(r.lcl, 0.0661, 1e-3)
    assert r.alpha == 0.0027 and r.df == 4 and r.lcl > 0 and r.is_trial is True


def test_s2_n2_df1():
    assert_close(chi2.ppf(0.99865, 1), 10.2728, 1e-3)
    assert_close(s2([2.5] * 4, [2] * 4).ucl, 25.6820, 1e-3)


def test_s2_pooled_variance_and_per_point_df():
    v, n = [1.0, 4.0, 2.0], [3, 6, 4]
    r = s2(v, n)
    pooled = (2 * 1.0 + 5 * 4.0 + 3 * 2.0) / 10
    assert_close(r.cl, pooled, 1e-12) and r.n is None
    for i, ni in enumerate(n):
        assert_close(r.point_ucl[i], pooled * chi2.ppf(1 - 0.00135, ni - 1) / (ni - 1), 1e-9)
        assert_close(r.point_lcl[i], pooled * chi2.ppf(0.00135, ni - 1) / (ni - 1), 1e-9)


def test_s2_edges():
    with pytest.raises(InvalidInput):
        s2([float("nan")] * 3, [1, 1, 1])
    with pytest.raises(ZeroVariance):
        s2([0.0, 0.0], [5, 5])
    with pytest.raises(InsufficientData):
        s2([], [])
    with pytest.raises(ValueError):
        s2([1.0], [5], 1.5)


def test_normality_warning():
    rng = np.random.default_rng(1)
    normal = rng.normal(0, 1, 60)
    skew = rng.exponential(1, 60)
    keys = [f"g{i // 5}" for i in range(60)]
    assert normality_warning(normal, keys) is False
    assert normality_warning(skew, keys) is True
    assert normality_warning([1, 2], ["a", "a"]) is None                      # fewer than 3 centred readings
    assert normality_warning([5.0] * 6, ["a"] * 3 + ["b"] * 3) is None        # no variation


def chart_s2(**kw):
    base = dict(CHART_TYPE="S2", SUBGROUP_MODE="size", SUBGROUP_SIZE=5, RULE_SET="WE",
                BASELINE_FROM=pd.Timestamp("2026-01-01 00:00"), BASELINE_TO=pd.Timestamp("2026-01-01 00:20"))
    return chart_row(**{**base, **kw})


def test_s2_freeze_stores_pooled_variance_limits(monkeypatch):
    FakeRepo(monkeypatch, values=SAMPLE_B, chart=chart_s2())
    with TestClient(app) as c:
        r = c.post("/api/v1/charts/10/limits/freeze", headers=H)
    assert r.status_code == 201, r.text
    d = r.json()["data"]
    assert_close(d["cl"], 2.5, 1e-3)
    assert_close(d["ucl"], 11.1253, 1e-3)
    assert_close(d["lcl"], 0.0661, 1e-3)
    assert (d["sigma_method"], d["n_points"]) == ("s2_chi2", 4)


def s2_series(monkeypatch, values, ch=None):
    row = frozen_row("2026-01-01 00:00", None, 1, cl=2.5, sigma=S5)
    row.update(UCL=11.1253, LCL=0.0661, N_POINTS=4, SIGMA_METHOD="s2_chi2")
    FakeRepo(monkeypatch, values=values, chart=ch or chart_s2(), limits=[row])
    with TestClient(app) as c:
        return c.get("/api/v1/charts/10/series", params=Q)


def test_s2_series(monkeypatch):
    r = s2_series(monkeypatch, list(SAMPLE_B) + group(5.0))                  # variance 25 > 11.1253
    assert r.status_code == 200, r.text
    d = r.json()["data"]
    Draft202012Validator(SeriesOut.model_json_schema()).validate(d)
    assert d["chart_type"] == "S2" and len(d["points"]) == 5
    assert_close(d["points"][0]["value"], 2.5, 1e-9)
    p = d["points"][4]
    assert_close(p["value"], 25.0, 1e-9)
    assert [(s["rule_code"], s["side"]) for s in p["signals"]] == [("beyond_limit", "high")]
    assert all(q["signals"] == [] for q in d["points"][:4]) and p["z"] is None
    assert_close(p["ucl"], 2.5 * chi2.ppf(1 - 0.00135, 4) / 4, 1e-9)
    lim = d["limits"][0]
    assert lim["alpha"] == 0.0027 and lim["df"] == 4 and lim["is_trial"] is True
    assert isinstance(d["normality_warning"], bool) or d["normality_warning"] is None
    assert d["spread_chart_in_control"] is True


def test_s2_low_side_signal_is_possible(monkeypatch):
    d = s2_series(monkeypatch, list(SAMPLE_B) + group(0.1)).json()["data"]        # variance 0.01 < LCL 0.0661
    assert [(s["rule_code"], s["side"]) for s in d["points"][4]["signals"]] == [("beyond_limit", "low")]


def test_s2_n1_is_400_and_trial_without_frozen_row(monkeypatch):
    FakeRepo(monkeypatch, values=SAMPLE_B, chart=chart_s2(SUBGROUP_SIZE=1))
    with TestClient(app) as c:
        assert c.get("/api/v1/charts/10/series", params=Q).status_code == 400
    FakeRepo(monkeypatch, values=SAMPLE_B, chart=chart_s2())
    with TestClient(app) as c:
        d = c.get("/api/v1/charts/10/series", params=Q).json()["data"]
    assert d["limits"][0]["is_trial"] is True and d["limits"][0]["alpha"] == 0.0027
    assert all(p["signals"] == [] for p in d["points"])


def test_other_charts_have_no_normality_warning(monkeypatch):
    FakeRepo(monkeypatch, values=SAMPLE_B, chart=chart_s())
    with TestClient(app) as c:
        assert c.get("/api/v1/charts/10/series", params=Q).json()["data"]["normality_warning"] is None
