import math

import pandas as pd
import pytest
from fastapi.testclient import TestClient

from app.errors import InsufficientData, InvalidInput, ZeroVariance
from app.main import app
from app.spc.charts_variables import standardized_x_bar_chart as sx, standardized_z
from app.spc.subgroups import c4_n, limits_for_variable_subgroup_sizes as var
from tests.fakes import FakeRepo, chart_row
from tests.fixtures import SAMPLE_B
from tests.helpers import assert_close
from tests.test_charts_api import Q, frozen_row

H = {"X-User": "alice", "X-Role": "quality_engineer"}


def test_source_example_and_correct_within_sigma():
    assert_close(standardized_z([14.0], [5], 13.5, 1.5811)[0], 0.7071)
    sigma = 1.5811 / c4_n(17)
    assert_close(sigma, 1.6060)
    assert_close(standardized_z([14.0], [5], 13.5, 1.5811 / c4_n(17))[0], 0.6962)


def test_boundary_values():
    assert standardized_z([13.5], [5], 13.5, 1.6)[0] == 0.0
    assert standardized_z([3.0], [4], 0.0, 2.0)[0] == 3.0                         # sigma / sqrt(4) = 1: Z is exactly 3
    assert_close(standardized_z([14.0], [1], 13.5, 2.0)[0], 0.25, 1e-12)           # n = 1 uses sigma directly
    with pytest.raises(ZeroVariance):
        standardized_z([1.0], [5], 0.0, 0.0)


def test_baseline_mu_and_pooled_sigma():
    r = sx([13.0, 14.0, 12.0, 15.0], [1.5811388300841898] * 4, [5] * 4)
    assert_close(r.mu, 13.5) and r.k == 4 and r.is_trial is True
    assert_close(r.sigma_within, 1.5811388300841898 / c4_n(17), 1e-12)             # pooled, never the overall s of all readings
    assert_close(r.z[1], 0.5 / (r.sigma_within / math.sqrt(5)), 1e-12)
    # unequal sizes: mu weighted by n, sigma pooled with n_i - 1
    u = sx([10.0, 12.0, 11.0], [1.0, 2.0, 1.5], [4, 5, 6])
    v = var([4, 5, 6], [10.0, 12.0, 11.0], [1.0, 2.0, 1.5])
    assert_close(u.mu, v.cl, 1e-12)
    assert_close(u.sigma_within, v.sigma, 1e-12)
    assert sx([10.0, 12.0, 14.0], [None, 1.0, 1.0], [1, 4, 4]).sigma_within == pytest.approx(1.0 / c4_n(7))   # n = 1 adds nothing


def test_edges():
    with pytest.raises(ZeroVariance):
        sx([1.0, 2.0], [0.0, 0.0], [5, 5])
    with pytest.raises(InsufficientData):
        sx([1.0, 2.0], [None, None], [1, 1])
    with pytest.raises(InsufficientData):
        sx([], [], [])


# ---- routes ----

def chart(**kw):
    base = dict(CHART_TYPE="XBAR_Z", SUBGROUP_MODE="size", SUBGROUP_SIZE=5, RULE_SET="WE",
                BASELINE_FROM=pd.Timestamp("2026-01-01 00:00"), BASELINE_TO=pd.Timestamp("2026-01-01 00:20"))
    return chart_row(**{**base, **kw})


def frozen_series(monkeypatch, values, **kw):
    r = sx([13.0, 14.0, 12.0, 15.0], [1.5811388300841898] * 4, [5] * 4)
    row = frozen_row("2026-01-01 00:00", None, 1, cl=r.mu, sigma=r.sigma_within)
    row.update(UCL=r.mu + 1, LCL=r.mu - 1, N_POINTS=4, SIGMA_METHOD="standardized_pooled")
    FakeRepo(monkeypatch, values=values, chart=kw.get("ch") or chart(), limits=[row])
    with TestClient(app) as c:
        return c.get("/api/v1/charts/10/series", params=Q), r


def test_freeze_stores_mu_and_sigma(monkeypatch):
    FakeRepo(monkeypatch, values=SAMPLE_B, chart=chart())
    with TestClient(app) as c:
        resp = c.post("/api/v1/charts/10/limits/freeze", headers=H)
    d = resp.json()["data"]
    assert resp.status_code == 201, resp.text
    assert_close(d["cl"], 13.5)
    assert_close(d["sigma"], 1.5811 / c4_n(17), 1e-4)
    assert (d["sigma_method"], d["n_points"]) == ("standardized_pooled", 4)


def test_series_shows_z_against_fixed_limits(monkeypatch):
    resp, r = frozen_series(monkeypatch, list(SAMPLE_B) + [14, 14, 14, 14, 14])
    assert resp.status_code == 200, resp.text
    d = resp.json()["data"]
    lim = d["limits"][0]
    assert (lim["cl"], lim["ucl"], lim["lcl"]) == (0.0, 3.0, -3.0)
    assert_close(lim["mu"], 13.5)
    assert_close(lim["sigma_within"], r.sigma_within, 1e-12)
    p = d["points"][4]
    assert p["n"] == 5 and p["xbar"] == 14.0
    assert_close(p["z"], 0.6962, 1e-4) and p["signals"] == []


def test_zone_rules_apply_to_z_and_beyond_limit_flags(monkeypatch):
    resp, r = frozen_series(monkeypatch, list(SAMPLE_B) + [20, 20, 20, 20, 20])       # Z = 6.5 / 0.7182 = 9
    p = resp.json()["data"]["points"][4]
    assert "beyond_limit" in [s["rule_code"] for s in p["signals"]] and p["z"] > 3


def test_unequal_sizes_one_distribution(monkeypatch):
    # 7-minute buckets: sizes 7, 7, 6 with the row frozen from n = 5: Z uses each subgroup's own n
    resp, r = frozen_series(monkeypatch, SAMPLE_B, ch=chart(SUBGROUP_MODE="time", SUBGROUP_SECONDS=420))
    d = resp.json()["data"]
    for p in d["points"]:
        assert_close(p["z"], (p["xbar"] - r.mu) / (r.sigma_within / math.sqrt(p["n"])), 1e-9)
    assert [p["n"] for p in d["points"]] == [7, 7, 6]


def test_zero_variance_and_n1(monkeypatch):
    FakeRepo(monkeypatch, values=[5.0] * 20, chart=chart())
    with TestClient(app) as c:
        r = c.post("/api/v1/charts/10/limits/freeze", headers=H)
    assert r.status_code == 422 and r.json()["code"] == "ZERO_VARIANCE"
    FakeRepo(monkeypatch, values=SAMPLE_B, chart=chart(SUBGROUP_SIZE=1))
    with TestClient(app) as c:
        assert c.post("/api/v1/charts/10/limits/freeze", headers=H).status_code == 422                # no within sigma can be pooled


def test_other_charts_do_not_get_mu(monkeypatch):
    FakeRepo(monkeypatch, values=SAMPLE_B, chart=chart(CHART_TYPE="XBAR_S_VARIABLE"), limits=[])
    with TestClient(app) as c:
        d = c.get("/api/v1/charts/10/series", params=Q).json()["data"]
    assert d["limits"][0]["mu"] is None and d["limits"][0]["cl"] != 0.0
