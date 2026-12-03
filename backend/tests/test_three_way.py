import math

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from app.errors import InsufficientData, InvalidInput, ZeroVariance
from app.main import app
from app.spc import constants
from app.spc.charts_variables import three_way_chart_between_and_within as tw
from tests.fakes import FakeRepo, chart_row
from tests.fixtures import SAMPLE_B
from tests.helpers import assert_close
from tests.test_charts_api import Q, frozen_row

H = {"X-User": "alice", "X-Role": "quality_engineer"}
TOL = 2e-3
MEANS, RANGES, SDS, SIZES = [13.0, 14.0, 12.0, 15.0], [4.0] * 4, [math.sqrt(2.5)] * 4, [5] * 4


def test_sample_b():
    r = tw(MEANS, RANGES, SDS, SIZES)
    assert r.within_method == "rbar" and r.equal_n and not r.approximate
    assert_close(r.sigma_within, 4 / 2.3259, TOL)
    assert_close(r.sigma_within, 1.7197, TOL)
    assert_close(r.mrbar_of_means, 2.0)
    assert_close(r.sigma_xbar, 1.7725, TOL)
    assert_close(r.sigma_between, 1.5969, TOL)
    assert_close(r.sigma_bw, 2.3468, TOL)
    assert_close(r.pct_between, 46.3, 0.05)
    assert_close(r.ucl - r.cl, 5.3174, TOL)
    assert_close(r.cl, 13.5, TOL)
    assert r.between_clamped is False and r.is_trial is True
    assert abs(r.sigma_xbar - 2 / 1.128) > 4e-4                          # 1.7730 with the rounded constant: not allowed


def test_means_all_equal_clamps_the_between_component():
    r = tw([13.0, 13.0, 13.0], [4.0] * 3, [1.5] * 3, [5] * 3)
    assert r.sigma_xbar == 0.0 and r.sigma_between == 0.0 and r.between_clamped is True and r.pct_between == 0.0
    assert_close(r.sigma_bw, r.sigma_within, 1e-12)


def test_clamped_when_means_scatter_less_than_within_noise_predicts():
    r = tw([13.0, 13.1, 13.0, 13.1], [8.0] * 4, [3.0] * 4, [5] * 4)
    assert r.between_clamped is True and r.sigma_between == 0.0 and r.pct_between == 0.0


def test_large_equal_n_uses_sbar():
    r = tw([10.0, 11.0, 10.5], [6.0] * 3, [2.0] * 3, [9] * 3)
    assert r.within_method == "sbar" and r.sbar == 2.0 and r.rbar is None
    assert_close(r.sigma_within, 2.0 / constants.c4_exact(9), 1e-9)
    assert tw([10.0, 11.0, 10.5], [6.0] * 3, [2.0] * 3, [8] * 3).within_method == "rbar"          # 8 still uses R


def test_unequal_n_pooled_and_harmonic_mean_flagged_approximate():
    sizes, sd = [3, 5, 8], [1.0, 2.0, 1.5]
    r = tw([10.0, 12.0, 11.0], [2.0, 5.0, 4.0], sd, sizes)
    harmonic = 3 / (1 / 3 + 1 / 5 + 1 / 8)
    dof = sum(n - 1 for n in sizes)
    pooled = math.sqrt(sum((n - 1) * s * s for n, s in zip(sizes, sd)) / dof) / constants.c4_exact(dof + 1)
    assert r.within_method == "pooled" and r.approximate is True and not r.equal_n
    assert_close(r.n, harmonic, 1e-12)
    assert_close(r.sigma_within, pooled, 1e-9)
    assert_close(r.sigma_between ** 2, max(0.0, r.sigma_xbar ** 2 - pooled ** 2 / harmonic), 1e-9)


def test_edges():
    with pytest.raises(InvalidInput):
        tw([1.0, 2.0, 3.0], [np.nan] * 3, [np.nan] * 3, [1, 1, 1])
    with pytest.raises(InsufficientData):
        tw([1.0], [1.0], [1.0], [5])
    with pytest.raises(InsufficientData):                     # guardrail 48.2: fewer than 3 subgroups
        tw([1.0, 2.0], [1.0, 1.0], [1.0, 1.0], [5, 5])
    with pytest.raises(ZeroVariance):
        tw([1.0, 2.0, 3.0], [0.0] * 3, [0.0] * 3, [5, 5, 5])


# ---- routes ----

def chart(**kw):
    base = dict(CHART_TYPE="THREE_WAY", SUBGROUP_MODE="size", SUBGROUP_SIZE=5, RULE_SET="WE",
                BASELINE_FROM=pd.Timestamp("2026-01-01 00:00"), BASELINE_TO=pd.Timestamp("2026-01-01 00:20"))
    return chart_row(**{**base, **kw})


def frozen(monkeypatch, values, ch=None, rows=True):
    r = tw(MEANS, RANGES, SDS, SIZES)
    row = frozen_row("2026-01-01 00:00", None, 1, cl=r.cl, sigma=r.sigma_xbar)
    row.update(UCL=r.ucl, LCL=r.lcl, N_POINTS=4, SIGMA_METHOD="three_way")
    FakeRepo(monkeypatch, values=values, chart=ch or chart(), limits=[row] if rows else [])


def get(path, params=None):
    with TestClient(app) as c:
        return c.get(path, params=params or Q)


def test_freeze_stores_the_means_limits(monkeypatch):
    FakeRepo(monkeypatch, values=SAMPLE_B, chart=chart())
    with TestClient(app) as c:
        r = c.post("/api/v1/charts/10/limits/freeze", headers=H)
    d = r.json()["data"]
    assert r.status_code == 201, r.text
    assert_close(d["cl"], 13.5, TOL)
    assert_close(d["ucl"] - d["cl"], 5.3174, TOL)
    assert_close(d["sigma"], 1.7725, TOL)
    assert (d["sigma_method"], d["n_points"]) == ("three_way", 4)


def test_variance_components_route(monkeypatch):
    FakeRepo(monkeypatch, values=SAMPLE_B, chart=chart())
    d = get("/api/v1/charts/10/variance-components").json()["data"]
    assert_close(d["sigma_within"], 1.7197, TOL)
    assert_close(d["sigma_between"], 1.5969, TOL)
    assert_close(d["sigma_bw"], 2.3468, TOL)
    assert_close(d["pct_between"], 46.3, 0.05)
    assert d["between_clamped"] is False and d["approximate"] is False and d["within_method"] == "rbar"
    assert d["n_subgroups"] == 4


def test_variance_components_errors(monkeypatch):
    FakeRepo(monkeypatch, values=SAMPLE_B, chart=chart_row())                      # I_MR
    assert get("/api/v1/charts/10/variance-components").status_code == 400
    FakeRepo(monkeypatch, values=SAMPLE_B, chart=chart(BASELINE_FROM=None, BASELINE_TO=None))
    r = get("/api/v1/charts/10/variance-components")
    assert r.status_code == 409 and r.json()["code"] == "BASELINE_NOT_SET"
    FakeRepo(monkeypatch, values=SAMPLE_B, chart=chart(SUBGROUP_SIZE=1))
    assert get("/api/v1/charts/10/variance-components").status_code == 400


def test_panel_main_is_the_means_chart(monkeypatch):
    frozen(monkeypatch, list(SAMPLE_B) + [20, 20, 20, 20, 20])
    d = get("/api/v1/charts/10/series").json()["data"]
    assert d["chart_type"] == "THREE_WAY" and [p["value"] for p in d["points"]] == [13.0, 14.0, 12.0, 15.0, 20.0]
    assert_close(d["points"][4]["ucl"] - 13.5, 5.3174, TOL)
    assert [s["rule_code"] for s in d["points"][4]["signals"]] == ["beyond_limit"]
    assert d["limits"][0]["sigma_method"] == "three_way"


def test_panel_mr_of_means(monkeypatch):
    frozen(monkeypatch, list(SAMPLE_B) + [20, 20, 20, 20, 20])
    d = get("/api/v1/charts/10/series", {**Q, "panel": "mr_of_means"}).json()["data"]
    assert d["panel"] == "mr_of_means" and d["chart_type"] == "THREE_WAY"
    assert [p["value"] for p in d["points"]] == [1.0, 2.0, 3.0, 5.0]               # |14-13|, |12-14|, |15-12|, |20-15|
    lim = d["limits"][0]
    assert_close(lim["cl"], 2.0, 1e-9)
    assert_close(lim["ucl"], 3.266532 * 2.0, 1e-5)
    assert lim["lcl"] == 0.0 and lim["lcl_is_clamped"] is True
    assert [s["rule_code"] for s in d["points"][3]["signals"]] == [] and d["in_control"] is True    # 5 < 6.53


def test_panel_within_uses_r_for_equal_n(monkeypatch):
    frozen(monkeypatch, list(SAMPLE_B) + [10, 10, 10, 10, 19])
    d = get("/api/v1/charts/10/series", {**Q, "panel": "within"}).json()["data"]
    assert d["panel"] == "within"
    assert_close(d["limits"][0]["cl"], 4.0)
    assert_close(d["limits"][0]["ucl"], 8.4580, 1e-4)
    assert d["points"][4]["value"] == 9.0 and [s["rule_code"] for s in d["points"][4]["signals"]] == ["beyond_limit"]
    assert d["in_control"] is False


def test_panel_within_uses_s_for_large_n(monkeypatch):
    values = list(np.tile([0.0, 2.0, 1.0, 3.0, 0.0, 2.0, 1.0, 3.0, 2.0], 3))      # 3 subgroups of 9
    FakeRepo(monkeypatch, values=values, chart=chart(SUBGROUP_SIZE=9, BASELINE_TO=pd.Timestamp("2026-01-01 00:27")), limits=[])
    d = get("/api/v1/charts/10/series", {**Q, "panel": "within"}).json()["data"]
    sbar = float(np.std([0.0, 2.0, 1.0, 3.0, 0.0, 2.0, 1.0, 3.0, 2.0], ddof=1))
    assert_close(d["limits"][0]["cl"], sbar, 1e-9)
    assert d["limits"][0]["is_trial"] is True and d["points"][0]["n"] == 9


def test_panel_values_are_validated(monkeypatch):
    frozen(monkeypatch, SAMPLE_B)
    assert get("/api/v1/charts/10/series", {**Q, "panel": "x"}).status_code == 400
    assert get("/api/v1/charts/10/series", {**Q, "panel": "spread"}).status_code == 400          # not a THREE_WAY panel
    FakeRepo(monkeypatch, values=SAMPLE_B, chart=chart_row())
    for panel in ("mr_of_means", "within"):
        assert get("/api/v1/charts/10/series", {**Q, "panel": panel}).status_code == 400          # other chart types


def test_zero_variance_n1_and_unequal(monkeypatch):
    FakeRepo(monkeypatch, values=[5.0] * 20, chart=chart())
    with TestClient(app) as c:
        r = c.post("/api/v1/charts/10/limits/freeze", headers=H)
    assert r.status_code == 422 and r.json()["code"] == "ZERO_VARIANCE"
    FakeRepo(monkeypatch, values=SAMPLE_B, chart=chart(SUBGROUP_SIZE=1))
    with TestClient(app) as c:
        assert c.post("/api/v1/charts/10/limits/freeze", headers=H).status_code == 400
    FakeRepo(monkeypatch, values=SAMPLE_B, chart=chart(SUBGROUP_MODE="time", SUBGROUP_SECONDS=420), limits=[])
    d = get("/api/v1/charts/10/variance-components").json()["data"]               # unequal n works, flagged approximate
    assert d["approximate"] is True and d["within_method"] == "pooled"
