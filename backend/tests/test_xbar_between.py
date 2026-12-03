import math

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from app.errors import InsufficientData, ZeroVariance
from app.main import app
from app.spc.charts_variables import x_bar_chart_with_between_subgroup_limits as bt
from app.spc.subgroups import c4_n
from tests.fakes import FakeRepo, chart_row
from tests.fixtures import SAMPLE_B
from tests.helpers import assert_close
from tests.test_charts_api import Q, frozen_row

H = {"X-User": "alice", "X-Role": "quality_engineer"}
MEANS, S, N = [13.0, 14.0, 12.0, 15.0], [math.sqrt(2.5)] * 4, [5] * 4
TOL = 1e-3


def test_overall_of_means():
    r = bt(MEANS, S, N, "overall_of_means")
    assert_close(r.cl, 13.5, TOL)
    assert_close(r.sigma, math.sqrt(5 / 3), TOL)
    assert_close(r.sigma, 1.2910, TOL)
    assert_close(r.lcl, 9.6270, TOL)
    assert_close(r.ucl, 17.3730, TOL)
    assert r.sigma_method == "overall_of_means"


def test_mr_of_means_is_the_default():
    r = bt(MEANS, S, N)
    assert r.sigma_method == "mr_of_means"
    assert_close(r.sigma, 2 / 1.128379, TOL)
    assert_close(r.sigma, 1.7725, TOL)
    assert_close(r.lcl, 8.1826, TOL)
    assert_close(r.ucl, 18.8174, TOL)


def test_ratio_and_notices():
    r = bt(MEANS, S, N)
    within = math.sqrt(2.5) / c4_n(17) / math.sqrt(5)
    assert_close(r.sigma_within_xbar, within, 1e-9)
    assert_close(r.ratio_between_to_within, (2 / 1.128379) / within, 1e-6)
    assert r.standard_limits_adequate is False
    assert r.methods_differ is True                                 # |1.2910 - 1.7725| / 1.7725 = 27 %
    close = bt([13.0, 13.1, 12.9, 13.05], [3.0] * 4, [5] * 4)       # means move far less than within noise predicts
    assert close.ratio_between_to_within < 1.2 and close.standard_limits_adequate is True
    assert bt([2.0, 3.0, 2.5, 3.5, 2.8, 3.2], [1.0] * 6, [5] * 6).methods_differ is False   # 0.638 vs 0.531: 17 %


def test_ratio_none_when_not_computable():
    assert bt([1.0, 2.0, 4.0], [None] * 3, [1, 1, 1]).ratio_between_to_within is None       # no within estimate
    assert bt([1.0, 2.0, 4.0], [1.0, 1.0, 1.0], [5, 4, 5]).ratio_between_to_within is None   # unequal sizes
    assert bt([1.0, 2.0, 4.0], [0.0, 0.0, 0.0], [5, 5, 5]).ratio_between_to_within is None   # zero within sigma


def test_edges():
    with pytest.raises(InsufficientData) as e:
        bt([1.0, 2.0], [1.0, 1.0], [5, 5])
    assert (e.value.extra["n_found"], e.value.extra["n_required"]) == (2, 3)
    for m in ("mr_of_means", "overall_of_means"):
        with pytest.raises(ZeroVariance):
            bt([5.0, 5.0, 5.0], [1.0] * 3, [5] * 3, m)
    with pytest.raises(ValueError):
        bt(MEANS, S, N, "other")
    assert bt([1.0, 2.0, 4.0], [1.0] * 3, [5] * 3).is_trial is True


# ---- routes ----

def chart(**kw):
    base = dict(CHART_TYPE="XBAR_BETWEEN", SUBGROUP_MODE="size", SUBGROUP_SIZE=5, RULE_SET="WE",
                BASELINE_FROM=pd.Timestamp("2026-01-01 00:00"), BASELINE_TO=pd.Timestamp("2026-01-01 00:20"))
    return chart_row(**{**base, **kw})


def freeze(monkeypatch, query=""):
    FakeRepo(monkeypatch, values=SAMPLE_B, chart=chart())
    with TestClient(app) as c:
        return c.post("/api/v1/charts/10/limits/freeze" + query, headers=H)


def test_freeze_default_and_chosen_method(monkeypatch):
    d = freeze(monkeypatch).json()["data"]
    assert d["sigma_method"] == "mr_of_means" and d["n_points"] == 4
    assert_close(d["lcl"], 8.1826, TOL)
    assert_close(d["ucl"], 18.8174, TOL)
    d = freeze(monkeypatch, "?sigma_method=overall_of_means").json()["data"]
    assert d["sigma_method"] == "overall_of_means"
    assert_close(d["lcl"], 9.6270, TOL)
    assert_close(d["ucl"], 17.3730, TOL)


def test_freeze_bad_method_400_and_other_chart_types_reject_it(monkeypatch):
    assert freeze(monkeypatch, "?sigma_method=x").status_code == 400
    FakeRepo(monkeypatch, values=SAMPLE_B, chart=chart_row())
    with TestClient(app) as c:
        assert c.post("/api/v1/charts/10/limits/freeze?sigma_method=mr_of_means", headers=H).status_code == 400


def test_freeze_two_subgroups_422(monkeypatch):
    FakeRepo(monkeypatch, values=list(SAMPLE_B[:10]), chart=chart(BASELINE_TO=pd.Timestamp("2026-01-01 00:10")))
    with TestClient(app) as c:
        r = c.post("/api/v1/charts/10/limits/freeze", headers=H)
    assert r.status_code == 422 and (r.json()["n_found"], r.json()["n_required"]) == (2, 3)


def series(monkeypatch, values, method="mr_of_means", ucl=None, query=""):
    r = bt(MEANS, S, N, method)
    row = frozen_row("2026-01-01 00:00", None, 1, cl=r.cl, sigma=r.sigma)
    row.update(UCL=r.ucl if ucl is None else ucl, LCL=r.lcl, N_POINTS=4, SIGMA_METHOD=method)
    FakeRepo(monkeypatch, values=values, chart=chart(), limits=[row])
    with TestClient(app) as c:
        resp = c.get("/api/v1/charts/10/series", params=Q)
    assert resp.status_code == 200, resp.text
    return resp.json()["data"]


def test_series_ratio_warnings_and_signal(monkeypatch):
    d = series(monkeypatch, list(SAMPLE_B) + [25, 25, 25, 25, 25])        # mean 25 > 18.8174
    assert d["chart_type"] == "XBAR_BETWEEN"
    assert_close(d["ratio_between_to_within"], (2 / 1.128379) / (4.0 / 2.3259289 / math.sqrt(5)), 1e-5)   # within sigma = R_bar / d2(n) for n 2..8 (quality gate 38.3: 2.30)
    assert d["warnings"] == ["SIGMA_METHODS_DIFFER"]
    assert d["limits"][0]["sigma_method"] == "mr_of_means" and d["limits"][0]["is_trial"] is True
    assert [s["rule_code"] for s in d["points"][4]["signals"]] == ["beyond_limit"]
    assert d["spread_chart_in_control"] is True and d["interpretation_blocked"] is False


def test_series_without_frozen_row_uses_the_requested_method(monkeypatch):
    FakeRepo(monkeypatch, values=SAMPLE_B, chart=chart())
    with TestClient(app) as c:
        a = c.get("/api/v1/charts/10/series", params=Q).json()["data"]["limits"][0]
        b = c.get("/api/v1/charts/10/series", params={**Q, "sigma_method": "overall_of_means"}).json()["data"]["limits"][0]
        bad = c.get("/api/v1/charts/10/series", params={**Q, "sigma_method": "nope"})
    assert a["sigma_method"] == "mr_of_means" and b["sigma_method"] == "overall_of_means" and bad.status_code == 400
    assert_close(b["ucl"], 17.3730, TOL)
    assert a["is_trial"] is True and b["is_trial"] is True


def test_other_chart_types_have_no_ratio(monkeypatch):
    FakeRepo(monkeypatch, values=[1, 2, 3, 4, 5], chart=chart_row())
    with TestClient(app) as c:
        d = c.get("/api/v1/charts/10/series", params=Q).json()["data"]
    assert d["ratio_between_to_within"] is None
