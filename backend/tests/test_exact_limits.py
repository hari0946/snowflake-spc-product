import pandas as pd
import pytest
from fastapi.testclient import TestClient
from jsonschema import Draft202012Validator
from scipy.stats import binom, poisson

from app.errors import ZeroVariance
from app.main import app
from app.models.charts import SeriesOut
from app.spc.charts_attribute import exact_probability_limits
from tests.fakes import FakeRepo, chart_row, inspections_frame
from tests.helpers import assert_close
from tests.test_charts_api import frozen_row

Q = {"from": "2026-01-01T00:00:00Z", "to": "2026-01-02T00:00:00Z"}


def test_the_row_example():
    r = exact_probability_limits("binomial", 5.0, 100)
    assert [round(float(binom.cdf(k, 100, 0.05)), 5) for k in (11, 12, 13)] == [0.99573, 0.99854, 0.99954]
    assert r.ucl == 13 and r.lcl is None
    assert_close(r.achieved_alpha_upper, 0.00046, 1e-5)                              # 0.046 %
    assert_close(r.three_sigma_ucl, 11.5383, 1e-4)
    assert_close(r.p_zero, 0.00592, 1e-5) and r.p_zero > 0.00135


def test_poisson_boundary():
    r = exact_probability_limits("poisson", 4.0)
    assert r.ucl == 11 and r.lcl is None
    assert_close(float(poisson.cdf(10, 4.0)), 0.99716, 1e-5)
    assert r.achieved_alpha_upper == pytest.approx(float(poisson.sf(11, 4.0)))


def test_lower_limit_when_it_exists():
    r = exact_probability_limits("poisson", 30.0)
    assert r.lcl == 15 and r.achieved_alpha_lower == pytest.approx(float(poisson.cdf(14, 30.0))) and r.achieved_alpha_lower <= 0.00135
    assert float(poisson.cdf(15, 30.0)) > 0.00135                                  # 16 would break the tail bound
    b = exact_probability_limits("binomial", 500.0, 1000)
    assert (b.lcl, b.ucl) == (453, 547) and b.achieved_alpha_upper <= 0.00135


def test_edges():
    for a in (("binomial", 0.0, 100), ("binomial", 100.0, 100), ("poisson", 0.0, None)):
        with pytest.raises(ZeroVariance):
            exact_probability_limits(*a)
    for a in (("binomial", 5.0, 0), ("binomial", 200.0, 100), ("poisson", -1.0, None), ("gamma", 1.0, None)):
        with pytest.raises(ValueError):
            exact_probability_limits(*a)
    with pytest.raises(ValueError):
        exact_probability_limits("poisson", 4.0, alpha=1.0)
    assert exact_probability_limits("binomial", 0.05 * 10 ** 7, 10 ** 7).ucl > 0.05 * 10 ** 7      # very large n works directly


# ---- routes ----

def row(**kw):
    return chart_row(**{**dict(SUBGROUP_MODE="column", RULE_SET="WE", BASELINE_FROM=None, BASELINE_TO=None), **kw})


def get(params=None):
    with TestClient(app) as c:
        return c.get("/api/v1/charts/10/series", params={**Q, **(params or {})})


def frozen(cl, ucl, sigma):
    r = frozen_row("2026-01-01", None, 1, cl=cl, sigma=sigma)
    r.update(UCL=ucl, LCL=0.0, N_POINTS=25, SIGMA_METHOD="binomial")
    return r


def test_np_chart_exact_signals(monkeypatch):
    # n = 100, p-bar = 0.05 (CL 5): exact UCL 13 (signal at 14); the 3-sigma UCL 11.54 would flag 12 and 13
    fake = FakeRepo(monkeypatch, values=[], chart=row(CHART_TYPE="NP_CHART"), limits=[frozen(5.0, 11.5383, 2.179)])
    fake.inspections = inspections_frame([5, 12, 13, 14, 20], [100] * 5)
    d = get({"limit_form": "probability"}).json()["data"]
    Draft202012Validator(SeriesOut.model_json_schema()).validate(d)
    assert [any(s["rule_code"] == "beyond_limit" for s in p["signals"]) for p in d["points"]] == [False, False, False, True, True]
    assert d["points"][0]["ucl_count"] == 13 and d["points"][0]["lcl_count"] is None and d["points"][0]["ucl"] == 13
    lim = d["limits"][0]
    assert lim["ucl"] == 13 and lim["limit_form"] == "probability" and lim["achieved_alpha_lower"] is None
    assert_close(lim["achieved_alpha_upper"], 0.00046, 1e-5)
    assert_close(lim["three_sigma_ucl"], 11.5383, 1e-3)
    std = get().json()["data"]                                                       # default stays the 3-sigma form
    assert [bool(p["signals"]) for p in std["points"]] == [False, True, True, True, True]


def test_p_and_u_per_point_and_c(monkeypatch):
    fake = FakeRepo(monkeypatch, values=[], chart=row(CHART_TYPE="P_CHART"), limits=[frozen(0.05, 0.1, 0.2179)])
    fake.inspections = inspections_frame([5, 14, 14], [100, 100, 400])               # 14/400 is far inside; 14/100 is above exact UCL 13/100
    p = get({"limit_form": "probability"}).json()["data"]["points"]
    assert [bool(x["signals"]) for x in p] == [False, True, False] and p[0]["ucl"] == pytest.approx(0.13)
    assert p[2]["ucl_count"] == binom.ppf(0.99865, 400, 0.05) and p[2]["ucl"] == pytest.approx(p[2]["ucl_count"] / 400)
    fake = FakeRepo(monkeypatch, values=[], chart=row(CHART_TYPE="C_CHART"), limits=[frozen(4.0, 10.0, 2.0)])
    fake.inspections = inspections_frame([0] * 3, [1] * 3, defects=[4, 11, 12])
    p = get({"limit_form": "probability"}).json()["data"]["points"]
    assert [bool(x["signals"]) for x in p] == [False, False, True] and p[0]["ucl"] == 11               # c-bar 4: UCL 11
    fake = FakeRepo(monkeypatch, values=[], chart=row(CHART_TYPE="U_CHART"), limits=[frozen(2.0, 4.0, 1.4)])
    fake.inspections = inspections_frame([0] * 2, [10, 10], defects=[20, 40])        # u-bar 2 at 10 units: Poisson(20)
    p = get({"limit_form": "probability"}).json()["data"]["points"]
    assert p[0]["ucl_count"] == poisson.ppf(0.99865, 20) and [bool(x["signals"]) for x in p] == [False, True]


def test_rejections(monkeypatch):
    FakeRepo(monkeypatch, values=[], chart=row(CHART_TYPE="I_MR"))
    assert get({"limit_form": "probability"}).status_code == 400
    fake = FakeRepo(monkeypatch, values=[], chart=row(CHART_TYPE="NP_CHART"), limits=[frozen(5.0, 11.5, 2.2)])
    fake.inspections = inspections_frame([5], [100])
    assert get({"limit_form": "three_sigma"}).status_code == 400
