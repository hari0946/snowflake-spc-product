import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient
from jsonschema import Draft202012Validator

from app.errors import InsufficientData, ZeroVariance
from app.main import app
from app.models.charts import ModelFitOut, SeriesOut
from app.spc.charts_time_weighted import ewma_prediction_chart as pred, fit_ewma_lambda as fit
from tests.fakes import FakeRepo, chart_row
from tests.fixtures import SAMPLE_A
from tests.helpers import assert_close
from tests.test_charts_api import Q, frozen_row

H = {"X-User": "alice", "X-Role": "quality_engineer"}
TOL = 1e-3


def test_the_row_example():
    r = pred(SAMPLE_A, 0.2, 13.5, min_n=3)
    assert_close(r.z[0], 13.2000)
    assert_close(r.error[1], 1.8000)
    for got, want in zip(r.error, [-1.5, 1.8, -2.56, 0.952, -0.2384, 2.8093, -1.7526, 0.5979, 1.4784, -0.8173]):
        assert_close(got, want, TOL)
    assert_close(r.sse, 27.1814, TOL)
    assert_close(r.sigma_e, 2.5108, TOL)
    assert_close(r.ucl, 7.5325, TOL)
    assert_close(r.lcl, -7.5325, TOL)
    assert r.forecast[0] == 13.5 and r.z0 == 13.5                      # the first reading's forecast is z_0


def test_default_z0_is_the_baseline_mean():
    assert pred(SAMPLE_A, 0.2, min_n=3).z0 == pytest.approx(13.5)


def test_sse_falls_as_lambda_falls_and_the_fit_sits_at_the_lower_bound():
    sse = lambda l: pred(SAMPLE_A, l, 13.5, min_n=3).sse
    assert_close(sse(0.05), 23.6253, TOL)
    assert sse(0.05) < sse(0.1) < sse(0.2) < sse(0.5) < sse(0.95)
    f = fit(SAMPLE_A, min_n=3)
    assert f.at_bound is True and f.bound == "lower" and f.lam == 0.05 and f.recommendation == "I_MR"
    assert_close(f.sse, 23.6253, TOL)
    assert f.n == 10


def test_fit_finds_an_interior_optimum_for_ewma_like_data():
    rng = np.random.default_rng(11)
    mu = np.cumsum(rng.normal(0, 0.3, 300)) + 50                         # a slowly wandering mean + noise: EWMA with a small lambda forecasts best
    x = mu + rng.normal(0, 1.0, 300)
    f = fit(x)
    assert 0.05 < f.lam < 0.95 and not f.at_bound and f.bound is None and f.recommendation is None
    grid_best = min(np.arange(0.05, 0.9501, 0.01), key=lambda l: pred(x, float(l), float(np.mean(x))).sse)
    assert abs(f.lam - grid_best) <= 0.011                               # the refinement stays within a grid step
    assert f.sse <= pred(x, round(float(grid_best), 2), float(np.mean(x))).sse + 1e-9


def test_random_walk_goes_to_the_upper_bound():
    w = np.cumsum(np.random.default_rng(3).normal(size=200)) + 50
    f = fit(w)
    assert f.lam > 0.9 and (f.bound == "upper") == f.at_bound and f.recommendation is None


def test_edges():
    with pytest.raises(InsufficientData) as e:
        pred(list(range(29)), 0.2)
    assert (e.value.extra["n_found"], e.value.extra["n_required"]) == (29, 30)
    with pytest.raises(InsufficientData):
        fit(list(np.sin(np.arange(29))))
    assert pred(list(np.sin(np.arange(30))), 0.2).z0 is not None
    with pytest.raises(ZeroVariance):
        pred([5.0] * 30, 0.2)
    for lam in (0.0, -0.1, 1.5):
        with pytest.raises(ValueError):
            pred(SAMPLE_A, lam, min_n=3)


# ---- routes ----

def series_values(n=40, seed=5):
    rng = np.random.default_rng(seed)
    return list(50 + np.cumsum(rng.normal(0, 0.3, n)) + rng.normal(0, 1.0, n))


def chart(**kw):
    base = dict(CHART_TYPE="EWMA_PRED", SUBGROUP_MODE="column", RULE_SET="WE", LAMBDA=None,
                BASELINE_FROM=pd.Timestamp("2026-01-01 00:00"), BASELINE_TO=pd.Timestamp("2026-01-01 00:40"))
    return chart_row(**{**base, **kw})


def test_model_fit_route_stores_lambda(monkeypatch):
    x = series_values()
    fake = FakeRepo(monkeypatch, values=x, chart=chart())
    with TestClient(app) as c:
        r = c.post("/api/v1/charts/10/model/fit")
    assert r.status_code == 200, r.text
    d = r.json()["data"]
    Draft202012Validator(ModelFitOut.model_json_schema()).validate(d)
    f = fit(x)
    assert_close(d["lambda"], f.lam, 1e-9)
    assert_close(d["sse"], f.sse, 1e-9)
    assert_close(d["sigma_e"], f.sigma_e, 1e-9)
    assert d["n"] == 40 and d["at_bound"] == f.at_bound
    assert fake.chart["LAMBDA"] == pytest.approx(f.lam)                    # stored


def test_model_fit_errors(monkeypatch):
    FakeRepo(monkeypatch, values=series_values(29), chart=chart(BASELINE_TO=pd.Timestamp("2026-01-01 00:29")))
    with TestClient(app) as c:
        r = c.post("/api/v1/charts/10/model/fit")
    assert r.status_code == 422 and (r.json()["n_found"], r.json()["n_required"]) == (29, 30)
    FakeRepo(monkeypatch, values=series_values(), chart=chart(BASELINE_FROM=None, BASELINE_TO=None))
    with TestClient(app) as c:
        r = c.post("/api/v1/charts/10/model/fit")
    assert r.status_code == 409 and r.json()["code"] == "BASELINE_NOT_SET"
    FakeRepo(monkeypatch, values=series_values(), chart=chart_row())
    with TestClient(app) as c:
        assert c.post("/api/v1/charts/10/model/fit").status_code == 400                    # not an EWMA_PRED chart
        assert c.post("/api/v1/charts/99/model/fit").status_code == 404


def test_freeze_and_series(monkeypatch):
    x = series_values(45)
    FakeRepo(monkeypatch, values=x, chart=chart(LAMBDA=0.3))
    with TestClient(app) as c:
        r = c.post("/api/v1/charts/10/limits/freeze", headers=H)
    d = r.json()["data"]
    base = pred(x[:40], 0.3)
    assert r.status_code == 201, r.text
    assert d["cl"] == 0.0 and d["sigma_method"] == "ewma_pred" and d["n_points"] == 40
    assert_close(d["sigma"], base.sigma_e, 1e-9)
    assert_close(d["ucl"], base.ucl, 1e-9)
    row = frozen_row("2026-01-01 00:40", None, 1, cl=0.0, sigma=base.sigma_e)
    row.update(UCL=base.ucl, LCL=base.lcl, N_POINTS=40, SIGMA_METHOD="ewma_pred")
    spike = x[:40] + [x[39] + 0.0, 80.0, 50.0, 50.0, 50.0]
    FakeRepo(monkeypatch, values=spike, chart=chart(LAMBDA=0.3), limits=[row])
    with TestClient(app) as c:
        resp = c.get("/api/v1/charts/10/series", params={"from": "2026-01-01T00:00:00Z", "to": "2026-01-02T00:00:00Z"})
    assert resp.status_code == 200, resp.text
    s = resp.json()["data"]
    Draft202012Validator(SeriesOut.model_json_schema()).validate(s)
    p = s["points"]
    ref = pred(spike[:41], 0.3, base.z0, min_n=3)
    assert_close(p[0]["forecast"], base.z0, 1e-9)                                     # the first reading's forecast is z_0
    assert_close(p[0]["error"], spike[0] - base.z0, 1e-9)
    assert_close(p[40]["forecast"], ref.forecast[40], 1e-9) and p[40]["value"] == spike[40]
    assert [x_["signals"] for x_ in p[:40]] == [[]] * 40                                           # baseline points: before the frozen row
    big = next(q for q in p if q["value"] == 80.0)
    assert [sg["rule_code"] for sg in big["signals"]] == ["beyond_limit"] and big["error"] > big["ucl"]
    assert s["limits"][0]["cl"] == 0.0 and s["limits"][0]["sigma_method"] == "ewma_pred"


def test_series_needs_lambda_and_30_baseline_readings(monkeypatch):
    FakeRepo(monkeypatch, values=series_values(), chart=chart(), limits=[])
    with TestClient(app) as c:
        assert c.get("/api/v1/charts/10/series", params=Q).status_code == 400                 # LAMBDA null: fit first
    FakeRepo(monkeypatch, values=series_values(29), chart=chart(LAMBDA=0.2, BASELINE_TO=pd.Timestamp("2026-01-01 00:29")), limits=[])
    with TestClient(app) as c:
        r = c.get("/api/v1/charts/10/series", params=Q)
    assert r.status_code == 422 and r.json()["code"] == "INSUFFICIENT_DATA"


def test_trial_series_has_no_signals(monkeypatch):
    FakeRepo(monkeypatch, values=series_values(), chart=chart(LAMBDA=0.2), limits=[])
    with TestClient(app) as c:
        d = c.get("/api/v1/charts/10/series", params=Q).json()["data"]
    assert d["limits"][0]["is_trial"] is True and all(p["signals"] == [] for p in d["points"]) and len(d["points"]) == 40


# ---- row 8: moving centre-line EWMA ----

from app.spc.charts_time_weighted import moving_centre_line_ewma as mcl

SIG = 2.5108


def test_moving_cl_row_example():
    r = mcl(SAMPLE_A, 0.2, 13.5, SIG)
    assert_close(r.forecast[1], 13.2000, TOL)                          # CL_2 = z_1
    assert_close(r.lcl[1], 5.6675, TOL)
    assert_close(r.ucl[1], 20.7325, TOL)
    assert r.signal[1] is None and r.forecast[0] == 13.5               # reading 2 = 15 inside; the first point uses z_0
    assert_close(r.ucl[1] - r.forecast[1], 3 * SIG, 1e-12)
    x = list(SAMPLE_A)
    x[1] = 21.0                                                        # reading 21 at t = 2
    assert mcl(x, 0.2, 13.5, SIG).signal[1] == "high"
    x[1] = 13.2 - 7.6
    assert mcl(x, 0.2, 13.5, SIG).signal[1] == "low"


def test_moving_cl_decides_exactly_like_the_error_chart():
    rng = np.random.default_rng(2)
    x = 50 + np.cumsum(rng.normal(0, 0.3, 80)) + rng.normal(0, 1, 80)
    x[40] += 9
    r = mcl(x, 0.3, 50.0, 1.0)
    pr = pred(x, 0.3, 50.0)
    by_error = ["high" if e > 3.0 else "low" if e < -3.0 else None for e in pr.error]
    assert r.signal == by_error and r.error == pytest.approx(pr.error) and r.forecast == pytest.approx(pr.forecast)
    assert any(r.signal)


def test_do_not_update_on_signal():
    x = [50.0, 50.0, 60.0, 50.0, 50.0]
    keep = mcl(x, 0.2, 50.0, 1.0)
    skip = mcl(x, 0.2, 50.0, 1.0, no_update_on_signal=True)
    assert keep.signal[2] == "high" and skip.signal[2] == "high"
    assert keep.updated == [True] * 5 and skip.updated == [True, True, False, True, True]
    assert_close(keep.forecast[3], 0.2 * 60 + 0.8 * 50, 1e-9)                    # the outlier entered the EWMA
    assert_close(skip.forecast[3], 50.0, 1e-9)                                                # and did not
    assert skip.signal[3] is None and keep.signal[3] is None


def test_no_limit_where_sigma_is_nan_and_edges():
    r = mcl([50.0, 90.0, 50.0], 0.2, 50.0, [np.nan, 1.0, np.nan], no_update_on_signal=True)
    assert r.ucl[0] is None and r.signal == [None, "high", None] and r.updated == [True, False, True]
    assert mcl([50.0 + 3.0], 0.2, 50.0, 1.0).signal == [None]                                  # exactly 3 sigma: strict
    assert mcl([50.0 + 3.0], 0.2, 50.0, 1.0, comparison="inclusive").signal == ["high"]
    with pytest.raises(ValueError):
        mcl([1.0], 0.0, 1.0, 1.0)


def pred_series(monkeypatch, view=None, rules=None, values=None, lam=0.3):
    x = values or series_values(45)
    base = pred(x[:40], lam)
    row = frozen_row("2026-01-01 00:40", None, 1, cl=0.0, sigma=base.sigma_e)
    row.update(UCL=base.ucl, LCL=base.lcl, N_POINTS=40, SIGMA_METHOD="ewma_pred")
    fake = FakeRepo(monkeypatch, values=x, chart=chart(LAMBDA=lam), limits=[row])
    if rules is not None:
        fake.rules = rules
    params = {"from": "2026-01-01T00:00:00Z", "to": "2026-01-02T00:00:00Z"}
    if view:
        params["view"] = view
    with TestClient(app) as c:
        return c.get("/api/v1/charts/10/series", params=params), base


def test_series_view_moving_cl(monkeypatch):
    r, base = pred_series(monkeypatch, "moving_cl")
    assert r.status_code == 200, r.text
    d = r.json()["data"]
    Draft202012Validator(SeriesOut.model_json_schema()).validate(d)
    assert d["model"] == {"lambda": 0.3, "sigma_e": pytest.approx(base.sigma_e)}
    p = d["points"]
    for q in p[40:]:
        assert q["cl"] == pytest.approx(q["forecast"])
        assert q["ucl"] == pytest.approx(q["forecast"] + 3 * base.sigma_e) and q["lcl"] == pytest.approx(q["forecast"] - 3 * base.sigma_e)
    assert p[0]["ucl"] is None                                                        # baseline points: before the frozen row
    std, _ = pred_series(monkeypatch)
    sd = std.json()["data"]
    assert sd["model"] is None and sd["points"][41]["cl"] == 0.0
    assert [bool(q["signals"]) for q in p] == [bool(q["signals"]) for q in sd["points"]]       # identical decisions in both views


def test_series_view_moving_cl_signals_in_original_units(monkeypatch):
    x = series_values(45)
    x[42] = 90.0
    r, base = pred_series(monkeypatch, "moving_cl", values=x)
    q = r.json()["data"]["points"][42]
    assert q["signals"] and q["value"] > q["ucl"] and q["lcl"] < q["cl"] < q["ucl"]


def test_series_no_update_rule_row(monkeypatch):
    x = series_values(45)
    x[42] = 90.0
    keep, base = pred_series(monkeypatch, "moving_cl", values=x)
    skip, _ = pred_series(monkeypatch, "moving_cl", values=x, rules=[["EWMA_NO_UPDATE_ON_SIGNAL", True, None]])
    off, _ = pred_series(monkeypatch, "moving_cl", values=x, rules=[["EWMA_NO_UPDATE_ON_SIGNAL", False, None]])
    k, s, o = (r.json()["data"]["points"] for r in (keep, skip, off))
    assert k[42]["forecast"] == s[42]["forecast"] and k[43]["forecast"] != s[43]["forecast"]       # only after the signal
    assert s[43]["forecast"] == pytest.approx(s[42]["forecast"]) and k[43]["forecast"] > s[43]["forecast"] + 5
    assert [q["forecast"] for q in o] == [q["forecast"] for q in k]                              # ENABLED false: default off


def test_views_only_where_they_apply(monkeypatch):
    FakeRepo(monkeypatch, values=SAMPLE_A, chart=chart_row(), limits=[])
    with TestClient(app) as c:
        for view in ("moving_cl", "vmask"):
            assert c.get("/api/v1/charts/10/series", params={**Q, "view": view}).status_code == 400
    r, _ = pred_series(monkeypatch, "vmask")
    assert r.status_code == 400
