import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient
from jsonschema import Draft202012Validator

from app.errors import InsufficientData, ZeroVariance
from app.main import app
from app.models.charts import SeriesOut
from app.spc.charts_variables import (irregular_sampling, lag1_autocorrelation, mann_kendall_z,
                                      residual_chart_for_slow_moving_data as res)
from tests.fakes import FakeRepo, chart_row, measurements_frame
from tests.fixtures import SAMPLE_C
from tests.helpers import assert_close
from tests.test_charts_api import Q, frozen_row

H = {"X-User": "alice", "X-Role": "quality_engineer"}
TOL = 1e-3


def ar1(seed=1, n=40, phi=0.6):
    rng = np.random.default_rng(seed)
    x = np.zeros(n)
    for i in range(1, n):
        x[i] = phi * x[i - 1] + rng.normal(0, 1)
    return 50 + x


def test_source_example_shortcut_versus_least_squares():
    x = SAMPLE_C
    xb = x.mean()
    r1 = np.sum((x[:-1] - xb) * (x[1:] - xb)) / np.sum((x - xb) ** 2)
    assert_close(xb, 5.64, TOL)
    assert_close(r1, 0.6940, TOL)
    assert_close(xb * (1 - r1), 1.7260, TOL)
    short = x[1:] - (xb * (1 - r1) + r1 * x[:-1])
    assert_close(short.mean(), 0.1220, TOL)                                  # the shortcut residuals do not average zero
    assert_close(short[0], -0.0959, TOL)
    assert_close(short[-1], 0.3408, TOL)
    assert_close(np.mean(np.abs(np.diff(short))), 0.0837, TOL)
    assert_close(np.mean(np.abs(np.diff(short))) / 1.128379, 0.0742, TOL)
    fit = res(x, min_n=3)                                                    # least squares on the same data
    assert_close(fit.phi, 1.0027, TOL)
    assert_close(fit.c, 0.1295, TOL)
    assert fit.stationary is False and fit.phi_ok is False


def test_least_squares_residuals_average_zero_and_limits():
    x = ar1()
    f = res(x)
    assert abs(f.residual_mean) < 1e-10 and abs(np.nanmean([e for e in f.residuals if e is not None])) < 1e-10
    assert f.residuals[0] is None and f.predicted[0] is None and len(f.residuals) == 40
    e = np.array(f.residuals[1:])
    assert_close(f.sigma_e, np.mean(np.abs(np.diff(e))) / 1.1283791670955126, 1e-12)
    assert f.ucl == 3 * f.sigma_e and f.lcl == -3 * f.sigma_e
    assert f.stationary is True and 0 < f.phi < 0.95
    assert_close(f.residual_r1, lag1_autocorrelation(e), 1e-12)
    # phi is the OLS slope of x_t on x_(t-1)
    slope = np.polyfit(x[:-1], x[1:], 1)
    assert_close(f.phi, slope[0], 1e-10)
    assert_close(f.c, slope[1], 1e-9)


def test_edges():
    with pytest.raises(InsufficientData) as e:
        res(ar1(n=29))                                                       # 29 readings
    assert (e.value.extra["n_found"], e.value.extra["n_required"]) == (29, 30)
    assert res(ar1(n=30)).n == 30
    with pytest.raises(ZeroVariance):
        res([5.0] * 30)
    with pytest.raises(ZeroVariance):
        res(50 + np.arange(30) * 2.0)                                        # a perfect line: residuals are all 0


def test_trend_makes_it_unsuitable():
    x = ar1(seed=5)                                                          # phi 0.55 but a significant Mann-Kendall trend
    f = res(x)
    assert f.phi_ok is True and f.trend_significant is True and f.stationary is False


def test_mann_kendall():
    assert mann_kendall_z(np.arange(30)) > 5
    assert mann_kendall_z([1, 2]) == 0.0 and mann_kendall_z([3.0, 3.0, 3.0, 3.0]) == 0.0
    assert abs(mann_kendall_z(np.random.default_rng(2).normal(0, 1, 50))) < 1.96


def test_irregular_sampling():
    t = pd.date_range("2026-01-01", periods=10, freq="min")
    assert irregular_sampling(t) is False
    assert irregular_sampling(list(t[:5]) + list(t[5:] + pd.Timedelta(minutes=10))) is True       # a gap of 11 min vs median 1
    assert irregular_sampling(list(t[:5]) + [t[4] + pd.Timedelta(seconds=10)]) is True           # a gap far below the median
    assert irregular_sampling(t[:2]) is False


# ---- routes ----

def chart(**kw):
    base = dict(CHART_TYPE="RESIDUAL_AR1", SUBGROUP_MODE="column", RULE_SET="WE",
                BASELINE_FROM=pd.Timestamp("2026-01-01 00:00"), BASELINE_TO=pd.Timestamp("2026-01-01 00:40"))
    return chart_row(**{**base, **kw})


def freeze(monkeypatch, values):
    FakeRepo(monkeypatch, values=values, chart=chart())
    with TestClient(app) as c:
        return c.post("/api/v1/charts/10/limits/freeze", headers=H)


def test_freeze_stores_cl_zero_and_sigma_e(monkeypatch):
    x = ar1()
    r = freeze(monkeypatch, x)
    d = r.json()["data"]
    assert r.status_code == 201, r.text
    f = res(x)
    assert d["cl"] == 0.0 and d["sigma_method"] == "ar1_residual" and d["n_points"] == 40
    assert_close(d["sigma"], f.sigma_e, 1e-9)
    assert_close(d["ucl"], f.ucl, 1e-9)
    assert_close(d["lcl"], f.lcl, 1e-9)


def test_freeze_unsuitable_is_409_and_short_is_422(monkeypatch):
    r = freeze(monkeypatch, ar1(seed=5))
    assert r.status_code == 409 and r.json()["code"] == "MODEL_NOT_SUITABLE" and r.json()["advice"] == "TREND"
    r = freeze(monkeypatch, ar1(n=29))
    assert r.status_code == 422 and (r.json()["n_found"], r.json()["n_required"]) == (29, 30)
    r = freeze(monkeypatch, [5.0] * 40)
    assert r.status_code == 422 and r.json()["code"] == "ZERO_VARIANCE"


def series(monkeypatch, values, **kw):
    f = res(ar1())
    row = frozen_row("2026-01-01 00:40", None, 1, cl=0.0, sigma=f.sigma_e)
    row.update(UCL=f.ucl, LCL=f.lcl, N_POINTS=40, SIGMA_METHOD="ar1_residual")
    FakeRepo(monkeypatch, values=values, chart=kw.get("chart") or chart(), limits=[row])
    with TestClient(app) as c:
        return c.get("/api/v1/charts/10/series", params=Q)


def test_series_predicted_residuals_and_signal(monkeypatch):
    base = ar1()
    f = res(base)
    last = base[-1]
    spike = f.c + f.phi * last + 5 * f.sigma_e                                  # a residual of +5 sigma_e at the next reading
    r = series(monkeypatch, list(base) + [spike])
    assert r.status_code == 200, r.text
    d = r.json()["data"]
    Draft202012Validator(SeriesOut.model_json_schema()).validate(d)
    p = d["points"]
    assert p[0]["predicted"] is None and p[0]["residual"] is None and p[0]["measurement_id"] == p[0]["point_id"]
    assert_close(p[1]["predicted"], f.c + f.phi * base[0], 1e-9)
    assert_close(p[1]["residual"], base[1] - p[1]["predicted"], 1e-9)
    assert_close(p[40]["residual"], 5 * f.sigma_e, 1e-9)
    assert [s["rule_code"] for s in p[40]["signals"]] == ["beyond_limit"] and all(x["signals"] == [] for x in p[:40])
    m = d["model"]
    assert_close(m["phi"], f.phi, 1e-9) and m["stationary"] is True and m["n"] == 40
    assert abs(m["residual_mean"]) < 1e-9 and m["residual_r1"] is not None
    assert_close(p[40]["ucl"], 3 * f.sigma_e, 1e-9) and p[40]["cl"] == 0.0
    assert d["warnings"] == []


def test_series_first_prediction_uses_the_reading_before_the_window(monkeypatch):
    base = ar1()
    f = res(base)
    FakeRepo(monkeypatch, values=list(base) + [base[-1]], chart=chart(), limits=[])
    with TestClient(app) as c:
        d = c.get("/api/v1/charts/10/series", params={"from": "2026-01-01T00:40:00Z", "to": "2026-01-02T00:00:00Z"}).json()["data"]
    assert len(d["points"]) == 1
    assert_close(d["points"][0]["predicted"], f.c + f.phi * base[-1], 1e-9)
    assert d["points"][0]["residual"] is not None and d["limits"][0]["is_trial"] is True


def test_series_errors_and_warning(monkeypatch):
    FakeRepo(monkeypatch, values=ar1(seed=5), chart=chart(), limits=[])
    with TestClient(app) as c:
        assert c.get("/api/v1/charts/10/series", params=Q).status_code == 409
        assert c.post("/api/v1/charts/10/limits/trial").status_code == 400
    FakeRepo(monkeypatch, values=ar1(n=29), chart=chart(BASELINE_TO=pd.Timestamp("2026-01-01 00:29")), limits=[])
    with TestClient(app) as c:
        assert c.get("/api/v1/charts/10/series", params=Q).status_code == 422
    # irregular sampling: a long gap in the middle of the baseline's timestamps
    base = ar1()
    fake = FakeRepo(monkeypatch, values=base, chart=chart(BASELINE_TO=pd.Timestamp("2026-01-02")), limits=[])
    orig = fake._fetch_measurements

    async def gappy(*a, **k):
        res_ = await orig(*a, **k)
        df = res_.frame.copy()
        df["MEASURED_AT"] = [pd.Timestamp("2026-01-01") + pd.Timedelta(minutes=i if i < 20 else 19 + (i - 19) * 30)
                             for i in range(len(df))]
        return type(res_)(df, res_.query_id)

    monkeypatch.setattr("app.db.repo.fetch_measurements", gappy)
    with TestClient(app) as c:
        d = c.get("/api/v1/charts/10/series", params={"from": "2026-01-01T00:00:00Z", "to": "2026-01-03T00:00:00Z"})
    assert d.status_code == 200, d.text
    assert "IRREGULAR_SAMPLING" in d.json()["data"]["warnings"]


def test_signals_route(monkeypatch):
    base = ar1()
    f = res(base)
    spike = f.c + f.phi * base[-1] + 5 * f.sigma_e
    row = frozen_row("2026-01-01 00:40", None, 1, cl=0.0, sigma=f.sigma_e)
    row.update(UCL=f.ucl, LCL=f.lcl, N_POINTS=40, SIGMA_METHOD="ar1_residual")
    FakeRepo(monkeypatch, values=list(base) + [spike], chart=chart(), limits=[row])
    with TestClient(app) as c:
        d = c.get("/api/v1/charts/10/signals", params=Q).json()["data"]
    assert [(int(s["point_id"]), s["rule_code"], s["side"]) for s in d["signals"]] == [(1040, "beyond_limit", "high")]
