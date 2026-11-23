import json

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient
from jsonschema import Draft202012Validator

from app import appconfig
from app.spc import constants
from app.errors import InsufficientData, ZeroVariance
from app.main import app
from app.models.charts import SeriesOut
from app.spc.charts_attribute import t_back_transform, t_chart, t_transform
from tests.fakes import FakeRepo, chart_row
from tests.helpers import assert_close
from tests.test_charts_api import frozen_row

H = {"X-User": "alice", "X-Role": "quality_engineer"}
Q = {"from": "2026-01-01T00:00:00Z", "to": "2026-03-01T00:00:00Z"}


def test_the_row_example_and_boundaries():
    assert_close(t_transform([10])[0], 1.8957)
    assert t_transform([1])[0] == 1.0 and t_transform([0])[0] == 0.0
    assert_close(t_back_transform(t_transform([10]))[0], 10.0, 1e-9)
    assert t_transform([10])[0] != pytest.approx(10 ** 0.2777, abs=1e-6)         # full precision exponent
    for bad in ([-1.0], [float("nan")]):
        with pytest.raises(ValueError):
            t_transform(bad)


def test_limits_hand_computed():
    t = [10, 12, 8, 15, 9, 20, 11]
    y = np.array(t, float) ** (1 / 3.6)
    sigma = np.mean(np.abs(np.diff(y))) / constants.d2(2)
    r = t_chart(t)
    assert_close(r.cl_y, y.mean(), 1e-12)
    assert_close(r.sigma_y, sigma, 1e-9)
    assert_close(r.ucl_y, y.mean() + 3 * sigma, 1e-9)
    assert_close(r.ucl_time, (y.mean() + 3 * sigma) ** 3.6, 1e-6)
    assert r.is_trial is True and r.lcl_is_clamped is False
    assert t_chart(list(range(1, 25))).is_trial is False


def test_negative_lcl_is_zero_in_time():
    r = t_chart([0, 100, 0, 100, 0, 100])
    assert r.lcl_y < 0 and r.lcl_is_clamped and r.lcl_time == 0.0


def test_edges():
    with pytest.raises(InsufficientData):
        t_chart([5])
    with pytest.raises(ZeroVariance):
        t_chart([5, 5, 5])
    r = t_chart([10, 12], center_y=2.0, sigma_y=0.1)                             # frozen values
    assert r.cl_y == 2.0
    assert_close(r.ucl_y, 2.3)


def test_config(monkeypatch):
    monkeypatch.delenv("APP_CONFIG", raising=False)
    assert appconfig.get_t_chart_config() == ("hours", None)
    monkeypatch.setenv("APP_CONFIG", json.dumps({"T_CHART_TIME_UNIT": "days", "T_CHART_EVENT_TYPES": ["FAIL"]}))
    assert appconfig.get_t_chart_config() == ("days", ["FAIL"])
    monkeypatch.setenv("APP_CONFIG", json.dumps({"T_CHART_TIME_UNIT": "weeks"}))
    with pytest.raises(appconfig.AppConfigError):
        appconfig.get_t_chart_config()


# ---- routes ----

def chart(**kw):
    base = dict(CHART_TYPE="T_CHART", SUBGROUP_MODE="column", RULE_SET="WE",
                BASELINE_FROM=pd.Timestamp("2026-01-01"), BASELINE_TO=pd.Timestamp("2026-01-12"))
    return chart_row(**{**base, **kw})


def setup(monkeypatch, hours, limits=None, **kw):
    fake = FakeRepo(monkeypatch, values=[], chart=chart(**kw), limits=limits or [])
    t0 = pd.Timestamp("2026-01-01")
    fake.events = [[100 + i, "M1", "FAIL", (t0 + pd.Timedelta(hours=h)).strftime("%Y-%m-%d %H:%M:%S"), None, None] for i, h in enumerate(hours)]
    monkeypatch.setenv("APP_CONFIG", json.dumps({"GOOD_QUALITY_CODES": [192]}))
    return fake


def get(params=None):
    with TestClient(app) as c:
        return c.get("/api/v1/charts/10/series", params=params or Q)


def cum(gaps):
    return [0] + list(np.cumsum(gaps))


def test_series_trial_limits_and_open_interval(monkeypatch):
    setup(monkeypatch, cum([10, 12, 8, 15, 9, 20, 11]))
    d = get().json()["data"]
    Draft202012Validator(SeriesOut.model_json_schema()).validate(d)
    p = d["points"]
    assert [x["raw_value"] for x in p] == [10, 12, 8, 15, 9, 20, 11]
    assert_close(p[0]["value"], 1.8957) and p[0]["event_id"] == 101
    lim = d["limits"][0]
    assert lim["is_trial"] is True and lim["transform"] == "t^(1/3.6)"
    assert_close(lim["ucl_time"], lim["ucl"] ** 3.6, 1e-6)
    assert all(x["signals"] == [] for x in p)                                    # trial limits: no signals
    assert d["open_interval"]["above_ucl"] is True and d["open_interval"]["time_since_last"] > 1000       # window ends 2026-03-01
    short = get({"from": Q["from"], "to": "2026-01-03T00:00:00Z"}).json()["data"]["open_interval"]        # events up to hour 45 fall in the window
    assert short["above_ucl"] is False and short["time_since_last"] == pytest.approx(3.0)


def test_frozen_signals_both_sides(monkeypatch):
    row = frozen_row("2026-01-01", None, 1, cl=2.0, sigma=0.1)
    row.update(UCL=2.3, LCL=1.7, N_POINTS=25, SIGMA_METHOD="t_transform_mr")
    hi, lo = 2.31 ** 3.6, 1.69 ** 3.6                                            # y just beyond each limit
    setup(monkeypatch, cum([10, hi, 10, lo, 10]), limits=[row])
    p = get().json()["data"]["points"]
    assert [bool(x["signals"]) for x in p] == [False, True, False, True, False]
    assert (p[1]["signals"][0]["side"], p[3]["signals"][0]["side"]) == ("high", "low")


def test_clamped_lcl_gives_no_low_signal_and_zero_interval_warns(monkeypatch):
    row = frozen_row("2026-01-01", None, 1, cl=2.0, sigma=0.5)
    row.update(UCL=3.5, LCL=0.5, N_POINTS=25, SIGMA_METHOD="t_transform_mr")
    row["LCL"] = -0.5
    setup(monkeypatch, cum([0.0, 5, 6]), limits=[row])
    d = get().json()
    p = d["data"]["points"]
    assert p[0]["value"] == 0.0 and p[0]["signals"] == [] and "POSSIBLE_DUPLICATE_EVENT" in d["data"]["warnings"]
    assert d["data"]["limits"][0]["lcl_time"] == 0.0


def test_freeze_and_errors(monkeypatch):
    setup(monkeypatch, cum([10, 12, 8, 15, 9, 20, 11]))
    with TestClient(app) as c:
        f = c.post("/api/v1/charts/10/limits/freeze", headers=H)
    fd = f.json()["data"]
    y = np.array([10, 12, 8, 15, 9, 20, 11], float) ** (1 / 3.6)
    assert f.status_code == 201 and fd["sigma_method"] == "t_transform_mr" and fd["n_points"] == 7
    assert_close(fd["cl"], y.mean(), 1e-9)
    setup(monkeypatch, cum([5, 5, 5]))
    with TestClient(app) as c:
        assert c.post("/api/v1/charts/10/limits/freeze", headers=H).json()["code"] == "ZERO_VARIANCE"
    setup(monkeypatch, cum([5]))
    with TestClient(app) as c:
        assert c.post("/api/v1/charts/10/limits/freeze", headers=H).status_code == 422
        assert c.get("/api/v1/charts/10/signals", params=Q).status_code == 400
    assert get({**Q, "limit_form": "probability"}).status_code == 400
