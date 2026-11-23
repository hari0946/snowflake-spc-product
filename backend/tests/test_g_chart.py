import json
import math

import pandas as pd
import pytest
from fastapi.testclient import TestClient
from jsonschema import Draft202012Validator
from scipy.stats import geom

from app import appconfig
from app.errors import ZeroVariance
from app.main import app
from app.models.charts import SeriesOut
from app.spc.charts_attribute import InvalidCounts, g_chart, g_chart_signals, g_limits
from tests.fakes import FakeRepo, chart_row
from tests.helpers import assert_close
from tests.test_charts_api import frozen_row

H = {"X-User": "alice", "X-Role": "quality_engineer"}
Q = {"from": "2026-01-01T00:00:00Z", "to": "2026-03-01T00:00:00Z"}


def test_the_row_example():
    r3 = g_chart([20], "three_sigma", gbar=20)
    assert_close(r3.ucl, 81.4817, 1e-3)
    assert_close(20 - 3 * math.sqrt(420), -41.4817, 1e-3) and r3.lcl == 0.0 and r3.lcl_is_clamped is True
    r = g_chart([20], gbar=20)
    assert r.p_hat == pytest.approx(1 / 21) and r.ucl == 135 and r.lcl == 0 and r.limit_form == "probability"
    assert math.ceil(math.log(0.00135) / math.log(1 - 1 / 21)) == 136
    assert_close(1 - (1 - 1 / 21) ** 82, 0.9817)
    assert_close((1 - 1 / 21) ** 82, 0.0183, 1e-3)                                 # P(g > 81)
    assert_close(r.median, math.log(0.5) / math.log(1 - 1 / 21) - 1, 1e-12)


def test_boundary_gbar_2000_has_a_positive_lcl():
    r = g_chart([2000], gbar=2000)
    assert r.lcl == 2 and r.lcl_is_clamped is False


def test_probability_limits_match_the_geometric_distribution():
    # g counts the conforming units before an event: geometric on {0, 1, ...} with success prob p_hat -> scipy geom has support {1, 2, ...}
    p = 1 / 21
    ucl = g_limits(20.0)[0]
    assert geom.cdf(ucl + 1, p) >= 1 - 0.00135 > geom.cdf(ucl, p)               # UCL is the smallest count with P(G <= UCL) >= 1 - alpha/2


def test_signals():
    ucl, lcl, med, p_hat, p5, *_ = g_limits(20.0)
    assert g_chart_signals([5, 136, 30], ucl, lcl, p5) == [[], ["high"], []]       # strict at 135
    assert g_chart_signals([135], ucl, lcl, p5) == [[]]
    ucl, lcl, med, p_hat, p5, *_ = g_limits(2000.0)
    assert p5 > 50 and lcl == 2
    s = g_chart_signals([1, 20000, 1, 1, 100], ucl, lcl, p5)
    assert s[0] == ["low"] and s[1] == ["high"] and s[3] == ["low", "two_low"] and s[2] == ["low"]    # two consecutive gaps below the 5th percentile


def test_edges():
    with pytest.raises(ZeroVariance):
        g_chart([0, 0, 0])
    for bad in ([-1], [1.5]):
        with pytest.raises(InvalidCounts):
            g_chart(bad, gbar=3.0)
    with pytest.raises(ValueError):
        g_limits(5.0, "other")
    assert g_chart([5] * 19).is_trial is True and g_chart([5] * 20).is_trial is False


def test_config(monkeypatch):
    monkeypatch.delenv("APP_CONFIG", raising=False)
    assert appconfig.get_g_chart_config() == ("days", None)
    monkeypatch.setenv("APP_CONFIG", json.dumps({"G_CHART_GAP_UNIT": "hours", "G_CHART_EVENT_TYPES": ["INCIDENT"]}))
    assert appconfig.get_g_chart_config() == ("hours", ["INCIDENT"])
    for bad in ({"G_CHART_GAP_UNIT": "weeks"}, {"G_CHART_EVENT_TYPES": []}):
        monkeypatch.setenv("APP_CONFIG", json.dumps(bad))
        with pytest.raises(appconfig.AppConfigError):
            appconfig.get_g_chart_config()


# ---- routes ----

def chart(**kw):
    base = dict(CHART_TYPE="G_CHART", SUBGROUP_MODE="column", RULE_SET="WE",
                BASELINE_FROM=pd.Timestamp("2026-01-01"), BASELINE_TO=pd.Timestamp("2026-01-12"))
    return chart_row(**{**base, **kw})


def events(days, etype="INCIDENT", start="2026-01-01"):
    t0 = pd.Timestamp(start)
    return [[100 + i, "M1", etype, (t0 + pd.Timedelta(days=d)).strftime("%Y-%m-%d %H:%M:%S"), None, None] for i, d in enumerate(days)]


def setup(monkeypatch, days, limits=None, types=None, unit=None, **kw):
    fake = FakeRepo(monkeypatch, values=[], chart=chart(**kw), limits=limits or [])
    fake.events = events(days)
    cfg = {"GOOD_QUALITY_CODES": [192]}
    if types:
        cfg["G_CHART_EVENT_TYPES"] = types
    if unit:
        cfg["G_CHART_GAP_UNIT"] = unit
    monkeypatch.setenv("APP_CONFIG", json.dumps(cfg))
    return fake


def get(params=None):
    with TestClient(app) as c:
        return c.get("/api/v1/charts/10/series", params=params or Q)


def test_series_gaps_limits_and_open_gap(monkeypatch):
    setup(monkeypatch, [0, 3, 6, 9, 12, 15, 18, 40, 42])                  # gaps 3,3,3,3,3,3,22,2 in days
    d = get().json()["data"]
    Draft202012Validator(SeriesOut.model_json_schema()).validate(d)
    p = d["points"]
    assert [x["value"] for x in p] == [3, 3, 3, 3, 3, 3, 22, 2] and p[0]["event_id"] == 101
    lim = d["limits"][0]
    assert lim["limit_form"] == "probability" and lim["p_hat"] == pytest.approx(1 / (lim["cl"] + 1)) and lim["is_trial"] is True
    assert d["open_gap"] == {"units_since_last_event": 17, "above_ucl": False}          # day 42 -> the window ends on day 59


def test_frozen_signals_and_the_two_forms(monkeypatch):
    row = frozen_row("2026-01-01", None, 1, cl=20.0, sigma=math.sqrt(420))
    row.update(UCL=135.0, LCL=0.0, N_POINTS=25, SIGMA_METHOD="geometric")
    setup(monkeypatch, [0, 20, 40, 60, 80, 100, 250, 380], limits=[row])    # gaps 20 x5, 150, 130
    LONG = {"from": "2026-01-01T00:00:00Z", "to": "2027-06-01T00:00:00Z"}
    p = get(LONG).json()["data"]["points"]
    assert [bool(x["signals"]) for x in p] == [False] * 5 + [True, False] and p[5]["signals"][0]["rule_code"] == "beyond_limit"
    d = get({**LONG, "limit_form": "three_sigma"}).json()["data"]
    assert d["limits"][0]["limit_form"] == "three_sigma" and d["limits"][0]["ucl"] == pytest.approx(81.4817, abs=1e-3)
    assert [bool(x["signals"]) for x in d["points"]][5:] == [True, True]        # 130 > 81.48 as well
    assert get({**Q, "limit_form": "steady_state"}).status_code == 400


def test_freeze_event_types_and_units(monkeypatch):
    setup(monkeypatch, [0, 3, 6, 9, 12, 15])
    with TestClient(app) as c:
        f = c.post("/api/v1/charts/10/limits/freeze", headers=H)
    fd = f.json()["data"]
    assert f.status_code == 201 and fd["cl"] == 3.0 and fd["sigma_method"] == "geometric" and fd["n_points"] == 3
    assert fd["ucl"] == 22.0 and fd["lcl"] == 0.0
    setup(monkeypatch, [0, 3, 6], types=["OTHER"])
    assert get().json()["data"]["points"] == []                                  # no events of that type
    setup(monkeypatch, [0, 2, 4, 6, 8, 10], unit="hours")
    p = get().json()["data"]["points"]
    assert [x["value"] for x in p] == [48] * 5                                   # two days = 48 hours


def test_zero_gap_and_not_enough_events(monkeypatch):
    setup(monkeypatch, [0, 0, 0, 0])                                             # events on the same instant: g_bar = 0
    with TestClient(app) as c:
        assert c.post("/api/v1/charts/10/limits/freeze", headers=H).json()["code"] == "ZERO_VARIANCE"
    setup(monkeypatch, [0])
    with TestClient(app) as c:
        assert c.post("/api/v1/charts/10/limits/freeze", headers=H).status_code == 422
    setup(monkeypatch, [0, 1, 2])
    with TestClient(app) as c:
        assert c.get("/api/v1/charts/10/signals", params=Q).status_code == 400
