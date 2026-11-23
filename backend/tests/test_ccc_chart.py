import json
import math

import pandas as pd
import pytest
from fastapi.testclient import TestClient
from jsonschema import Draft202012Validator

from app import appconfig
from app.errors import InsufficientData, ZeroVariance
from app.main import app
from app.models.charts import SeriesOut
from app.spc.charts_attribute import ccc_limits, cumulative_count_of_conforming_ccc_chart as ccc
from tests.fakes import FakeRepo, chart_row, inspections_frame
from tests.helpers import assert_close
from tests.test_charts_api import frozen_row

H = {"X-User": "alice", "X-Role": "quality_engineer"}
Q = {"from": "2026-01-01T00:00:00Z", "to": "2026-01-03T00:00:00Z"}


def test_the_row_example():
    r = ccc(p0=0.001)
    assert_close(r.ucl, 6604.35, 1e-2)
    assert_close(r.lcl, 1.3502, 1e-2)
    assert_close(r.median, 692.80, 1e-2)
    assert r.alpha == 0.0027 and r.low_signal_possible is True
    assert 7604 > r.ucl and 0 < r.lcl and 1 < r.lcl and not 2 < r.lcl                  # 7604 improves; 0 and 1 deteriorate, 2 does not


def test_estimate_from_baseline_and_low_lcl():
    r = ccc([9, 11, 10])                                   # N_bar 10 -> p0 = 1 / 11
    assert_close(r.p0, 1 / 11, 1e-12)
    assert r.is_trial is True and ccc([10] * 20).is_trial is False
    low = ccc(p0=0.3)                                      # LCL = ln(0.99865)/ln(0.7) = 0.0038 < 1
    assert low.lcl < 1 and low.low_signal_possible is False


def test_edges():
    for bad in (0.0, 1.0, -0.1, 1.5, float("nan")):
        with pytest.raises(ValueError):
            ccc_limits(bad)
    with pytest.raises(ZeroVariance):
        ccc([0, 0, 0])
    with pytest.raises(InsufficientData):
        ccc([])
    for bad in ([-1], [1.5]):
        with pytest.raises(ValueError):
            ccc(bad)


def test_config(monkeypatch):
    monkeypatch.delenv("APP_CONFIG", raising=False)
    assert appconfig.get_ccc_config() == (None, None)
    monkeypatch.setenv("APP_CONFIG", json.dumps({"CCC_EVENT_TYPES": ["DEFECT"], "CCC_RUN_BELOW_MEDIAN": 4}))
    assert appconfig.get_ccc_config() == (["DEFECT"], 4)
    for bad in ({"CCC_RUN_BELOW_MEDIAN": 1}, {"CCC_EVENT_TYPES": []}):
        monkeypatch.setenv("APP_CONFIG", json.dumps(bad))
        with pytest.raises(appconfig.AppConfigError):
            appconfig.get_ccc_config()


# ---- routes ----
# one inspection per minute of size 1, so the count between defectives is the minutes between them minus 1

def setup(monkeypatch, minutes, limits=None, cfg=None, size=1, total=1200):
    fake = FakeRepo(monkeypatch, values=[], chart=chart_row(CHART_TYPE="CCC_CHART", SUBGROUP_MODE="column", RULE_SET="WE",
                                                            BASELINE_FROM=pd.Timestamp("2026-01-01"), BASELINE_TO=pd.Timestamp("2026-01-01 12:00")),
                    limits=limits or [])
    fake.inspections = inspections_frame([0] * total, [size] * total)
    t0 = pd.Timestamp("2026-01-01")
    fake.events = [[100 + i, "M1", "DEFECT", (t0 + pd.Timedelta(minutes=m)).strftime("%Y-%m-%d %H:%M:%S"), None, None] for i, m in enumerate(minutes)]
    monkeypatch.setenv("APP_CONFIG", json.dumps({"GOOD_QUALITY_CODES": [192], **(cfg or {})}))
    return fake


def get(params=None):
    with TestClient(app) as c:
        return c.get("/api/v1/charts/10/series", params=params or Q)


def test_counts_and_trial_limits(monkeypatch):
    setup(monkeypatch, [0, 11, 22, 40, 50])                           # counts 10, 10, 17, 9
    d = get().json()["data"]
    Draft202012Validator(SeriesOut.model_json_schema()).validate(d)
    assert [p["value"] for p in d["points"]] == [10, 10, 17, 9] and d["points"][0]["event_id"] == 101
    lim = d["limits"][0]
    assert lim["is_trial"] is True and lim["cl"] == pytest.approx(11.5) and lim["p0"] == pytest.approx(1 / 12.5) and lim["alpha"] == 0.0027
    assert all(p["signals"] == [] for p in d["points"])
    assert d["open_count"]["since_last_defective"] == 1200 - 51 and d["open_count"]["above_ucl"] is True


def test_p0_override_signals(monkeypatch):
    # p0 = 0.001: UCL 6604.35, LCL 1.35. counts: 7604 (improvement), 0 and 1 (deterioration), 2 (none)
    setup(monkeypatch, [0, 7605, 7606, 7608, 7611], size=1, total=8000)
    d = get({**Q, "to": "2026-01-08T00:00:00Z", "p0": 0.001}).json()["data"]
    p = d["points"]
    assert [x["value"] for x in p] == [7604, 0, 1, 2]
    assert [[(s["rule_code"], s["side"]) for s in x["signals"]] for x in p] == [
        [("beyond_limit", "high")], [("beyond_limit", "low")], [("beyond_limit", "low")], []]
    assert d["limits"][0]["is_trial"] is False and d["limits"][0]["low_signal_possible"] is True
    assert get({**Q, "p0": 1.0}).status_code == 400


def test_run_rule_and_low_lcl(monkeypatch):
    # p0 = 0.3: LCL < 1 so no single-point low signal; 3 counts below the median (1.94) raise the run signal when CCC_RUN_BELOW_MEDIAN = 3
    setup(monkeypatch, [0, 2, 4, 6, 8], cfg={"CCC_RUN_BELOW_MEDIAN": 3}, total=100)
    d = get({**Q, "p0": 0.3}).json()["data"]
    assert [x["value"] for x in d["points"]] == [1, 1, 1, 1]
    codes = [[s["rule_code"] for s in x["signals"]] for x in d["points"]]
    assert codes == [[], [], ["CCC_BELOW_MEDIAN_RUN"], ["CCC_BELOW_MEDIAN_RUN"]] and d["limits"][0]["low_signal_possible"] is False


def test_freeze_and_errors(monkeypatch):
    setup(monkeypatch, [0, 11, 22, 40, 50])
    with TestClient(app) as c:
        f = c.post("/api/v1/charts/10/limits/freeze", headers=H)
    fd = f.json()["data"]
    assert f.status_code == 201 and fd["sigma_method"] == "ccc_geometric" and fd["n_points"] == 4 and fd["cl"] == pytest.approx(11.5)
    assert fd["ucl"] == pytest.approx(math.log(0.00135) / math.log(1 - 1 / 12.5))
    setup(monkeypatch, [0, 1, 2, 3])                                   # defectives back to back: counts all 0
    with TestClient(app) as c:
        assert c.post("/api/v1/charts/10/limits/freeze", headers=H).json()["code"] == "ZERO_VARIANCE"
    setup(monkeypatch, [0])
    with TestClient(app) as c:
        assert c.post("/api/v1/charts/10/limits/freeze", headers=H).status_code == 422
        assert c.get("/api/v1/charts/10/signals", params=Q).status_code == 400
