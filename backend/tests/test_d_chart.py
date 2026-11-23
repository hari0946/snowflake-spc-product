import json

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient
from jsonschema import Draft202012Validator

from app import appconfig
from app.errors import ZeroVariance
from app.main import app
from app.models.charts import SeriesOut
from app.spc.charts_attribute import InvalidCounts, demerit_d_chart
from tests.fakes import FakeRepo, chart_row, inspections_frame
from tests.helpers import assert_close
from tests.test_charts_api import frozen_row

H = {"X-User": "alice", "X-Role": "quality_engineer"}
Q = {"from": "2026-01-01T00:00:00Z", "to": "2026-01-02T00:00:00Z"}
W = {"critical": 10, "major": 5, "minor": 1}
BASE = {"critical": [10], "major": [80], "minor": [200]}         # u_j = 0.1, 0.8, 2.0 over 100 units


def test_the_row_example():
    r = demerit_d_chart(W, {"critical": [1], "major": [2], "minor": [5]}, [4], baseline_counts=BASE, baseline_units=[100])
    assert_close(r.center, 7.0)
    assert_close(r.var_sum, 32.0)
    assert_close(r.sigma[0], 2.8284)
    assert_close(r.ucl[0], 15.4853)
    assert r.lcl[0] == 0.0 and r.lcl_is_clamped[0]
    assert_close(r.value[0], 6.25) and r.demerits_total[0] == 25.0 and abs(r.z[0]) < 3


def test_boundary_n16():
    r = demerit_d_chart(W, {"critical": [0]}, [16], center=7.0, var_sum=32.0)
    assert_close(r.sigma[0], 1.4142)
    assert_close(r.lcl[0], 2.7574)
    assert_close(r.ucl[0], 11.2426) and not r.lcl_is_clamped[0]


def test_edges():
    r = demerit_d_chart({"a": 0.0, "b": 2.0}, {"b": [4]}, [2], baseline_counts={"b": [4]}, baseline_units=[2])
    assert r.center == 4.0 and r.class_rates["a"] == 0.0                                  # zero weight allowed, missing class = 0
    with pytest.raises(InvalidCounts):
        demerit_d_chart(W, {"zzz": [1]}, [1], baseline_counts=BASE, baseline_units=[100])     # unknown class
    with pytest.raises(InvalidCounts):
        demerit_d_chart({"a": -1.0}, {"a": [1]}, [1])
    with pytest.raises(InvalidCounts):
        demerit_d_chart(W, {"minor": [1.5]}, [1])
    with pytest.raises(InvalidCounts):
        demerit_d_chart(W, {"minor": [1]}, [0])
    with pytest.raises(ZeroVariance):
        demerit_d_chart(W, {"minor": [0, 0]}, [1, 1])
    assert demerit_d_chart(W, {"minor": [3] * 25}, [1] * 25).is_trial is False
    assert demerit_d_chart(W, {"minor": [3] * 5}, [1] * 5).is_trial is True


def test_config(monkeypatch):
    monkeypatch.delenv("APP_CONFIG", raising=False)
    assert appconfig.get_demerit_critical_classes() == []
    monkeypatch.setenv("APP_CONFIG", json.dumps({"DEMERIT_CRITICAL_CLASSES": ["critical"]}))
    assert appconfig.get_demerit_critical_classes() == ["critical"]
    monkeypatch.setenv("APP_CONFIG", json.dumps({"DEMERIT_CRITICAL_CLASSES": "critical"}))
    with pytest.raises(appconfig.AppConfigError):
        appconfig.get_demerit_critical_classes()


# ---- routes ----

def setup(monkeypatch, per_class, sizes, critical=None, limits=None, classes=True, baseline=True):
    """per_class: {class id: [count per inspection]}."""
    k = len(sizes)
    fake = FakeRepo(monkeypatch, values=[], chart=chart_row(
        CHART_TYPE="D_CHART", SUBGROUP_MODE="column", RULE_SET="WE",
        BASELINE_FROM=pd.Timestamp("2026-01-01") if baseline else None, BASELINE_TO=pd.Timestamp("2026-01-01 00:30") if baseline else None),
        limits=limits or [])
    fake.inspections = inspections_frame([0] * k, sizes)
    fake.defect_classes = [(1, "critical", 10.0), (2, "major", 5.0), (3, "minor", 1.0)] if classes else []
    fake.defect_counts = [(5000 + i, cid, c[i]) for cid, c in per_class.items() for i in range(k)]
    cfg = {"GOOD_QUALITY_CODES": [192]}
    if critical:
        cfg["DEMERIT_CRITICAL_CLASSES"] = critical
    monkeypatch.setenv("APP_CONFIG", json.dumps(cfg))
    return fake


def get():
    with TestClient(app) as c:
        return c.get("/api/v1/charts/10/series", params=Q)


def frozen(**kw):
    row = frozen_row("2026-01-01", None, 1, cl=7.0, sigma=float(np.sqrt(32.0)))
    row.update(UCL=15.4853, LCL=0.0, N_POINTS=25, SIGMA_METHOD="demerit_poisson", **kw)
    return row


def test_series_frozen_signals_and_critical_alert(monkeypatch):
    # sample 0: 1 critical, 2 major, 5 minor in 4 units = 6.25 (inside); sample 1: 0, 6 major, 40 minor in 4 units = 17.5 (> 15.4853)
    setup(monkeypatch, {1: [1, 0, 0], 2: [2, 6, 0], 3: [5, 40, 112]}, [4, 4, 16], critical=["critical"], limits=[frozen()], baseline=False)
    r = get()
    d = r.json()["data"]
    Draft202012Validator(SeriesOut.model_json_schema()).validate(d)
    p = d["points"]
    assert_close(p[0]["value"], 6.25) and p[0]["demerits_total"] == 25.0 and p[0]["by_class"] == {"critical": 1, "major": 2, "minor": 5}
    assert_close(p[0]["ucl"], 15.4853) and p[0]["lcl"] == 0.0 and p[0]["units"] == 4
    assert [s["rule_code"] for s in p[0]["signals"]] == ["D_CRITICAL_DEFECT"]       # in control by score, alerted for the critical defect
    assert [s["rule_code"] for s in p[1]["signals"]] == ["beyond_limit"]
    assert p[2]["signals"] == []
    assert_close(p[2]["ucl"], 11.2426)
    lim = d["limits"][0]
    assert lim["center"] == 7.0
    assert_close(lim["var_sum"], 32.0) and lim["weights"] == W and lim["is_trial"] is False


def test_trial_limits_from_baseline_and_no_signals(monkeypatch):
    setup(monkeypatch, {1: [1, 0], 2: [2, 6], 3: [5, 40]}, [4, 4])
    d = get().json()["data"]
    assert d["limits"][0]["is_trial"] is True and all(x["signals"] == [] for x in d["points"])


def test_freeze(monkeypatch):
    setup(monkeypatch, {1: [10], 2: [80], 3: [200]}, [100])
    with TestClient(app) as c:
        f = c.post("/api/v1/charts/10/limits/freeze", headers=H)
    fd = f.json()["data"]
    assert f.status_code == 201 and fd["sigma_method"] == "demerit_poisson"
    assert_close(fd["cl"], 7.0)
    assert_close(fd["sigma"] ** 2, 32.0, 1e-9)
    assert_close(fd["ucl"], 7 + 3 * np.sqrt(32 / 100))


def test_errors(monkeypatch):
    setup(monkeypatch, {9: [1]}, [4])                                             # a count row of an unknown class
    r = get()
    assert r.status_code == 400 and r.json()["code"] == "INVALID_INSPECTION"
    setup(monkeypatch, {1: [1]}, [4], classes=False)
    assert get().json()["code"] == "NO_DEFECT_CLASSES"
    setup(monkeypatch, {1: [0], 2: [0], 3: [0]}, [4])
    with TestClient(app) as c:
        assert c.post("/api/v1/charts/10/limits/freeze", headers=H).json()["code"] == "ZERO_VARIANCE"
        assert c.get("/api/v1/charts/10/signals", params=Q).status_code == 400
