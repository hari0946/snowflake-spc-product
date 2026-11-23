import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient
from jsonschema import Draft202012Validator

from app.errors import PreconditionFailed, ZeroVariance
from app.main import app
from app.models.charts import SeriesOut
from app.spc.charts_attribute import InvalidCounts, c_chart
from tests.fakes import FakeRepo, chart_row, inspections_frame
from tests.helpers import assert_close
from tests.test_charts_api import frozen_row

H = {"X-User": "alice", "X-Role": "quality_engineer"}
Q = {"from": "2026-01-01T00:00:00Z", "to": "2026-01-02T00:00:00Z"}
C = [3, 5, 4, 6, 2]
TIGHT = 1e-9


def test_the_row_example():
    r = c_chart(C)
    assert_close(r.cbar, 4.0, TIGHT)
    assert_close(r.ucl, 10.0, TIGHT)
    assert r.lcl == 0.0 and r.lcl_is_clamped is True                       # 4 - 6 = -2 -> 0
    z = c_chart([11, 10], cbar=4.0).z
    assert z[0] > 3 and z[1] == 3.0                                         # 11 signals; 10 sits exactly on the UCL (strict: no)
    assert_close(r.dispersion_ratio, 0.625, TIGHT) and r.small_count_warning is True


def test_boundary_cbar_16():
    r = c_chart([16], cbar=16.0)
    assert (r.lcl, r.ucl, r.lcl_is_clamped) == (4.0, 28.0, False)


def test_clamped_below_nine():
    assert c_chart([8, 8], cbar=8.0).lcl_is_clamped is True
    assert c_chart([9, 9], cbar=9.0).lcl_is_clamped is False and c_chart([9], cbar=9.0).lcl == 0.0       # 9 - 3 sqrt(9) = 0 exactly


def test_baseline_and_edges():
    r = c_chart([20], baseline=(C, [1] * 5))
    assert r.cbar == 4.0 and r.z[0] > 3
    with pytest.raises(PreconditionFailed) as e:
        c_chart([1, 2], units=[10, 11])
    assert e.value.code == "UNEQUAL_UNITS" and e.value.status_code == 409
    with pytest.raises(ZeroVariance):
        c_chart([0, 0, 0])
    for bad in ([-1], [1.5], [np.nan]):
        with pytest.raises(InvalidCounts):
            c_chart(bad, cbar=2.0)
    assert c_chart([5], cbar=5.0).dispersion_ratio is None


def chart(**kw):
    base = dict(CHART_TYPE="C_CHART", SUBGROUP_MODE="column", RULE_SET="WE",
                BASELINE_FROM=pd.Timestamp("2026-01-01 00:00"), BASELINE_TO=pd.Timestamp("2026-01-01 00:05"))
    return chart_row(**{**base, **kw})


def setup(monkeypatch, defects, units=None, limits=None):
    fake = FakeRepo(monkeypatch, values=[], chart=chart(), limits=limits or [])
    fake.inspections = inspections_frame([0] * len(defects), units or [1] * len(defects), defects=defects)


def get():
    with TestClient(app) as c:
        return c.get("/api/v1/charts/10/series", params=Q)


def test_trial_series(monkeypatch):
    setup(monkeypatch, C + [11, 10])
    r = get()
    assert r.status_code == 200, r.text
    d = r.json()["data"]
    Draft202012Validator(SeriesOut.model_json_schema()).validate(d)
    lim = d["limits"][0]
    assert (lim["cl"], lim["ucl"], lim["lcl"], lim["lcl_is_clamped"], lim["is_trial"]) == (4.0, 10.0, 0.0, True, True)
    assert d["dispersion_ratio"] == pytest.approx(0.625) and d["small_count_warning"] is True
    assert [p["value"] for p in d["points"]] == C + [11, 10] and all(p["signals"] == [] for p in d["points"])


def test_frozen_11_signals_10_does_not(monkeypatch):
    setup(monkeypatch, C + [11, 10, 0])
    with TestClient(app) as c:
        f = c.post("/api/v1/charts/10/limits/freeze", headers=H)
    fd = f.json()["data"]
    assert f.status_code == 201 and (fd["cl"], fd["ucl"], fd["lcl"], fd["sigma_method"], fd["n_points"]) == (4.0, 10.0, 0.0, "poisson", 5)
    row = frozen_row("2026-01-01 00:05", None, 1, cl=4.0, sigma=2.0)
    row.update(UCL=10.0, LCL=0.0, N_POINTS=5, SIGMA_METHOD="poisson")
    setup(monkeypatch, C + [11, 10, 0], limits=[row])
    p = get().json()["data"]["points"]
    assert [any(s["rule_code"] == "beyond_limit" for s in x["signals"]) for x in p[5:]] == [True, False, False]
    assert [s["side"] for s in p[5]["signals"] if s["rule_code"] == "beyond_limit"] == ["high"]


def test_errors(monkeypatch):
    setup(monkeypatch, C, units=[1, 1, 1, 1, 2])
    r = get()
    assert r.status_code == 409 and r.json()["code"] == "UNEQUAL_UNITS"
    setup(monkeypatch, [3, -1, 2.5, 4, 5])
    r = get()
    assert r.status_code == 400 and r.json()["code"] == "INVALID_INSPECTION" and r.json()["inspection_ids"] == [5001, 5002]
    setup(monkeypatch, [0, 0, 0, 0, 0])
    with TestClient(app) as c:
        assert c.post("/api/v1/charts/10/limits/freeze", headers=H).json()["code"] == "ZERO_VARIANCE"
    setup(monkeypatch, C)
    with TestClient(app) as c:
        assert c.get("/api/v1/charts/10/signals", params=Q).status_code == 400
