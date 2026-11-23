import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient
from jsonschema import Draft202012Validator

from app.errors import PreconditionFailed, ZeroVariance
from app.main import app
from app.models.charts import SeriesOut
from app.spc.charts_attribute import InvalidCounts, np_chart
from tests.fakes import FakeRepo, chart_row, inspections_frame
from tests.helpers import assert_close
from tests.test_charts_api import frozen_row

H = {"X-User": "alice", "X-Role": "quality_engineer"}
Q = {"from": "2026-01-01T00:00:00Z", "to": "2026-01-02T00:00:00Z"}
D, N = [4, 6, 3, 5, 7], [100] * 5


def test_the_row_example():
    r = np_chart(D, N)
    assert_close(r.cl, 5.0000)
    assert_close(3 * np.sqrt(100 * 0.05 * 0.95), 6.5383)
    assert_close(r.ucl, 11.5383)
    assert r.lcl == 0.0 and r.lcl_is_clamped is True                    # 5 - 6.5383 = -1.5383 -> 0
    assert r.pbar == pytest.approx(0.05) and r.n == 100 and r.small_count_warning is False
    assert [x > 3 for x in np_chart([11, 12, 13], [100] * 3, pbar=0.05).z] == [False, True, True]       # 11 does not signal, 12 does


def test_boundary_p_half():
    r = np_chart([50], [100], pbar=0.5)
    assert (r.cl, r.ucl, r.lcl, r.lcl_is_clamped) == (50.0, 65.0, 35.0, False)


def test_ucl_is_capped_at_n():
    r = np_chart([9], [10], pbar=0.9)
    assert r.ucl == 10.0 and r.small_count_warning is True                # n (1 - p_bar) = 1 < 5


def test_pbar_from_the_baseline_and_edges():
    r = np_chart([20], [100], baseline=([4, 6, 3, 5, 7], [100] * 5))
    assert r.pbar == pytest.approx(0.05) and r.z[0] > 3
    with pytest.raises(PreconditionFailed) as e:
        np_chart([1, 2], [100, 101])
    assert e.value.code == "UNEQUAL_SAMPLE_SIZE" and e.value.status_code == 409
    with pytest.raises(PreconditionFailed):
        np_chart([1], [100], baseline=([1], [90]))
    with pytest.raises(ZeroVariance):
        np_chart([0, 0], [100, 100])
    with pytest.raises(InvalidCounts):
        np_chart([5], [4])


# ---- routes ----

def chart(**kw):
    base = dict(CHART_TYPE="NP_CHART", SUBGROUP_MODE="column", RULE_SET="WE",
                BASELINE_FROM=pd.Timestamp("2026-01-01 00:00"), BASELINE_TO=pd.Timestamp("2026-01-01 00:05"))
    return chart_row(**{**base, **kw})


def setup(monkeypatch, d, n, limits=None):
    fake = FakeRepo(monkeypatch, values=[], chart=chart(), limits=limits or [])
    fake.inspections = inspections_frame(d, n)


def get(params=None):
    with TestClient(app) as c:
        return c.get("/api/v1/charts/10/series", params=params or Q)


def test_trial_series(monkeypatch):
    setup(monkeypatch, D + [12, 11], N + [100, 100])
    r = get()
    assert r.status_code == 200, r.text
    d = r.json()["data"]
    Draft202012Validator(SeriesOut.model_json_schema()).validate(d)
    lim = d["limits"][0]
    assert_close(lim["cl"], 5.0)
    assert_close(lim["ucl"], 11.5383)
    assert lim["lcl"] == 0.0 and lim["lcl_is_clamped"] is True and lim["n"] == 100 and lim["is_trial"] is True
    assert lim["pbar"] == pytest.approx(0.05)
    p = d["points"]
    assert [x["value"] for x in p] == [4, 6, 3, 5, 7, 12, 11] and p[0]["n"] == 100 and p[0]["inspection_id"] == "5000"
    assert all(x["signals"] == [] for x in p)                              # trial: no signals


def test_frozen_signals_12_yes_11_no(monkeypatch):
    setup(monkeypatch, D + [11, 12, 0], N + [100] * 3)
    with TestClient(app) as c:
        f = c.post("/api/v1/charts/10/limits/freeze", headers=H)
    fd = f.json()["data"]
    assert f.status_code == 201, f.text
    assert_close(fd["cl"], 5.0)
    assert_close(fd["ucl"], 11.5383)
    assert fd["lcl"] == 0.0 and fd["sigma_method"] == "binomial" and fd["n_points"] == 5
    row = frozen_row("2026-01-01 00:05", None, 1, cl=5.0, sigma=float(np.sqrt(100 * 0.05 * 0.95)))
    row.update(UCL=11.5383, LCL=0.0, N_POINTS=5, SIGMA_METHOD="binomial")
    setup(monkeypatch, D + [11, 12, 0], N + [100] * 3, limits=[row])
    p = get().json()["data"]["points"]
    bl = lambda x: [s["rule_code"] for s in x["signals"] if s["rule_code"] == "beyond_limit"]
    assert bl(p[5]) == [] and bl(p[6]) == ["beyond_limit"]
    assert bl(p[7]) == []                                          # a count of 0: LCL is clamped, no low-side signal
    assert p[6]["ucl"] == pytest.approx(11.5383, abs=1e-4)


def test_low_side_signal_when_the_lcl_is_positive(monkeypatch):
    row = frozen_row("2026-01-01 00:00", None, 1, cl=50.0, sigma=5.0)
    row.update(UCL=65.0, LCL=35.0, N_POINTS=5, SIGMA_METHOD="binomial")
    setup(monkeypatch, [50, 34, 66, 35, 65], [100] * 5, limits=[row])
    d = get().json()["data"]
    p = d["points"]
    assert [any(s["rule_code"] == "beyond_limit" for s in x["signals"]) for x in p] == [False, True, True, False, False]       # strict at 35 and 65
    assert [s["side"] for s in p[1]["signals"] if s["rule_code"] == "beyond_limit"] == ["low"] and d["limits"][0]["lcl_is_clamped"] is False


def test_unequal_sizes_409_and_zero_variance_and_invalid(monkeypatch):
    setup(monkeypatch, D, [100, 100, 100, 100, 90])
    r = get()
    assert r.status_code == 409 and r.json()["code"] == "UNEQUAL_SAMPLE_SIZE"
    setup(monkeypatch, D, [100, 100, 100, 100, 90])
    with TestClient(app) as c:
        assert c.post("/api/v1/charts/10/limits/freeze", headers=H).status_code == 409
    setup(monkeypatch, [0] * 5, N)
    with TestClient(app) as c:
        r = c.post("/api/v1/charts/10/limits/freeze", headers=H)
    assert r.status_code == 422 and r.json()["code"] == "ZERO_VARIANCE"
    setup(monkeypatch, [0] * 5, N)
    assert get().json()["data"]["limits"] == []
    setup(monkeypatch, [3, 12], [100, 10])
    r = get()
    assert r.status_code == 400 and r.json()["code"] == "INVALID_INSPECTION"


def test_small_count_warning_and_signals_route(monkeypatch):
    setup(monkeypatch, [1, 0, 2, 1, 0], [50] * 5)
    assert get().json()["data"]["small_count_warning"] is True              # n p_bar = 0.6 < 5
    with TestClient(app) as c:
        assert c.get("/api/v1/charts/10/signals", params=Q).status_code == 400
