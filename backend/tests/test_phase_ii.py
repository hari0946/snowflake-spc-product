import json

import pytest
from fastapi.testclient import TestClient

from app import appconfig
from app.main import app
from app.spc import charts as chart_types
from app.spc.subgroups import fixed_limits_phase_ii as phase2
from tests.fakes import FakeRepo, chart_row
from tests.fixtures import SAMPLE_A
from tests.helpers import assert_close
from tests.test_charts_api import Q, frozen_row

LIM = chart_types.imr_limits(SAMPLE_A)          # Sample A: d2 = 1.128379 -> LCL 6.7056, UCL 20.2944
H = {"X-User": "alice", "X-Role": "quality_engineer"}


def limit_row(valid_from="2026-01-01 00:00", valid_to=None, lid=1, ucl=None, lcl=None):
    r = frozen_row(valid_from, valid_to, lid, cl=LIM.cl, sigma=LIM.sigma)
    r["UCL"], r["LCL"] = (LIM.ucl if ucl is None else ucl), (LIM.lcl if lcl is None else lcl)
    return r


def series(monkeypatch, values, rows=None, comparison=None, **fake_kw):
    fake = FakeRepo(monkeypatch, values=values, chart=chart_row(), limits=rows if rows is not None else [limit_row()])
    for k, v in fake_kw.items():
        setattr(fake, k, v)
    if comparison:
        monkeypatch.setenv("APP_CONFIG", json.dumps({"GOOD_QUALITY_CODES": [192], "LIMIT_COMPARISON": comparison}))
    with TestClient(app) as c:
        r = c.get("/api/v1/charts/10/series", params=Q)
    assert r.status_code == 200, r.text
    return r.json()["data"]


# ---- pure function ----

def test_limits_of_sample_a():
    assert_close(LIM.lcl, 6.7056, 1e-3)
    assert_close(LIM.ucl, 20.2944, 1e-3)


def test_new_readings_14_22_13():
    assert phase2([14, 22, 13], LIM.ucl, LIM.lcl) == [None, "high", None]


def test_low_side_and_per_point_limits():
    assert phase2([5, 6.8, 30], LIM.ucl, LIM.lcl) == ["low", None, "high"]
    assert phase2([10, 10], [9, 11], [0, 0]) == ["high", None]        # each point against its own limit row


@pytest.mark.parametrize("mode,hi,lo", [("strict", None, None), ("inclusive", "high", "low")])
def test_exactly_on_a_limit(mode, hi, lo):
    assert phase2([20.2944], 20.2944, 6.7056, mode) == [hi]
    assert phase2([6.7056], 20.2944, 6.7056, mode) == [lo]
    assert phase2([20.29441], 20.2944, 6.7056, mode) == ["high"] and phase2([6.70559], 20.2944, 6.7056, mode) == ["low"]


def test_bad_comparison_and_empty():
    with pytest.raises(ValueError):
        phase2([1], 2, 0, "loose")
    assert phase2([], 2, 0) == []


def test_limit_comparison_config(monkeypatch):
    monkeypatch.delenv("APP_CONFIG", raising=False)
    assert appconfig.get_limit_comparison() == "strict"
    monkeypatch.setenv("APP_CONFIG", json.dumps({"LIMIT_COMPARISON": "inclusive"}))
    assert appconfig.get_limit_comparison() == "inclusive"
    monkeypatch.setenv("APP_CONFIG", json.dumps({"LIMIT_COMPARISON": "x"}))
    with pytest.raises(appconfig.AppConfigError):
        appconfig.get_limit_comparison()


# ---- GET /series ----

def test_series_flags_only_the_22(monkeypatch):
    d = series(monkeypatch, [14, 22, 13])
    sig = [p["signals"] for p in d["points"]]
    assert sig[0] == [] and sig[2] == []
    assert [(s["rule_code"], s["side"], s["severity"]) for s in sig[1]] == [("beyond_limit", "high", "high")]
    p = d["points"][1]
    assert p["id"] == p["point_id"] == "1001" and p["limit_id"] == 1 and p["is_excluded"] is False
    assert_close(p["cl"], LIM.cl); assert_close(p["ucl"], LIM.ucl, 1e-3); assert_close(p["lcl"], LIM.lcl, 1e-3)
    assert d["limit_periods"] == [{"limit_id": 1, "valid_from": "2026-01-01T00:00:00.000000Z", "valid_to": None,
                                   "source": "BASELINE"}]
    assert d["limits"][0]["is_trial"] is False and "z" in p        # earlier fields are kept


def test_low_reading_is_side_low(monkeypatch):
    d = series(monkeypatch, [14, 5, 13])
    assert [(s["rule_code"], s["side"]) for s in d["points"][1]["signals"]] == [("beyond_limit", "low")]


def test_boundary_strict_default_and_inclusive(monkeypatch):
    rows = [limit_row(ucl=20.2944)]
    d = series(monkeypatch, [14, 20.2944, 13], rows)
    assert all(p["signals"] == [] for p in d["points"])
    d = series(monkeypatch, [14, 20.2944, 13], rows, comparison="strict")
    assert all(p["signals"] == [] for p in d["points"])
    d = series(monkeypatch, [14, 20.2944, 13], rows, comparison="inclusive")
    assert [s["side"] for s in d["points"][1]["signals"]] == ["high"] and d["points"][0]["signals"] == []


def test_late_reading_uses_the_limits_valid_at_its_timestamp(monkeypatch):
    rows = [limit_row("2026-01-01 00:00", "2026-01-01 00:02", 1, ucl=30.0, lcl=0.0),
            limit_row("2026-01-01 00:02", None, 2, ucl=LIM.ucl, lcl=LIM.lcl)]
    d = series(monkeypatch, [22, 22, 22, 22], rows)                 # 22 is inside limit row 1, beyond limit row 2
    assert [p["limit_id"] for p in d["points"]] == [1, 1, 2, 2]
    assert [len([s for s in p["signals"] if s["rule_code"] == "beyond_limit"]) for p in d["points"]] == [0, 0, 1, 1]
    assert [l["limit_id"] for l in d["limit_periods"]] == [1, 2]


def test_excluded_point_is_flagged_and_not_evaluated(monkeypatch):
    d = series(monkeypatch, [14, 22, 13], exclusion_reasons={1001: "bad batch 17"})
    p = d["points"][1]
    assert p["is_excluded"] is True and p["signals"] == [] and p["value"] == 22 and p["limit_id"] == 1
    assert [q["is_excluded"] for q in d["points"]] == [False, True, False]


def test_no_frozen_limits_shows_trial_limits_and_no_signals(monkeypatch):
    d = series(monkeypatch, [14, 22, 13], rows=[])
    assert d["limit_periods"] == [] and d["limits"][0]["is_trial"] is True
    assert all(p["signals"] == [] and p["limit_id"] is None for p in d["points"])
    assert all(p["cl"] is not None for p in d["points"])


# ---- stored signals and freeze ----

def test_stored_signals_carry_beyond_limit(monkeypatch):
    fake = FakeRepo(monkeypatch, values=[14, 22, 13], chart=chart_row(), limits=[limit_row()])
    with TestClient(app) as c:
        r = c.get("/api/v1/charts/10/signals", params=Q)
    s = r.json()["data"]["signals"]
    assert [(int(x["point_id"]), x["rule_code"], x["side"], x["severity"], x["limit_id"]) for x in s] == \
        [(1001, "beyond_limit", "high", "high", 1)]
    assert [x["rule_code"] for x in fake.stored_signals] == ["beyond_limit"]


def test_freeze_needs_the_quality_engineer_role(monkeypatch):
    FakeRepo(monkeypatch, values=SAMPLE_A, chart=chart_row())
    with TestClient(app) as c:
        assert c.post("/api/v1/charts/10/limits/freeze").status_code == 401
        r = c.post("/api/v1/charts/10/limits/freeze", headers={"X-User": "bob", "X-Role": "operator"})
        assert r.status_code == 403 and r.json()["code"] == "FORBIDDEN"
        r = c.post("/api/v1/charts/10/limits/freeze", headers=H, json={"locked_by": "ignored"})
    assert r.status_code == 201 and r.json()["data"]["locked_by"] == "alice"
