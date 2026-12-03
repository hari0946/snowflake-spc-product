import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from app.main import app
from app.spc import charts as chart_types
from app.spc import constants, rules
from app.spc.sigma import estimate_sigma
from tests.fakes import FakeRepo, chart_row
from tests.fixtures import SAMPLE_A, SAMPLE_E
from tests.helpers import assert_close

META_KEYS = {"n_used", "n_excluded", "n_null", "constants_version", "computed_at", "query_id"}


def client():
    return TestClient(app)


# ---- I_MR limit function (pure) ----

def test_imr_limits_follow_stated_formulas():
    lim = chart_types.imr_limits(SAMPLE_A)
    mrbar = np.abs(np.diff(SAMPLE_A)).mean()
    assert_close(lim.cl, SAMPLE_A.mean())
    assert_close(lim.sigma, mrbar / constants.d2(2))
    assert_close(lim.ucl - lim.cl, constants.E2(2) * mrbar)
    assert_close(lim.cl - lim.lcl, constants.E2(2) * mrbar)
    assert_close(lim.ucl - lim.cl, 3 * lim.sigma)
    assert (lim.sigma_method, lim.n_points) == ("mr", 10)
    assert_close(lim.sigma, estimate_sigma(SAMPLE_A, "mr"))


def test_imr_needs_two_points():
    from app.errors import InsufficientData
    with pytest.raises(InsufficientData):
        chart_types.imr_limits(np.array([1.0]))


# ---- parameters ----

def test_get_parameter(monkeypatch):
    FakeRepo(monkeypatch)
    with client() as c:
        r = c.get("/api/v1/parameters/1")
        assert r.status_code == 200
        body = r.json()
        assert set(body["meta"]) == META_KEYS
        assert body["data"] == {"param_id": 1, "machine_id": "M1", "tag": "T1", "uom": "mm", "lsl": 1.0, "usl": 9.0,
                                "target": None, "resolution": 0.01, "is_one_sided": False, "is_control_material": False, "expected_drift": False, "is_customer_critical": False}
        r = c.get("/api/v1/parameters/2")
        assert r.status_code == 404 and r.json()["code"] == "PARAMETER_NOT_FOUND"
        assert c.get("/api/v1/parameters/abc").status_code == 400


# ---- create chart ----

BODY = {"param_id": 1, "chart_type": "I_MR", "subgroup_mode": "column", "rule_set": "WE",
        "baseline_from": "2026-01-01T00:00:00Z", "baseline_to": "2026-01-01T00:10:00Z"}


def test_create_chart(monkeypatch):
    fake = FakeRepo(monkeypatch)
    with client() as c:
        r = c.post("/api/v1/charts", json=BODY)
    assert r.status_code == 201
    d = r.json()["data"]
    assert d["chart_id"] == 77 and d["chart_type"] == "I_MR" and d["lambda"] is None
    assert d["baseline_from"] == "2026-01-01T00:00:00.000000Z"
    assert fake.inserted_charts[0]["param_id"] == 1


@pytest.mark.parametrize("patch,status,code", [
    ({"param_id": 2}, 404, "PARAMETER_NOT_FOUND"),
    ({"chart_type": "NOPE"}, 400, "UNSUPPORTED_CHART_TYPE"),
    ({"rule_set": "BOGUS"}, 400, "INVALID_INPUT"),
    ({"subgroup_mode": "size"}, 400, "INVALID_INPUT"),
    ({"subgroup_mode": "time"}, 400, "INVALID_INPUT"),
    ({"baseline_to": "2025-01-01T00:00:00Z"}, 400, "INVALID_INPUT"),
    ({"baseline_to": None}, 400, "INVALID_INPUT"),
])
def test_create_chart_validation(monkeypatch, patch, status, code):
    FakeRepo(monkeypatch)
    with client() as c:
        r = c.post("/api/v1/charts", json={**BODY, **patch})
    assert r.status_code == status and r.json()["code"] == code


# ---- freeze ----

def test_freeze_happy_path(monkeypatch):
    fake = FakeRepo(monkeypatch, values=SAMPLE_A, chart=chart_row())
    with client() as c:
        r = c.post("/api/v1/charts/10/limits/freeze", headers={"X-User": "alice", "X-Role": "quality_engineer"})
    assert r.status_code == 201, r.text
    d, meta = r.json()["data"], r.json()["meta"]
    lim = chart_types.imr_limits(SAMPLE_A)
    assert_close(d["cl"], lim.cl)
    assert_close(d["ucl"], lim.ucl)
    assert_close(d["sigma"], lim.sigma)
    assert (d["sigma_method"], d["n_points"], d["limit_source"], d["locked_by"]) == ("mr", 10, "phase1", "alice")
    assert d["valid_from"] == "2026-01-01T00:10:00.000000Z" and d["valid_to"] is None
    assert d["source_query_id"] == "q-meas" and d["limit_id"] == 501
    assert meta["n_used"] == 10 and meta["query_id"] == "q-insert-limits"
    assert fake.inserted_limits[0]["valid_to"] is None


def test_freeze_preconditions(monkeypatch):
    FakeRepo(monkeypatch, values=SAMPLE_A, chart=chart_row(BASELINE_FROM=None, BASELINE_TO=None))
    with client() as c:
        r = c.post("/api/v1/charts/10/limits/freeze", headers={"X-User": "alice", "X-Role": "quality_engineer"})
    assert r.status_code == 409 and r.json()["code"] == "BASELINE_NOT_SET"

    open_row = {"LIMIT_ID": 1, "CHART_ID": 10, "CL": 1, "UCL": 2, "LCL": 0, "SIGMA": 1, "SIGMA_METHOD": "mr",
                "N_POINTS": 3, "LIMIT_SOURCE": "BASELINE", "VALID_FROM": "2026-01-01", "VALID_TO": None,
                "LOCKED_BY": "x", "LOCKED_AT": "2026-01-01", "CONSTANTS_VERSION": None, "SOURCE_QUERY_ID": "q"}
    FakeRepo(monkeypatch, values=SAMPLE_A, chart=chart_row(), limits=[open_row])
    with client() as c:
        r = c.post("/api/v1/charts/10/limits/freeze", headers={"X-User": "alice", "X-Role": "quality_engineer"})
        assert r.status_code == 409 and r.json()["code"] == "LIMITS_ALREADY_FROZEN"
        assert c.post("/api/v1/charts/99/limits/freeze", headers={"X-User": "alice", "X-Role": "quality_engineer"}).status_code == 404
        assert c.post("/api/v1/charts/10/limits/freeze").status_code == 401


def test_freeze_insufficient_data(monkeypatch):
    FakeRepo(monkeypatch, values=[5.0], chart=chart_row())
    with client() as c:
        r = c.post("/api/v1/charts/10/limits/freeze", headers={"X-User": "alice", "X-Role": "quality_engineer"})
    assert r.status_code == 422
    assert (r.json()["code"], r.json()["n_found"], r.json()["n_required"]) == ("INSUFFICIENT_DATA", 1, 2)


# ---- series ----

Q = {"from": "2026-01-01T00:00:00Z", "to": "2026-01-02T00:00:00Z"}


def frozen_row(valid_from, valid_to=None, lid=1, cl=13.0, sigma=1.0):
    return {"LIMIT_ID": lid, "CHART_ID": 10, "CL": cl, "UCL": cl + 3 * sigma, "LCL": cl - 3 * sigma, "SIGMA": sigma,
            "SIGMA_METHOD": "mr", "N_POINTS": 5, "LIMIT_SOURCE": "BASELINE", "VALID_FROM": valid_from,
            "VALID_TO": valid_to, "LOCKED_BY": "a", "LOCKED_AT": "2026-01-01", "CONSTANTS_VERSION": None,
            "SOURCE_QUERY_ID": "q"}


def test_series_trial_without_frozen_row(monkeypatch):
    FakeRepo(monkeypatch, values=SAMPLE_E, chart=chart_row())
    with client() as c:
        r = c.get("/api/v1/charts/10/series", params=Q)
    assert r.status_code == 200, r.text
    d = r.json()["data"]
    assert len(d["limits"]) == 1 and d["limits"][0]["is_trial"] is True and d["limits"][0]["limit_id"] is None
    lim = chart_types.imr_limits(SAMPLE_E)
    assert_close(d["limits"][0]["cl"], lim.cl)
    assert all(p["signals"] == [] and p["z"] is not None for p in d["points"])
    assert_close(d["points"][0]["z"], (SAMPLE_E[0] - lim.cl) / lim.sigma)
    assert d["points"][0]["point_id"] == "1000" and d["points"][0]["t"].endswith("Z")
    assert r.json()["meta"]["n_used"] == 9


def test_series_trial_with_too_few_points_has_no_limits(monkeypatch):
    FakeRepo(monkeypatch, values=[3.0], chart=chart_row())
    with client() as c:
        d = c.get("/api/v1/charts/10/series", params=Q).json()["data"]
    assert d["limits"] == [] and d["points"][0]["z"] is None and d["points"][0]["z_reason_code"] == "NO_LIMITS"


def test_series_frozen_segments_and_signals(monkeypatch):
    # one point per minute from 00:00; limit row 1 covers [00:02, 00:05), row 2 covers [00:05, open)
    values = [13, 13, 20, 13, 13, 13, 6, 13]
    rows = [frozen_row("2026-01-01 00:02", "2026-01-01 00:05", 1), frozen_row("2026-01-01 00:05", None, 2, cl=12.0)]
    FakeRepo(monkeypatch, values=values, chart=chart_row(), limits=rows)
    seen = []

    def spy(ctx, params=None):
        seen.append(ctx.x.tolist())
        out = []
        for i, zi in enumerate(ctx.z):
            if abs(zi) > 3:
                out.append(rules.make_signal(i, "SPY", "UPPER" if zi > 0 else "LOWER", "high", [max(i - 1, 0)]))
        return out

    monkeypatch.setattr(rules, "RULES", {"SPY": spy})
    monkeypatch.setattr(rules, "RULE_SETS", {"WE": ("SPY",), "NELSON": (), "AIAG": (), "WESTGARD": ()})
    with client() as c:
        r = c.get("/api/v1/charts/10/series", params=Q)
    d = r.json()["data"]
    assert seen == [[20.0, 13.0, 13.0], [13.0, 6.0, 13.0]]  # patterns never cross the limit change
    by_id = {int(p["point_id"]): p for p in d["points"]}
    assert by_id[1000]["z"] is None and by_id[1000]["z_reason_code"] == "NO_LIMITS"   # before the first row
    assert by_id[1002]["signals"] == [{"rule_code": "SPY", "decision": None, "side": "high", "severity": "high",
                                           "pattern_point_ids": ["1002"]}]
    assert by_id[1006]["signals"][0]["side"] == "low"
    assert by_id[1006]["signals"][0]["pattern_point_ids"] == ["1005", "1006"]
    assert [l["limit_id"] for l in d["limits"]] == [1, 2] and not any(l["is_trial"] for l in d["limits"])


def test_series_zero_sigma_gives_null_z(monkeypatch):
    FakeRepo(monkeypatch, values=[5, 5, 5], chart=chart_row(),
             limits=[frozen_row("2026-01-01 00:00", None, 1, cl=5.0, sigma=0.0)])
    with client() as c:
        d = c.get("/api/v1/charts/10/series", params=Q).json()["data"]
    assert all(p["z"] is None and p["z_reason_code"] == "ZERO_SIGMA" for p in d["points"])


def test_series_errors(monkeypatch):
    FakeRepo(monkeypatch, values=SAMPLE_A, chart=chart_row())
    with client() as c:
        assert c.get("/api/v1/charts/99/series", params=Q).status_code == 404
        bad = c.get("/api/v1/charts/10/series", params={"from": Q["to"], "to": Q["from"]})
        assert bad.status_code == 400 and bad.json()["code"] == "INVALID_INPUT"
        assert c.get("/api/v1/charts/10/series", params={"from": Q["from"]}).status_code == 400


def test_create_chart_rejects_non_finite_numbers(monkeypatch):
    FakeRepo(monkeypatch)
    raw = '{"param_id": 1, "chart_type": "I_MR", "subgroup_mode": "column", "rule_set": "WE", "lambda": NaN}'
    with client() as c:
        r = c.post("/api/v1/charts", content=raw, headers={"content-type": "application/json"})
    assert r.status_code == 400 and r.json()["code"] == "INVALID_INPUT"


# ---- stored signals ----

def _spy_rules(monkeypatch):
    def spy(ctx, params=None):
        return [rules.make_signal(i, "SPY", "UPPER" if zi > 0 else "LOWER", "medium", [max(i - 1, 0)])
                for i, zi in enumerate(ctx.z) if abs(zi) > 3]

    def other(ctx, params=None):
        return [rules.make_signal(0, "OTHER", None, "low", [])]

    monkeypatch.setattr(rules, "RULES", {"SPY": spy, "OTHER": other})
    monkeypatch.setattr(rules, "RULE_SETS", {"WE": ("SPY", "OTHER"), "NELSON": (), "AIAG": (), "WESTGARD": ()})
    monkeypatch.setattr(rules, "RULE_NAMES", {"SPY": "Spy rule"})


def test_signals_evaluate_store_return(monkeypatch):
    values = [13, 13, 20, 13, 13, 13, 6, 13]
    rows = [frozen_row("2026-01-01 00:02", "2026-01-01 00:05", 1), frozen_row("2026-01-01 00:05", None, 2, cl=12.0)]
    fake = FakeRepo(monkeypatch, values=values, chart=chart_row(), limits=rows)
    _spy_rules(monkeypatch)
    with client() as c:
        r = c.get("/api/v1/charts/10/signals", params=Q)
    assert r.status_code == 200, r.text
    sig = r.json()["data"]["signals"]
    assert [(int(s["point_id"]), s["rule_code"]) for s in sig] == [(1002, "SPY"), (1002, "OTHER"), (1005, "OTHER"), (1006, "SPY")] \
        or sorted((int(s["point_id"]), s["rule_code"]) for s in sig) == [(1002, "OTHER"), (1002, "SPY"), (1005, "OTHER"), (1006, "SPY")]
    spy = next(s for s in sig if s["rule_code"] == "SPY" and s["point_id"] == "1006")
    assert {k: v for k, v in spy.items() if k != "signal_id"} == {
        "point_id": "1006", "t": "2026-01-01T00:06:00.000000Z", "rule_code": "SPY", "rule_name": "Spy rule", "side": "low", "severity": "medium",
        "pattern_point_ids": ["1005", "1006"], "limit_id": 2, "acknowledged_by": None, "acknowledged_at": None, "acknowledge_note": None}
    other = next(s for s in sig if s["rule_code"] == "OTHER")
    assert other["rule_name"] == "OTHER" and other["side"] is None  # name falls back to the code
    chart_id, stored, window = fake.signal_calls[0]
    assert chart_id == 10 and window[0] == 1 and len(stored) == 4
    assert {s["limit_id"] for s in stored} == {1, 2}   # evaluated per limit row
    assert r.json()["meta"]["query_id"] == "q-fetch-signals"


def test_signals_rule_code_filter_and_unknown_code(monkeypatch):
    rows = [frozen_row("2026-01-01 00:00", None, 1)]
    FakeRepo(monkeypatch, values=[13, 13, 20, 13, 13, 13, 6, 13], chart=chart_row(), limits=rows)
    _spy_rules(monkeypatch)
    with client() as c:
        s = c.get("/api/v1/charts/10/signals", params={**Q, "rule_code": "SPY"}).json()["data"]["signals"]
        assert {x["rule_code"] for x in s} == {"SPY"}
        r = c.get("/api/v1/charts/10/signals", params={**Q, "rule_code": "NOPE"})
        assert r.status_code == 400 and r.json()["code"] == "INVALID_INPUT"


def test_signals_without_frozen_limits_store_nothing(monkeypatch):
    fake = FakeRepo(monkeypatch, values=SAMPLE_E, chart=chart_row())
    _spy_rules(monkeypatch)
    with client() as c:
        r = c.get("/api/v1/charts/10/signals", params=Q)
    assert r.status_code == 409 and r.json()["code"] == "LIMITS_NOT_FROZEN"                # guardrail 34.1: refused, nothing evaluated
    assert fake.signal_calls == [] and fake.stored_signals == []


def test_signals_errors(monkeypatch):
    FakeRepo(monkeypatch, values=SAMPLE_A, chart=chart_row())
    with client() as c:
        assert c.get("/api/v1/charts/99/signals", params=Q).status_code == 404
        assert c.get("/api/v1/charts/10/signals", params={"from": Q["to"], "to": Q["from"]}).status_code == 400
        assert c.get("/api/v1/charts/10/signals", params={"from": Q["from"]}).status_code == 400
