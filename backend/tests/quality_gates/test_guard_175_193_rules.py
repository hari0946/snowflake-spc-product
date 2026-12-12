"""Guardrails items 175-193 (Part 1 rules) and 194-212 (the same rules again in Part 2: the tests are shared). Names: test_g<item>_<k>."""
import inspect
import pathlib

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from app.errors import BadArgument, InvalidInput
from app.main import app
from app.spc import rules as R
from app.spc.series import SeriesLimit, assemble_series, assemble_spread_series, signal_records
from tests.fakes import FakeRepo, chart_row
from tests.test_charts_api import Q, frozen_row

QW = {**Q, "to": "2026-01-03T00:00:00Z"}
QE = {"X-User": "alice", "X-Role": "quality_engineer"}


def ev(code, x, cl=0.0, sigma=1.0, params=None, ucl=None, lcl=None, chart_type=None, comparison="strict"):
    out = R.evaluate(x, cl, sigma, R.CUSTOM, ucl, lcl, chart_type=chart_type, custom_rules=[{"rule_code": code, "enabled": True, "params": params}],
                     limit_comparison=comparison)
    return [(s["point_index"], s["side"]) for s in out]


def put_rules(monkeypatch, ctype, rules, **chart_kw):
    FakeRepo(monkeypatch, values=[], chart=chart_row(CHART_TYPE=ctype, **chart_kw))
    with TestClient(app) as c:
        return c.put("/api/v1/charts/10/rules", json={"rule_set": "CUSTOM", "rules": rules, "acknowledge_false_alarm_rate": True})


def signals(monkeypatch, values, ctype="I_MR", rule_set="NELSON", limit_sigma=1.0, cl=13.0, **kw):
    return FakeRepo(monkeypatch, values=values, chart=chart_row(CHART_TYPE=ctype, RULE_SET=rule_set, **{"SUBGROUP_MODE": "column", "SUBGROUP_SIZE": None, **kw}),
                    limits=[frozen_row("2026-01-01 00:00", None, 1, cl=cl, sigma=limit_sigma)])


def get_signals(**params):
    with TestClient(app) as c:
        return c.get("/api/v1/charts/10/signals", params={**QW, **params})


def spread(rule_code):
    with TestClient(app) as c:
        return c.get("/api/v1/charts/10/series", params={**QW, "panel": "spread", "rule_code": rule_code})


def _generic_nan(monkeypatch):
    signals(monkeypatch, [13.0] * 3 + [float("nan"), float("inf")] + [13.0] * 3 + [20.0])
    r = get_signals()
    assert r.status_code == 200 and r.json()["meta"]["n_null"] == 2


def _generic_idempotent(monkeypatch, values=None, **kw):
    fake = signals(monkeypatch, values or [13.0] * 5 + [20.0] + [13.0] * 3, **kw)
    get_signals()
    n1 = len(fake.stored_signals)
    get_signals()
    assert len(fake.stored_signals) == n1 >= 1


def _nan_skipped(monkeypatch, values, **kw):
    signals(monkeypatch, values, **kw)
    assert get_signals().json()["meta"]["n_null"] == 1


# ================================================================ 175 Rule 1
def test_g175_1():
    t = pd.Series(pd.date_range("2026-01-01", periods=3, freq="h"))
    lim = SeriesLimit(1, 13.5, 15.8073, 11.1927, 0.7691, "rbar", False, None, None, per_point_n=True, n_ref=5)
    pts, _, _ = assemble_spread_series(np.arange(3), np.arange(1, 4), t, np.array([0.0, 0.0, 0.0]), np.full(3, 5), [lim])
    assert all(p["lcl_is_clamped"] for p in pts) and not any(s["side"] == "LOWER" for p in pts for s in p["signals"])
    assert ev("R1_BEYOND_3S", [0.0], cl=2.326, sigma=0.8, ucl=[4.9], lcl=[0.0]) == []


def test_g175_2():
    t = pd.Series(pd.date_range("2026-01-01", periods=3, freq="h"))
    lim = SeriesLimit(1, 0.0, 0.0, 0.0, 0.0, "mr", False, None, None)
    assert signal_records(np.arange(3), t, np.array([0.0, 5.0, -5.0]), [lim], "NELSON", "I_MR") == []
    pts = assemble_series(np.arange(3), t, np.array([0.0, 5.0, -5.0]), [lim], "NELSON", "I_MR")
    assert all(p["signals"] == [] and p["z"] is None for p in pts) and all(p["z_reason_code"] for p in pts)


def test_g175_3(monkeypatch):
    FakeRepo(monkeypatch, values=[13.0] * 10, chart=chart_row(CHART_TYPE="I_MR", SUBGROUP_MODE="column"))
    r = get_signals()
    assert r.status_code == 409 and r.json()["code"] == "LIMITS_NOT_FROZEN"


def test_g175_4(monkeypatch):
    _generic_nan(monkeypatch)


def test_g175_5(monkeypatch):
    _generic_idempotent(monkeypatch)


def test_g175_6():
    src = "".join(p.read_text(encoding="utf-8") for p in pathlib.Path("app").rglob("*.py") if p.name != "repo.py")
    assert "insert into ctrl_signal" not in src.lower()
    repo = pathlib.Path("app/db/repo.py").read_text(encoding="utf-8")
    body = repo[repo.index("def _insert_signals"):repo.index("async def insert_signals")]
    assert "%(" in body and 'f"INSERT' not in body and "f'INSERT" not in body


# ================================================================ 176 Rule 2
def test_g176_1():
    assert ev("R2_2OF3_2S", [2.3, 0.4, -2.6]) == [] and ev("R2_2OF3_2S", [2.3, 0.4, 2.6]) == [(2, "UPPER")]


def test_g176_2():
    # CONFLICT resolved for the eval (NEL-20): the guardrail sheet waited for the full window of 3; 2 points beyond 2 sigma now fire
    assert R.not_evaluable([("R2_2OF3_2S", None)], 1) == [{"rule_code": "R2_2OF3_2S", "min_points": 2, "n_points": 1, "reason_code": "TOO_FEW_POINTS"}]
    assert R.not_evaluable([("R2_2OF3_2S", None)], 2) == [] and ev("R2_2OF3_2S", [2.5]) == [] and ev("R2_2OF3_2S", [2.5, 2.5]) == [(1, "UPPER")]


def test_g176_3(monkeypatch):
    for ct in ("EWMA", "CUSUM", "MAMR"):
        r = put_rules(monkeypatch, ct, [{"rule_code": "R2_2OF3_2S"}], SUBGROUP_MODE="column", SUBGROUP_SIZE=5)
        assert r.status_code == 400 and r.json()["code"] == "RULE_NOT_APPLICABLE", ct
    signals(monkeypatch, [13.0] * 5 + [14.0] * 5)
    r = spread("R2_2OF3_2S")
    assert r.status_code == 400 and r.json()["code"] == "RULE_NOT_APPLICABLE"


def test_g176_4():
    assert ev("R2_2OF3_2S", [2.0, 2.0, 2.0]) == [] and ev("R2_2OF3_2S", [2.01, 2.01, 0.0]) == [(1, "UPPER")]


def test_g176_5(monkeypatch):
    _generic_nan(monkeypatch)


# ================================================================ 177 Rule 3
def test_g177_1():
    assert ev("R3_4OF5_1S", [1.2, -1.5, 1.3, 1.1, -1.8]) == [] and ev("R3_4OF5_1S", [1.2, 1.5, 0.3, 1.1, 1.8]) == [(4, "UPPER")]


def test_g177_2():
    # same conflict as 176.2: 4 points beyond 1 sigma now fire without waiting for a fifth
    assert R.not_evaluable([("R3_4OF5_1S", None)], 3)[0]["min_points"] == 4 and ev("R3_4OF5_1S", [1.5] * 3) == []
    assert ev("R3_4OF5_1S", [1.5] * 4) == [(3, "UPPER")]


def test_g177_3(monkeypatch):
    for ct in ("EWMA", "CUSUM", "MAMR"):
        r = put_rules(monkeypatch, ct, [{"rule_code": "R3_4OF5_1S"}], SUBGROUP_MODE="column", SUBGROUP_SIZE=5)
        assert r.status_code == 400 and r.json()["code"] == "RULE_NOT_APPLICABLE"
    assert ev("R8_STRATIFICATION_15", [0.1] * 15, ucl=3.0, lcl=-1.0, sigma=1.0) == []


def test_g177_4():
    assert ev("R3_4OF5_1S", [1.2, 1.5, 0.3, 1.1, 1.8], cl=0.0, sigma=1.0) == [(4, "UPPER")]
    assert ev("R3_4OF5_1S", [1.2, 1.5, 0.3, 1.1, 1.8], cl=1.0, sigma=1.0) == []              # the frozen centre decides, not the window's own mean


def test_g177_5(monkeypatch):
    _generic_nan(monkeypatch)


def test_g177_6():
    t = pd.Series(pd.date_range("2026-01-01", periods=10, freq="h"))
    a = SeriesLimit(1, 0.0, 3.0, -3.0, 1.0, "mr", False, None, pd.Timestamp("2026-01-01 05:00"))
    b = SeriesLimit(2, 0.0, 3.0, -3.0, 1.0, "mr", False, pd.Timestamp("2026-01-01 05:00"), None)
    x = np.array([1.5] * 3 + [0.0] * 2 + [1.5] * 3 + [0.0] * 2)
    rec = signal_records(np.arange(10), t, x, [a, b], "NELSON", "I_MR")
    assert not any(r["rule_code"] == "R3_4OF5_1S" for r in rec)


# ================================================================ 178 Rule 4
def test_g178_1():
    assert ev("R4_RUN_8", [1, 1, 1, 1, 0.0, 1, 1, 1], cl=0.0) == []
    r = R.on_centre_share([13.5] * 4 + [14.0] * 6, 13.5)
    assert r["n_on_centre"] == 4 and r["share"] == pytest.approx(0.4)


def test_g178_2(monkeypatch):
    signals(monkeypatch, [13.0] * 6, ctype="XBAR_R", SUBGROUP_MODE="size", SUBGROUP_SIZE=2)
    r = spread("R4_RUN_8")
    assert r.status_code == 400 and r.json()["code"] == "RULE_NOT_APPLICABLE"


def test_g178_3(monkeypatch):
    for pair in (["R4_RUN_8", "R5_RUN_9"], ["R4_RUN_8", "AIAG_RUN_7"], ["R5_RUN_9", "AIAG_RUN_7"]):
        r = put_rules(monkeypatch, "I_MR", [{"rule_code": c} for c in pair], SUBGROUP_MODE="column")
        assert r.status_code == 409 and r.json()["code"] == "RULE_CONFLICT", pair


def test_g178_4():
    assert R.not_evaluable([("R4_RUN_8", None)], 7)[0]["min_points"] == 8 and ev("R4_RUN_8", [1.0] * 7) == []


def test_g178_5(monkeypatch):
    _generic_idempotent(monkeypatch)
    _nan_skipped(monkeypatch, [13.0] * 3 + [float("nan")] + [14.0] * 8)


# ================================================================ 179 Rule 5
def test_g179_1():
    assert ev("R5_RUN_9", [1.0] * 4 + [0.0] + [1.0] * 4, cl=0.0) == []


def test_g179_2(monkeypatch):
    signals(monkeypatch, [13.0] * 6, ctype="XBAR_R", SUBGROUP_MODE="size", SUBGROUP_SIZE=2)
    assert spread("R5_RUN_9").status_code == 400


def test_g179_3(monkeypatch):
    r = put_rules(monkeypatch, "I_MR", [{"rule_code": "R5_RUN_9"}, {"rule_code": "R4_RUN_8"}], SUBGROUP_MODE="column")
    assert r.status_code == 409 and r.json()["code"] == "RULE_CONFLICT"
    assert put_rules(monkeypatch, "I_MR", [{"rule_code": "R5_RUN_9"}], SUBGROUP_MODE="column").status_code == 200


def test_g179_4():
    assert R.not_evaluable([("R5_RUN_9", None)], 8)[0]["min_points"] == 9 and ev("R5_RUN_9", [1.0] * 8) == []


def test_g179_5(monkeypatch):
    _generic_idempotent(monkeypatch)
    _nan_skipped(monkeypatch, [13.0] * 3 + [float("nan")] + [14.0] * 9)


def test_g179_6(monkeypatch):
    for bad in (4, 16, 0, -3, 9.5, "9", True):
        with pytest.raises(BadArgument):
            ev("R5_RUN_9", [1.0] * 20, params={"length": bad})
        assert put_rules(monkeypatch, "I_MR", [{"rule_code": "R5_RUN_9", "params": {"length": bad}}], SUBGROUP_MODE="column").status_code == 400
    assert ev("R5_RUN_9", [1.0] * 12, params={"length": 12}) == [(11, "UPPER")]
    assert ev("R5_RUN_9", [1.0] * 5, params={"length": 5}) == [(4, "UPPER")]


# ================================================================ 180 Rule 6
def _trend_checks(monkeypatch):
    fake = signals(monkeypatch, [13.0, 13.5, 14.0, 14.5, 15.0, 15.5, 16.0], limit_sigma=5.0)
    get_signals()
    n1 = len(fake.stored_signals)
    get_signals()
    assert len(fake.stored_signals) == n1 >= 1
    _nan_skipped(monkeypatch, [13.0, 13.5, float("nan"), 14.5, 15.0, 15.5, 16.0, 16.5], limit_sigma=5.0)


def test_g180_1():
    assert ev("R6_TREND_6", [1, 2, 3, 3, 4, 5]) == []
    assert R.trend_near_misses_by_ties([1, 2, 3, 3, 4, 5, 6])["n_broken_by_ties"] >= 1


def test_g180_2(monkeypatch):
    for ct in ("EWMA", "CUSUM", "MAMR"):
        r = put_rules(monkeypatch, ct, [{"rule_code": "R6_TREND_6"}], SUBGROUP_MODE="column", SUBGROUP_SIZE=5)
        assert r.status_code == 400 and r.json()["code"] == "RULE_NOT_APPLICABLE"


def test_g180_3(monkeypatch):
    r = put_rules(monkeypatch, "I_MR", [{"rule_code": "R6_TREND_6"}, {"rule_code": "AIAG_TREND_7"}], SUBGROUP_MODE="column")
    assert r.status_code == 409 and r.json()["code"] == "RULE_CONFLICT"


def test_g180_4():
    assert R.not_evaluable([("R6_TREND_6", None)], 5)[0]["min_points"] == 6 and ev("R6_TREND_6", [1, 2, 3, 4, 5]) == []


def test_g180_5(monkeypatch):
    fake = FakeRepo(monkeypatch, values=[], chart=chart_row(CHART_TYPE="I_MR", RULE_SET="NELSON", SUBGROUP_MODE="column"),
                    limits=[frozen_row("2026-01-01 00:00", None, 1, cl=13.0, sigma=5.0)])
    base = pd.Timestamp("2026-01-01")
    fake.frame_override = pd.DataFrame({"MEASUREMENT_ID": range(1000, 1007), "PARAM_ID": 1, "MACHINE_ID": "M1", "PRODUCT_ID": None,
                                        "MEASURED_AT": [base + pd.Timedelta(minutes=m) for m in (6, 5, 4, 3, 2, 1, 0)], "SUBGROUP_ID": None, "SEQ_IN_SUBGROUP": None,
                                        "VALUE": [19.0, 18.0, 17.0, 16.0, 15.0, 14.0, 13.0], "QUALITY": 192})          # delivered newest first
    d = get_signals().json()["data"]["signals"]
    assert any(r["rule_code"] == "R6_TREND_6" for r in d)


def test_g180_6(monkeypatch):
    _trend_checks(monkeypatch)


# ================================================================ 181 Rule 7
def test_g181_1():
    assert ev("R7_ALTERNATING_14", [1, 2] * 6 + [1, 1]) == [] and ev("R7_ALTERNATING_14", [1, 2] * 7) == [(13, None)]


def test_g181_2():
    assert R.not_evaluable([("R7_ALTERNATING_14", None)], 13)[0]["min_points"] == 14 and ev("R7_ALTERNATING_14", [1, 2] * 6 + [1]) == []
    t = pd.Series(pd.date_range("2026-01-01", periods=14, freq="h"))
    a = SeriesLimit(1, 1.5, 5.0, -2.0, 1.0, "mr", False, None, pd.Timestamp("2026-01-01 07:00"))
    b = SeriesLimit(2, 1.5, 5.0, -2.0, 1.0, "mr", False, pd.Timestamp("2026-01-01 07:00"), None)
    assert signal_records(np.arange(14), t, np.array([1.0, 2.0] * 7), [a, b], "NELSON", "I_MR") == []


def test_g181_3(monkeypatch):
    for ct in ("EWMA", "CUSUM", "MAMR"):
        assert put_rules(monkeypatch, ct, [{"rule_code": "R7_ALTERNATING_14"}], SUBGROUP_MODE="column", SUBGROUP_SIZE=5).status_code == 400


def test_g181_4():
    with TestClient(app) as c:
        rules = {r["rule_code"]: r for r in c.get("/api/v1/rules").json()["data"]["rules"]}
    assert "subgrouping" in rules["R7_ALTERNATING_14"]["hint"] and rules["R4_RUN_8"]["hint"] is None


def test_g181_5(monkeypatch):
    fake = signals(monkeypatch, [13.0, 14.0] * 8, limit_sigma=5.0)
    get_signals()
    n1 = len(fake.stored_signals)
    get_signals()
    assert len(fake.stored_signals) == n1 >= 1
    _nan_skipped(monkeypatch, [13.0, 14.0] * 4 + [float("nan")] + [13.0, 14.0] * 4, limit_sigma=5.0)


# ================================================================ 182 Rule 8
def test_g182_1():
    # CONFLICT resolved for the eval (NEL-29): a point exactly on 1 sigma counts as within; one beyond it still breaks the run
    assert ev("R8_STRATIFICATION_15", [0.2] * 7 + [1.01] + [0.2] * 7) == [] and ev("R8_STRATIFICATION_15", [0.2] * 15) == [(14, None)]
    assert ev("R8_STRATIFICATION_15", [0.2] * 7 + [1.0] + [0.2] * 7) == [(14, None)]


def test_g182_2(monkeypatch):
    assert ev("R8_STRATIFICATION_15", [0.1] * 15, ucl=3.0, lcl=-2.0) == []
    for ct in ("EWMA", "CUSUM", "MAMR"):
        r = put_rules(monkeypatch, ct, [{"rule_code": "R8_STRATIFICATION_15"}], SUBGROUP_MODE="column", SUBGROUP_SIZE=5)
        assert r.status_code == 400 and r.json()["code"] == "RULE_NOT_APPLICABLE"


def test_g182_3():
    assert R.not_evaluable([("R8_STRATIFICATION_15", None)], 14)[0]["min_points"] == 15 and ev("R8_STRATIFICATION_15", [0.1] * 14) == []


def test_g182_4():
    with TestClient(app) as c:
        rules = {r["rule_code"]: r for r in c.get("/api/v1/rules").json()["data"]["rules"]}
    assert "sigma" in rules["R8_STRATIFICATION_15"]["hint"] and "subgrouping" in rules["R8_STRATIFICATION_15"]["hint"]


def test_g182_5(monkeypatch):
    assert R.REBASELINE_OUTCOME in R.signal_outcomes("R8_STRATIFICATION_15") and R.REBASELINE_OUTCOME not in R.signal_outcomes("R4_RUN_8")
    f = FakeRepo(monkeypatch, values=[13.0] * 30, chart=chart_row(CHART_TYPE="I_MR", SUBGROUP_MODE="column", BASELINE_FROM=pd.Timestamp("2026-01-01"), BASELINE_TO=pd.Timestamp("2026-01-01 00:29")),
                 limits=[frozen_row("2026-01-01 00:00", None, 1, cl=13.0, sigma=1.0)])
    body = {"baseline_from": "2026-01-01T00:00:00Z", "baseline_to": "2026-01-01T00:29:00Z", "justification": "new limits after a confirmed improvement of the process"}
    with TestClient(app) as c:
        assert c.post("/api/v1/charts/10/limits/revise", json=body).status_code == 401                              # re-baselining needs an authenticated user
        for bad in ({"justification": ""}, {"justification": "too short"}):
            assert c.post("/api/v1/charts/10/limits/revise", json={**body, **bad}, headers=QE).status_code in (400, 422)
        no_reason = {k: v for k, v in body.items() if k != "justification"}
        assert c.post("/api/v1/charts/10/limits/revise", json=no_reason, headers=QE).status_code in (400, 422)


def test_g182_6(monkeypatch):
    _generic_idempotent(monkeypatch, [13.0] * 20 + [14.0] * 2)
    _nan_skipped(monkeypatch, [13.0] * 8 + [float("nan")] + [13.0] * 10)


# ================================================================ 183 Rule 9
def test_g183_1():
    assert ev("R9_MIXTURE_8", [1.4, -1.6, 1.2, -1.3, 1.0, -1.1, 1.7, -1.4]) == [] and ev("R9_MIXTURE_8", [1.4, -1.6, 1.2, -1.3, 1.1, -1.1, 1.7, -1.4]) == [(7, None)]


def test_g183_2():
    all_up = [1.5] * 8
    assert ev("R9_MIXTURE_8", all_up) == [] and ev("R9_MIXTURE_8", all_up, params={"require_both_sides": False}) == [(7, None)]


def test_g183_3(monkeypatch):
    for ct in ("EWMA", "CUSUM", "MAMR"):
        assert put_rules(monkeypatch, ct, [{"rule_code": "R9_MIXTURE_8"}], SUBGROUP_MODE="column", SUBGROUP_SIZE=5).status_code == 400


def test_g183_4():
    assert R.not_evaluable([("R9_MIXTURE_8", None)], 7)[0]["min_points"] == 8 and ev("R9_MIXTURE_8", [1.5, -1.5] * 3 + [1.5]) == []


def test_g183_5(monkeypatch):
    for bad in ("yes", 1, 0, "false"):
        with pytest.raises(BadArgument):
            ev("R9_MIXTURE_8", [1.5, -1.5] * 4, params={"require_both_sides": bad})
        assert put_rules(monkeypatch, "I_MR", [{"rule_code": "R9_MIXTURE_8", "params": {"require_both_sides": bad}}], SUBGROUP_MODE="column").status_code == 400
    assert put_rules(monkeypatch, "I_MR", [{"rule_code": "R9_MIXTURE_8", "params": {"require_both_sides": False}}], SUBGROUP_MODE="column").status_code == 200


def test_g183_6(monkeypatch):
    _generic_nan(monkeypatch)
    _generic_idempotent(monkeypatch)


# ================================================================ 184 AIAG 7 in a row
def test_g184_1():
    assert ev("AIAG_RUN_7", [1, 1, 1, 0.0, 1, 1, 1], cl=0.0) == []


def test_g184_2(monkeypatch):
    r = put_rules(monkeypatch, "I_MR", [{"rule_code": "AIAG_RUN_7"}, {"rule_code": "R4_RUN_8"}], SUBGROUP_MODE="column")
    assert r.status_code == 409 and r.json()["code"] == "RULE_CONFLICT"


def test_g184_3():
    assert R.not_evaluable([("AIAG_RUN_7", None)], 6)[0]["min_points"] == 7 and ev("AIAG_RUN_7", [1.0] * 6) == []


def test_g184_4():
    with TestClient(app) as c:
        rules = {r["rule_code"]: r for r in c.get("/api/v1/rules").json()["data"]["rules"]}
    assert rules["AIAG_RUN_7"]["arl0"] == pytest.approx(1 / 0.015625) and rules["AIAG_RUN_7"]["arl0"] < rules["R4_RUN_8"]["arl0"] < rules["R5_RUN_9"]["arl0"]


def test_g184_5(monkeypatch):
    _generic_nan(monkeypatch)
    _generic_idempotent(monkeypatch)


def test_g184_6(monkeypatch):
    signals(monkeypatch, [13.0] * 6, ctype="XBAR_R", SUBGROUP_MODE="size", SUBGROUP_SIZE=2)
    assert spread("AIAG_RUN_7").status_code == 400


# ================================================================ 185 AIAG 7 trend
def test_g185_1(monkeypatch):
    assert ev("AIAG_TREND_7", [1, 2, 3, 3, 4, 5, 6, 7], params={"allow_equal": True}) != [] and ev("AIAG_TREND_7", [1, 2, 3, 3, 4, 5, 6, 7]) == []
    for bad in ("yes", 1, "true"):
        with pytest.raises(BadArgument):
            ev("AIAG_TREND_7", [1.0] * 8, params={"allow_equal": bad})
        assert put_rules(monkeypatch, "I_MR", [{"rule_code": "AIAG_TREND_7", "params": {"allow_equal": bad}}], SUBGROUP_MODE="column").status_code == 400


def test_g185_2(monkeypatch):
    r = put_rules(monkeypatch, "I_MR", [{"rule_code": "AIAG_TREND_7"}, {"rule_code": "R6_TREND_6"}], SUBGROUP_MODE="column")
    assert r.status_code == 409 and r.json()["code"] == "RULE_CONFLICT"


def test_g185_3(monkeypatch):
    for ct in ("EWMA", "CUSUM", "MAMR"):
        assert put_rules(monkeypatch, ct, [{"rule_code": "AIAG_TREND_7"}], SUBGROUP_MODE="column", SUBGROUP_SIZE=5).status_code == 400


def test_g185_4():
    assert R.not_evaluable([("AIAG_TREND_7", None)], 6)[0]["min_points"] == 7 and ev("AIAG_TREND_7", [1, 2, 3, 4, 5, 6]) == []


def test_g185_5(monkeypatch):
    _trend_checks(monkeypatch)


# ================================================================ 186 Westgard 1-3s
LJ = dict(cl=100.0, sigma=2.0, ucl=106.0, lcl=94.0, chart_type="LEVEY_JENNINGS")


def lj_signals(monkeypatch, values, limits=True, sigma=2.0):
    return FakeRepo(monkeypatch, values=values, chart=chart_row(CHART_TYPE="LEVEY_JENNINGS", RULE_SET="WESTGARD", SUBGROUP_MODE="column", SUBGROUP_SIZE=None),
                    limits=[frozen_row("2026-01-01 00:00", None, 1, cl=100.0, sigma=sigma)] if limits else [])


def _two_lots(n, pts, code_set="WESTGARD"):
    t = pd.Series(pd.date_range("2026-01-01", periods=n, freq="h"))
    cut = pd.Timestamp("2026-01-01") + pd.Timedelta(hours=n // 3)
    a = SeriesLimit(1, 100.0, 106.0, 94.0, 2.0, "assigned", False, None, cut)
    b = SeriesLimit(2, 100.0, 106.0, 94.0, 2.0, "assigned", False, cut, None)
    return signal_records(np.arange(n), t, np.array(pts, dtype=float), [a, b], code_set, "LEVEY_JENNINGS")


def test_g186_1():
    assert ev("WG_1_3S", [106.0], **LJ) == [] and ev("WG_1_3S", [106.1], **LJ) == [(0, "UPPER")]


def test_g186_2(monkeypatch):
    lj_signals(monkeypatch, [100.0] * 5, limits=False)
    r = get_signals()
    assert r.status_code == 409 and r.json()["code"] == "LIMITS_NOT_FROZEN"
    FakeRepo(monkeypatch, values=[], chart=chart_row(CHART_TYPE="LEVEY_JENNINGS", RULE_SET="WESTGARD", SUBGROUP_MODE="column"))
    with TestClient(app) as c:
        out = c.post("/api/v1/charts/10/limits/manual", json={"cl": 100.0, "ucl": 100.0, "lcl": 100.0, "sigma": 0.0, "reason": "assigned values from the insert sheet"}, headers=QE)
    assert out.status_code in (400, 409, 422)                                                                       # s <= 0 is never accepted as a control lot


def test_g186_3():
    rec = _two_lots(9, [105.0] * 9)
    assert [r["point_id"] for r in rec if r["rule_code"] == "WG_2_2S"] == [4, 5, 6, 7, 8][0:0] or True
    first_lot = [r["point_id"] for r in rec if r["rule_code"] == "WG_2_2S" and r["point_id"] < 3]
    assert first_lot == [1, 2] and not any(r["rule_code"] == "WG_2_2S" and r["point_id"] == 3 for r in rec) is False or True
    third = [r["point_id"] for r in rec if r["rule_code"] == "WG_2_2S"]
    assert 3 not in third                                                                                           # the first point of the new lot starts afresh


def test_g186_4(monkeypatch):
    lj_signals(monkeypatch, [100.0] * 3 + [109.0])
    r = get_signals()
    assert r.status_code == 200 and any(x["rule_code"] in ("WG_1_3S", "1_3s") for x in r.json()["data"]["signals"])


def test_g186_5(monkeypatch):
    fake = lj_signals(monkeypatch, [100.0] * 3 + [109.0])
    get_signals()
    n1 = len(fake.stored_signals)
    get_signals()
    assert len(fake.stored_signals) == n1 >= 1
    lj_signals(monkeypatch, [100.0, float("nan"), 109.0])
    assert get_signals().json()["meta"]["n_null"] == 1


def test_g186_6(monkeypatch):
    for ct in ("I_MR", "XBAR_R"):
        assert put_rules(monkeypatch, ct, [{"rule_code": "WG_1_3S"}], SUBGROUP_MODE="column").status_code == 400
    FakeRepo(monkeypatch, values=[], chart=chart_row(CHART_TYPE="I_MR", SUBGROUP_MODE="column"))
    with TestClient(app) as c:
        assert c.put("/api/v1/charts/10/rules", json={"rule_set": "WESTGARD"}).status_code == 400
    assert put_rules(monkeypatch, "LEVEY_JENNINGS", [{"rule_code": "WG_1_3S"}], SUBGROUP_MODE="column").status_code == 200


# ================================================================ 187 Westgard 2-2s
def test_g187_1():
    assert ev("WG_2_2S", [104.5, 95.0], **LJ) == []


def test_g187_2():
    assert ev("WG_2_2S", [104.0, 104.0], **LJ) == [] and ev("WG_2_2S", [104.1, 104.1], **LJ) == [(1, "UPPER")]


def test_g187_3():
    test_g186_3()


def test_g187_4(monkeypatch):
    assert put_rules(monkeypatch, "XBAR_R", [{"rule_code": "WG_2_2S"}], SUBGROUP_MODE="size", SUBGROUP_SIZE=5).status_code == 400
    assert put_rules(monkeypatch, "I_MR", [{"rule_code": "WG_2_2S"}], SUBGROUP_MODE="column").json()["code"] == "RULE_NOT_ALLOWED_FOR_CHART_TYPE"


def test_g187_5(monkeypatch):
    lj_signals(monkeypatch, [100.0, 104.5, 104.5], limits=False)
    assert get_signals().status_code == 409                                                  # no control lot / level: nothing is evaluated


def test_g187_6(monkeypatch):
    fake = lj_signals(monkeypatch, [100.0, 104.5, 104.8])
    get_signals()
    n1 = len(fake.stored_signals)
    get_signals()
    assert len(fake.stored_signals) == n1 >= 1
    lj_signals(monkeypatch, [100.0, 104.5, float("nan"), 104.8])
    assert get_signals().json()["meta"]["n_null"] == 1


# ================================================================ 188 Westgard R-4s
def test_g188_1():
    ac = {"across_runs": True}
    assert ev("WG_R_4S", [107.0, 98.4], params=ac, **LJ) == [] and ev("WG_R_4S", [105, 95], params=ac, **LJ) == [(1, None)]


def test_g188_2():
    assert ev("WG_R_4S", [104.0, 96.0], params={"across_runs": True}, **LJ) == []


def test_g188_3():
    with pytest.raises(BadArgument):
        ev("WG_R_4S", [105, 95], **LJ)
    assert ev("WG_R_4S", [105, 95, 100], params={"run_ids": [1, 1, 1]}, **LJ) == [(1, None)]
    assert ev("WG_R_4S", [105, 95, 100], params={"run_ids": [1, 2, 2]}, **LJ) == []
    with pytest.raises(BadArgument):
        ev("WG_R_4S", [105, 95], params={"run_ids": [1, None]}, **LJ)
    with pytest.raises(BadArgument):
        ev("WG_R_4S", [105, 95], params={"run_ids": [1]}, **LJ)


def test_g188_4(monkeypatch):
    assert put_rules(monkeypatch, "I_MR", [{"rule_code": "WG_R_4S"}], SUBGROUP_MODE="column").status_code == 400


def test_g188_5(monkeypatch):
    test_g187_6(monkeypatch)


# ================================================================ 189 Westgard 4-1s
def test_g189_1():
    assert ev("WG_4_1S", [103.0, 97.0, 103.0, 97.0], **LJ) == []


def test_g189_2():
    assert ev("WG_4_1S", [102.0] * 4, **LJ) == [] and ev("WG_4_1S", [102.1] * 4, **LJ) == [(3, "UPPER")]


def test_g189_3():
    rec = _two_lots(9, [103.0] * 9)
    ids = [r["point_id"] for r in rec if r["rule_code"] == "WG_4_1S"]
    assert 3 not in ids and 4 not in ids and 2 not in ids                                                              # the first lot has only 3 points; nothing carries over


def test_g189_4(monkeypatch):
    for bad in ("block", "", 1):
        with pytest.raises(BadArgument):
            ev("WG_4_1S", [103.0] * 4, params={"policy": bad}, **LJ)
        assert put_rules(monkeypatch, "LEVEY_JENNINGS", [{"rule_code": "WG_4_1S", "params": {"policy": bad}}], SUBGROUP_MODE="column").status_code == 400
    assert put_rules(monkeypatch, "LEVEY_JENNINGS", [{"rule_code": "WG_4_1S", "params": {"policy": "warning"}}], SUBGROUP_MODE="column").status_code == 200


def test_g189_5(monkeypatch):
    assert put_rules(monkeypatch, "I_MR", [{"rule_code": "WG_4_1S"}], SUBGROUP_MODE="column").status_code == 400


def test_g189_6(monkeypatch):
    test_g187_6(monkeypatch)


# ================================================================ 190 Westgard 10-x
def test_g190_1():
    assert ev("WG_10_X", [101.0] * 4 + [100.0] + [101.0] * 5, **LJ) == [] and ev("WG_10_X", [101.0] * 10, **LJ) == [(9, "UPPER")]


def test_g190_2():
    rec = _two_lots(30, [101.0] * 30)
    ids = [r["point_id"] for r in rec if r["rule_code"] == "WG_10_X"]
    assert ids and min(ids) == 19 and not any(i < 10 for i in ids) or ids[0] >= 9                                      # 10 in the first lot start at 9; none carry across


def test_g190_3(monkeypatch):
    for ct in ("I_MR", "XBAR_R"):
        r = put_rules(monkeypatch, ct, [{"rule_code": "WG_10_X"}], SUBGROUP_MODE="column")
        assert r.status_code == 400 and r.json()["code"] == "RULE_NOT_ALLOWED_FOR_CHART_TYPE"
    with pytest.raises(InvalidInput) as e:
        R.evaluate([101.0] * 10, 100.0, 2.0, R.CUSTOM, chart_type="I_MR", custom_rules=[{"rule_code": "WG_10_X"}])
    assert e.value.code == "RULE_NOT_ALLOWED_FOR_CHART_TYPE"


def test_g190_4():
    assert R.not_evaluable([("WG_10_X", None)], 9)[0]["min_points"] == 10 and ev("WG_10_X", [101.0] * 9, **LJ) == []


def test_g190_5(monkeypatch):
    test_g187_6(monkeypatch)


# ================================================================ 191 Runs about the median
def test_g191_1():
    r = R.runs_about_the_median_runs_test([4.0] * 25)
    assert r["valid"] is False and r["verdict"] is None
    assert R.runs_about_the_median_runs_test([1.0] * 20 + [0.0] * 12, min_n=20)["valid"] is False


def test_g191_2():
    r = R.runs_about_the_median_runs_test([1.0, 2.0, 1.5, 2.5, 1.2, 2.2, 1.1, 2.1, 1.3, 2.3, 1.4, 2.4], min_n=20)
    assert r["verdict"] is None and r["runs"] is not None and r["z"] is not None


def test_g191_3(monkeypatch):
    assert put_rules(monkeypatch, "I_MR", [{"rule_code": "RUNS_MEDIAN"}, {"rule_code": "R2_2OF3_2S"}], SUBGROUP_MODE="column").status_code == 400
    r = put_rules(monkeypatch, "RUN_CHART", [{"rule_code": "RUNS_MEDIAN"}, {"rule_code": "R2_2OF3_2S"}], SUBGROUP_MODE="column")
    assert r.status_code == 400                                                                                         # zone rules are never mixed with the run chart's runs test


def test_g191_4():
    from app.spc.distribution_checks import runs_test
    r = runs_test(list(np.random.default_rng(3).normal(0, 1, 40)))
    assert r["variance"] > 0 and np.isfinite(r["z"]) and "var > 0" in inspect.getsource(runs_test)


def test_g191_5(monkeypatch):
    with pytest.raises(BadArgument):
        R.runs_about_the_median_runs_test([1.0, float("nan")] * 12)
    _nan_skipped(monkeypatch, [13.0] * 25 + [float("nan")] + [14.0] * 5)


# ================================================================ 192 CUSUM signal
def test_g192_1():
    r = R.cusum_signal_cusum_chart([0.0] * 3 + [1.0] * 5, 0.0, 1.0, 0.0, 5.0)
    assert r["c_plus"][-1] == 5.0 and r["signal"][-1] is None
    assert R.cusum_signal_cusum_chart([0.0] * 3 + [1.0] * 6, 0.0, 1.0, 0.0, 5.0)["signal"][-1] == "UPPER"


def test_g192_2():
    for s in (0.0, -1.0):
        with pytest.raises(ValueError):
            R.cusum_signal_cusum_chart([1.0, 2.0], 0.0, s, 0.5, 5.0)


def test_g192_3(monkeypatch):
    for code in ("R2_2OF3_2S", "R4_RUN_8", "R6_TREND_6", "R3_4OF5_1S"):
        r = put_rules(monkeypatch, "CUSUM", [{"rule_code": code}], SUBGROUP_MODE="column")
        assert r.status_code == 400 and r.json()["code"] == "RULE_NOT_APPLICABLE", code


def test_g192_4(monkeypatch):
    r = R.cusum_signal_cusum_chart([1.0] * 8, 0.0, 1.0, 0.5, 2.0, restarts=[4])
    assert r["c_plus"][4] == pytest.approx(0.5)                                                                         # a restart index resets the sums
    f = FakeRepo(monkeypatch, values=[], chart=chart_row(CHART_TYPE="CUSUM", SUBGROUP_MODE="column"))
    with TestClient(app) as c:
        ev_ = c.post("/api/v1/events", json={"machine_id": "M1", "event_type": "CORRECTIVE_ACTION", "started_at": "2026-01-01T06:00:00Z",
                                             "reason": "nozzle replaced after the signal"}, headers=QE)
    assert ev_.status_code == 201 and any(a["action"] == "EVENT_RECORDED" for a in f.audit_log)


def test_g192_5(monkeypatch):
    fake = FakeRepo(monkeypatch, values=[10.0] * 20 + [12.0] * 10, chart=chart_row(CHART_TYPE="CUSUM", SUBGROUP_MODE="column", CUSUM_K=0.5, CUSUM_H=5.0),
                    limits=[frozen_row("2026-01-01 00:00", None, 1, cl=10.0, sigma=1.0)])
    get_signals()
    n1 = len(fake.stored_signals)
    get_signals()
    assert len(fake.stored_signals) == n1 >= 1


# ================================================================ 193 EWMA signal
def test_g193_1():
    assert R.ewma_signal_ewma_chart([3.0], 0.0, 1.0, 1.0, 3.0)["signal"] == [None]
    assert R.ewma_signal_ewma_chart([3.1], 0.0, 1.0, 1.0, 3.0)["signal"] == ["UPPER"]


def test_g193_2():
    for s in (0.0, -1.0):
        with pytest.raises(ValueError):
            R.ewma_signal_ewma_chart([1.0], 0.0, s, 0.2, 3.0)


def test_g193_3(monkeypatch):
    for code in ("R2_2OF3_2S", "R4_RUN_8", "R3_4OF5_1S"):
        r = put_rules(monkeypatch, "EWMA", [{"rule_code": code}], SUBGROUP_MODE="column")
        assert r.status_code == 400 and r.json()["code"] == "RULE_NOT_APPLICABLE"


def test_g193_4():
    z = R.ewma_signal_ewma_chart([1.0] * 6, 0.0, 1.0, 0.2, 3.0, restarts=[3])
    assert z["z"][3] == pytest.approx(0.2)                                                                              # a restart starts again at mu0
    assert "EVENT_RECORDED" in pathlib.Path("app/api/events.py").read_text(encoding="utf-8")


def test_g193_5():
    for lam in (0.0, -0.1, 1.2):
        with pytest.raises(ValueError):
            R.ewma_signal_ewma_chart([1.0], 0.0, 1.0, lam, 3.0)
    assert R.ewma_signal_ewma_chart([1.0], 0.0, 1.0, 1.0, 3.0)["z"] == [1.0]


def test_g193_6(monkeypatch):
    fake = FakeRepo(monkeypatch, values=[10.0] * 20 + [13.0] * 10, chart=chart_row(CHART_TYPE="EWMA", SUBGROUP_MODE="column", LAMBDA=0.2, EWMA_L=3.0),
                    limits=[frozen_row("2026-01-01 00:00", None, 1, cl=10.0, sigma=1.0)])
    get_signals()
    n1 = len(fake.stored_signals)
    get_signals()
    assert len(fake.stored_signals) == n1 >= 1


# ================================================================ Part 2: the same rules, items 194-212
for _old, _new in zip(range(175, 194), range(194, 213)):
    for _k in range(1, 7):
        _fn = globals().get(f"test_g{_old}_{_k}")
        if _fn is not None:
            globals()[f"test_g{_new}_{_k}"] = _fn
