import pandas as pd
from datetime import timezone

import pytest
from fastapi.testclient import TestClient

from app.db import repo
from app.main import app
from tests.fakes import FakeRepo, chart_row
from tests.fixtures import SAMPLE_A

URL = "/api/v1/measurements/1003/exclusion"
HEADERS = {"X-User": "alice", "X-Role": "quality_engineer"}
BODY = {"is_excluded": True, "code": "BAD_BATCH", "reason": "bad batch 17"}


def patch(monkeypatch, body=BODY, headers=HEADERS, url=URL):
    fake = FakeRepo(monkeypatch, values=SAMPLE_A)
    with TestClient(app) as c:
        return c.patch(url, json=body, headers=headers), fake


def test_exclude_records_reason_user_and_time(monkeypatch):
    r, fake = patch(monkeypatch)
    assert r.status_code == 200, r.text
    d, m = r.json()["data"], r.json()["meta"]
    assert {"measurement_id", "is_excluded", "reason", "excluded_by", "excluded_at", "code", "event_id", "signals_withdrawn"} <= set(d)
    assert (d["measurement_id"], d["is_excluded"], d["reason"], d["excluded_by"]) == (1003, True, "bad batch 17", "alice")
    assert d["excluded_at"].endswith("Z") and m["query_id"] == "q-set-excl"
    kind, mid, reason, by, at = fake.exclusion_calls[0]
    assert (kind, mid, reason, by) == ("set", 1003, "bad batch 17", "alice") and at.tzinfo == timezone.utc


def test_restore_removes_the_exclusion(monkeypatch):
    r, fake = patch(monkeypatch, {"is_excluded": False, "reason": "excluded by mistake"})
    d = r.json()["data"]
    assert r.status_code == 200 and d["is_excluded"] is False and d["excluded_by"] is None and d["excluded_at"] is None
    assert d["reason"] == "excluded by mistake" and fake.exclusion_calls == [("clear", 1003)]


def test_reason_and_code_are_required(monkeypatch):
    for body in ({"is_excluded": True, "code": "BAD_BATCH"}, {"is_excluded": True, "code": "BAD_BATCH", "reason": "too short"}, {"is_excluded": True, "code": "BAD_BATCH", "reason": "  ab  "},
                 {"is_excluded": True, "reason": "a long enough reason"}, {"is_excluded": True, "code": "", "reason": "a long enough reason"}, {"is_excluded": False}):
        r, fake = patch(monkeypatch, body)
        assert r.status_code == 400 and r.json()["code"] == "REASON_REQUIRED", body
        assert fake.exclusion_calls == []
    assert patch(monkeypatch, {"reason": "valid reason"})[0].status_code == 400
    assert patch(monkeypatch, {"is_excluded": True, "code": "BAD_BATCH", "reason": "abcdefghij"})[0].status_code == 200
    assert patch(monkeypatch, {"is_excluded": True, "code": "BAD_BATCH", "reason": "  abcdefghij  "})[0].json()["data"]["reason"] == "abcdefghij"



@pytest.mark.parametrize("headers", [{}, {"X-User": "alice"}, {"X-Role": "quality_engineer"}, {"X-User": " ", "X-Role": "quality_engineer"},
                                     {"X-User": "alice", "X-Role": ""}])
def test_missing_headers_are_401(monkeypatch, headers):
    r, fake = patch(monkeypatch, headers=headers)
    assert r.status_code == 401 and r.json()["code"] == "UNAUTHENTICATED" and fake.exclusion_calls == []


@pytest.mark.parametrize("role", ["operator", "admin", "Quality_Engineer", "quality engineer"])
def test_other_roles_are_403(monkeypatch, role):
    r, fake = patch(monkeypatch, headers={"X-User": "bob", "X-Role": role})
    assert r.status_code == 403 and r.json()["code"] == "FORBIDDEN" and "quality_engineer" in r.json()["detail"]
    assert fake.exclusion_calls == []


def test_unknown_measurement_is_404(monkeypatch):
    r, fake = patch(monkeypatch, url="/api/v1/measurements/999/exclusion")
    assert r.status_code == 404 and r.json()["code"] == "MEASUREMENT_NOT_FOUND" and fake.exclusion_calls == []


def test_measurement_id_may_be_a_large_negative_number(monkeypatch):
    r, _ = patch(monkeypatch, url="/api/v1/measurements/-5353125777616663853/exclusion")
    assert r.status_code == 404                     # a valid 64-bit id (HASH values are signed), just not a known one here
    assert patch(monkeypatch, url="/api/v1/measurements/abc/exclusion")[0].status_code == 400


def test_the_header_check_comes_before_any_database_work(monkeypatch):
    r, fake = patch(monkeypatch, headers={"X-User": "alice", "X-Role": "operator"}, url="/api/v1/measurements/999/exclusion")
    assert r.status_code == 403                     # not 404: an unauthorised caller learns nothing about the data


# ---- repository SQL (fake cursor) ----

class Cur:
    def __init__(self):
        self.log, self.n, self.rowcount = [], 0, 1

    def execute(self, sql, params=None):
        self.n += 1
        self.sfqid = f"q{self.n}"
        self.log.append((sql, params))

    def close(self):
        pass


def test_set_exclusion_replaces_the_row_in_one_transaction(monkeypatch):
    import asyncio
    from contextlib import contextmanager
    from datetime import datetime
    cur = Cur()

    class P:
        @contextmanager
        def connection(self):
            class C:
                def cursor(_):
                    return cur
            yield C()

    monkeypatch.setattr(repo, "_get_pool", lambda: P())
    res = asyncio.run(repo.set_exclusion(-7, "bad batch 17", "alice", datetime(2026, 1, 1, tzinfo=timezone.utc)))
    kinds = [s.split()[0] for s, _ in cur.log]
    assert kinds == ["BEGIN", "DELETE", "INSERT", "COMMIT"] and res.query_id == "q3"
    assert cur.log[2][1] == {"id": -7, "reason": "bad batch 17", "by": "alice", "at": datetime(2026, 1, 1)}      # naive UTC
    assert "CTRL_EXCLUSION" in cur.log[1][0] and "%(id)s" in cur.log[1][0]


# ---- SPC logic sheet item 20: treat outliers carefully -------------------------------------------------------------------------------

def _guarded(monkeypatch, values):
    fake = FakeRepo(monkeypatch, values=values, chart=chart_row(BASELINE_FROM=pd.Timestamp("2025-01-01"), BASELINE_TO=pd.Timestamp("2030-01-01")))
    monkeypatch.setenv("APP_CONFIG", '{"GOOD_QUALITY_CODES": [192], "EXCLUSION_GUARDS": true}')
    return fake


def test_exclusion_records_code_withdraws_signals_and_lists(monkeypatch):
    fake = _guarded(monkeypatch, [*SAMPLE_A, 30.0])
    with TestClient(app) as c:
        r = c.patch("/api/v1/measurements/1010/exclusion", json={"is_excluded": True, "code": "BAD_BATCH", "reason": "bad batch 17 scrapped"}, headers=HEADERS)
        assert r.status_code == 200, r.text
        d = r.json()["data"]
        assert d["code"] == "BAD_BATCH" and d["audit"]["action"] == "EXCLUSION_SET" and fake.exclusion_meta[1010]["code"] == "BAD_BATCH"
        ls = c.get("/api/v1/parameters/1/exclusions")
        assert ls.status_code == 200
        assert [(x["measurement_id"], x["code"], x["value"]) for x in ls.json()["data"]] == [("1010", "BAD_BATCH", 30.0)]


def test_exclusion_over_ten_percent_of_baseline_is_409(monkeypatch):
    fake = _guarded(monkeypatch, [*SAMPLE_A, 30.0])        # 11 baseline points: one is 9 %, two are 18 %
    body = {"is_excluded": True, "code": "BAD_BATCH", "reason": "bad batch 17 scrapped"}
    with TestClient(app) as c:
        assert c.patch("/api/v1/measurements/1010/exclusion", json=body, headers=HEADERS).status_code == 200
        r = c.patch("/api/v1/measurements/1011/exclusion", json=body, headers=HEADERS) if False else c.patch("/api/v1/measurements/1003/exclusion", json=body, headers=HEADERS)
        assert r.status_code == 409 and r.json()["code"] == "EXCLUSION_LIMIT_EXCEEDED"
        assert len(fake.exclusion_reasons) == 1
