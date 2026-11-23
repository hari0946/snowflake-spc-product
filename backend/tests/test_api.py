import os

os.environ.setdefault("SNOWFLAKE_ACCOUNT", "x")
os.environ.setdefault("SNOWFLAKE_USER", "x")
os.environ.setdefault("SNOWFLAKE_PASSWORD", "x")
os.environ.setdefault("SNOWFLAKE_WAREHOUSE", "x")

import pandas as pd
import pytest
from fastapi.testclient import TestClient

from app.db import repo
from app.main import app


def test_health():
    with TestClient(app) as c:
        assert c.get("/health").json() == {"status": "ok"}


def test_ingest_envelope_and_params(monkeypatch):
    seen = {}

    async def fake(sql, rows):
        seen["sql"], seen["rows"] = sql, list(rows)
        return repo.ExecResult(len(seen["rows"]), "qid-1")

    monkeypatch.setattr(repo, "execute_many", fake)
    body = {"readings": [{"sensor_id": "s1", "measured_at": "2026-01-01T00:00:00Z", "value": 1.5}]}
    with TestClient(app) as c:
        r = c.post("/api/v1/readings", json=body)
    assert r.status_code == 201
    j = r.json()
    assert j["data"] == {"ingested": 1}
    assert set(j["meta"]) == {"n_used", "n_excluded", "n_null", "constants_version", "computed_at", "query_id"}
    assert j["meta"]["query_id"] == "qid-1" and j["meta"]["computed_at"].endswith("Z")
    assert seen["rows"][0]["measured_at"].isoformat() == "2026-01-01T00:00:00"
    assert "%(sensor_id)s" in seen["sql"] and seen["rows"][0]["sensor_id"] == "s1"


def test_list_envelope(monkeypatch):
    df = pd.DataFrame([{
        "READING_ID": 1, "SENSOR_ID": "s1", "MEASURED_AT": pd.Timestamp("2026-01-01"),
        "VALUE": 2.0, "SUBGROUP_ID": None, "INGESTED_AT": pd.Timestamp("2026-01-02"),
    }])

    async def fake(sensor_id, limit):
        return repo.FrameResult(df, "qid-2")

    monkeypatch.setattr(repo, "select_readings", fake)
    with TestClient(app) as c:
        r = c.get("/api/v1/readings", params={"sensor_id": "s1"}).json()
    assert r["meta"]["query_id"] == "qid-2"
    assert r["data"][0]["subgroup_id"] is None and r["data"][0]["value"] == 2.0
    assert r["data"][0]["measured_at"] == "2026-01-01T00:00:00.000000Z"


def test_ingest_rejects_empty():
    with TestClient(app) as c:
        r = c.post("/api/v1/readings", json={"readings": []})
    assert r.status_code == 400 and r.json()["code"] == "INVALID_INPUT" and isinstance(r.json()["detail"], str)


def test_spcs_connect_rereads_token_each_time(monkeypatch, tmp_path):
    tok = tmp_path / "token"
    monkeypatch.setattr(repo, "TOKEN_PATH", str(tok))
    for k, v in {"SNOWFLAKE_HOST": "h", "SNOWFLAKE_ACCOUNT": "a", "SNOWFLAKE_DATABASE": "D",
                 "SNOWFLAKE_SCHEMA": "S", "APP_CONFIG": '{"warehouse": "WH"}'}.items():
        monkeypatch.setenv(k, v)
    calls = []
    monkeypatch.setattr(repo.snowflake.connector, "connect", lambda **kw: calls.append(kw))
    tok.write_text("t1")
    repo.get_connection()
    tok.write_text("t2")
    repo.get_connection()
    assert [c["token"] for c in calls] == ["t1", "t2"]
    assert calls[0] == {"host": "h", "account": "a", "authenticator": "oauth", "token": "t1",
                        "warehouse": "WH", "database": "D", "schema": "S"}


def test_heavy_pool():
    import asyncio
    from app import executor

    async def go():
        executor.start_pool(1)
        try:
            return await executor.run_heavy(pow, 2, 2)
        finally:
            executor.shutdown_pool()

    assert asyncio.run(go()) == 4


def test_offset_input_converted_to_utc(monkeypatch):
    seen = {}

    async def fake(sql, rows):
        seen["rows"] = list(rows)
        return repo.ExecResult(1, "q")

    monkeypatch.setattr(repo, "execute_many", fake)
    body = {"readings": [{"sensor_id": "s", "measured_at": "2026-01-01T05:30:00+05:30", "value": 1}]}
    with TestClient(app) as c:
        assert c.post("/api/v1/readings", json=body).status_code == 201
    assert seen["rows"][0]["measured_at"].isoformat() == "2026-01-01T00:00:00"


def test_unknown_route_uses_error_shape():
    with TestClient(app) as c:
        r = c.get("/api/v1/nope")
    assert r.status_code == 404 and r.json() == {"code": "NOT_FOUND", "detail": "Not Found"}


def test_unhandled_error_is_500_flat():
    from fastapi import FastAPI
    from app.errors import register_error_handlers

    a = FastAPI()
    register_error_handlers(a)

    @a.get("/boom")
    async def boom():
        raise RuntimeError("secret")

    r = TestClient(a, raise_server_exceptions=False).get("/boom")
    assert r.status_code == 500 and r.json() == {"code": "INTERNAL_ERROR", "detail": "Internal server error"}


def test_warehouse_resolution(monkeypatch, tmp_path):
    # SPCS: APP_CONFIG.warehouse is required
    monkeypatch.setattr(repo, "TOKEN_PATH", str(tmp_path / "token"))
    (tmp_path / "token").write_text("t")
    monkeypatch.setenv("APP_CONFIG", '{"MAX_ROWS": 5}')
    with pytest.raises(KeyError):
        repo._warehouse()
    monkeypatch.setenv("APP_CONFIG", '{"warehouse": "WH_APP"}')
    assert repo._warehouse() == "WH_APP"
    # local: APP_CONFIG without a warehouse falls back to SNOWFLAKE_WAREHOUSE
    monkeypatch.setattr(repo, "TOKEN_PATH", str(tmp_path / "missing"))
    monkeypatch.setenv("APP_CONFIG", '{"GOOD_QUALITY_CODES": [192]}')
    assert repo._warehouse() == os.environ["SNOWFLAKE_WAREHOUSE"]
    monkeypatch.setenv("APP_CONFIG", '{"warehouse": "WH_X"}')
    assert repo._warehouse() == "WH_X"
