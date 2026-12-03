"""GET /api/v1/parameters. The data layer is replaced by an in-memory frame (and the SQL text is only inspected): nothing here runs against Snowflake."""
import asyncio

import pandas as pd
import pytest
from fastapi.testclient import TestClient

from app.db import repo
from app.main import app

COLS = ["PARAM_ID", "MACHINE_ID", "TAG", "UOM", "PRODUCT_ID", "FIRST_AT", "LAST_AT", "N_READINGS"]
T = pd.Timestamp


def _catalog(monkeypatch, rows):
    async def catalog():
        return repo.FrameResult(pd.DataFrame(rows, columns=COLS), "q-catalog")
    monkeypatch.setattr(repo, "fetch_parameter_catalog", catalog)


def _get(**kw):
    with TestClient(app) as c:
        return c.get("/api/v1/parameters", **kw)


def test_groups_the_products_of_each_parameter(monkeypatch):
    _catalog(monkeypatch, [
        [1, "M1", "SAMPLE_A", "mm", "P1", T("2026-01-01 08:00"), T("2026-01-01 08:09"), 10],
        [1201, "M1", "STREAMS", None, "A", T("2026-01-01 08:00"), T("2026-01-01 08:22"), 12],
        [1201, "M1", "STREAMS", None, "B", T("2026-01-01 08:10"), T("2026-01-01 08:21"), 11],
    ])
    r = _get()
    assert r.status_code == 200
    body = r.json()
    assert body["meta"]["query_id"] == "q-catalog"
    assert [p["param_id"] for p in body["data"]] == [1, 1201]
    assert body["data"][0] == {"param_id": 1, "machine_id": "M1", "tag": "SAMPLE_A", "uom": "mm",
                               "products": [{"product_id": "P1", "first_at": "2026-01-01T08:00:00.000000Z", "last_at": "2026-01-01T08:09:00.000000Z", "n_readings": 10}]}
    assert [q["product_id"] for q in body["data"][1]["products"]] == ["A", "B"]


def test_parameter_without_readings_has_no_products(monkeypatch):
    _catalog(monkeypatch, [[7, None, None, None, None, pd.NaT, pd.NaT, float("nan")]])
    assert _get().json()["data"] == [{"param_id": 7, "machine_id": None, "tag": None, "uom": None, "products": []}]


def test_readings_without_a_product_are_listed_with_a_null_product(monkeypatch):
    _catalog(monkeypatch, [[3, "M2", "T", None, None, T("2026-01-01"), T("2026-01-01"), 1]])
    assert _get().json()["data"][0]["products"][0]["product_id"] is None


def test_no_parameters_is_an_empty_list(monkeypatch):
    _catalog(monkeypatch, [])
    r = _get()
    assert r.status_code == 200 and r.json()["data"] == []


def test_needs_no_login_headers_like_the_other_get_routes(monkeypatch):
    _catalog(monkeypatch, [])
    assert _get().status_code == 200
    assert _get(headers={"X-User": "someone", "X-Role": "operator"}).status_code == 200


def test_only_get_is_offered(monkeypatch):
    _catalog(monkeypatch, [])
    with TestClient(app) as c:
        for method in ("post", "put", "patch", "delete"):
            assert getattr(c, method)("/api/v1/parameters").status_code == 405


def test_a_database_failure_is_a_clean_500_without_details(monkeypatch):
    async def boom():
        raise RuntimeError("secret account name in a driver message")
    monkeypatch.setattr(repo, "fetch_parameter_catalog", boom)
    with TestClient(app, raise_server_exceptions=False) as c:
        r = c.get("/api/v1/parameters")
    assert r.status_code == 500 and r.json()["code"] == "INTERNAL_ERROR" and "secret" not in r.text


def test_the_query_is_one_read_only_select(monkeypatch):
    seen = []

    async def fetch_frame(sql, params):
        seen.append(sql)
        return repo.FrameResult(pd.DataFrame(columns=COLS), "q")
    monkeypatch.setattr(repo, "fetch_frame", fetch_frame)
    asyncio.run(repo.fetch_parameter_catalog())
    assert len(seen) == 1 and seen[0].lstrip().startswith("SELECT") and ";" not in seen[0]
    for word in ("INSERT", "UPDATE", "DELETE", "MERGE", "CREATE", "ALTER", "DROP", "TRUNCATE", "GRANT", "IS_CONTROL_MATERIAL", "LOT_ID"):
        assert word not in seen[0].upper()
