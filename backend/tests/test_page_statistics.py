"""The combined route of the Statistics page: every result must be what its existing route answers, identical reads must be made once per request and never
carried to the next one, and nothing may be saved. Real repo SQL on an in-memory SQLite database (frozen limits, stored signals): this does not verify Snowflake."""
import asyncio
import collections
import json
import pathlib

import pytest

from app.db import repo
from app.services import page_statistics as svc
from tests.test_stability_read_only import FROM, TO, T0, plant      # noqa: F401  (plant is a fixture)

PAGE_RESULTS = json.loads((pathlib.Path(__file__).resolve().parents[2] / "frontend" / "src" / "test" / "page-results.json").read_text(encoding="utf-8"))
SELECTION = {"from": FROM, "to": TO, "machine_id": "M1", "product_id": "P1"}


def _combined(client, group, param=1001, size=5, headers=None, **extra):
    r = client.get(f"/api/v1/parameters/{param}/page-statistics", params={**SELECTION, "subgroup_size": size, "group": group, **extra}, headers=headers)
    assert r.status_code == 200, r.text
    assert r.json()["data"]["group"] == group
    return r.json()["data"]["results"]


def _comparable(body):
    """Everything except the time of calculation and the id of the last query, which differ between any two requests."""
    if "meta" in body:
        body = {**body, "meta": {k: v for k, v in body["meta"].items() if k not in ("computed_at", "query_id")}}
    return body


def test_the_result_list_is_the_one_the_page_expects():
    selection = {"param_id": "{param}", "from": "{from}", "to": "{to}", "machine_id": "{machine}", "product_id": "{product}", "size": "{size}",
                 "confidence": 0.95, "coverage": 0.99}
    built = {k: v for g in svc.GROUPS for k, v in svc.requests_of(g, selection).items()}
    listed = {r["key"]: (r["method"], r["path"], {a: float(b) if a in ("confidence", "coverage") else str(b) for a, b in r["query"].items()}) for r in PAGE_RESULTS}
    built = {k: (m, p, {a: float(b) if a in ("confidence", "coverage") else b for a, b in q.items()}) for k, (m, p, q) in built.items()}
    assert len(built) == 39 and built == listed


@pytest.mark.parametrize("param, size, window", [(1001, 5, (FROM, TO)), (1001, 4, ("2026-01-01T00:10:00Z", "2026-01-01T01:40:00Z")), (2000, 5, (FROM, TO)),
                                                 (1001, 5, ("2026-01-01T00:00:00Z", "2026-01-01T00:03:00Z")), (999, 5, (FROM, TO))])
def test_every_result_is_what_its_own_route_answers(plant, param, size, window):
    db, client, _ = plant
    selection = {"param_id": param, "from": window[0], "to": window[1], "machine_id": "M1", "product_id": "P1", "size": size, "confidence": 0.95, "coverage": 0.99}
    combined = {}
    for group in svc.GROUPS:
        combined.update(_combined(client, group, param, size, **{"from": window[0], "to": window[1]}))
    statuses = collections.Counter()
    for group in svc.GROUPS:
        for key, (method, path, query) in svc.requests_of(group, selection).items():
            alone = client.request(method, path, params=query)
            statuses[alone.status_code] += 1
            assert combined[key]["status"] == alone.status_code, (key, combined[key], alone.text)
            assert _comparable(combined[key]["body"]) == _comparable(alone.json()), key
    assert sum(statuses.values()) == 39 and statuses[200] >= 1                    # (parameter 999 does not exist: only the constants table answers)


@pytest.mark.parametrize("group", ["quick", "slow"])
def test_identical_reads_are_made_once_per_request_and_nothing_is_saved(plant, group):
    db, client, _ = plant
    before = db.snapshot()
    db.calls.clear()
    results = _combined(client, group)
    first = collections.Counter(db.calls)
    assert [c for c, n in first.items() if n > 1] == [], "the same read was made twice in one request"
    assert all(sql.upper().startswith("SELECT ") for sql, _ in first) and db.snapshot() == before
    separately = 0
    for method, path, query in svc.requests_of(group, {"param_id": 1001, **SELECTION, "size": 5, "confidence": 0.95, "coverage": 0.99}).values():
        db.calls.clear()
        client.request(method, path, params=query)
        separately += len(db.calls)
    assert sum(first.values()) < separately / 2, (sum(first.values()), separately)
    assert len(results) == len(svc.GROUPS[group])


def test_nothing_is_reused_by_a_later_request(plant):
    db, client, _ = plant
    db.calls.clear()
    first = _combined(client, "quick")
    n = len(db.calls)
    db.insert("CTRL_EXCLUSION", MEASUREMENT_ID=100020, REASON="bad reading for this test", EXCLUDED_BY="t", EXCLUDED_AT=T0)         # someone excludes a reading ...
    db.calls.clear()
    second = _combined(client, "quick")
    assert len(db.calls) == n                                                       # ... the next request reads everything again ...
    a, b = first["mean"]["body"], second["mean"]["body"]
    assert b["meta"]["n_excluded"] == a["meta"]["n_excluded"] + 1 and b["data"]["mean"] < a["data"]["mean"]                      # ... and sees it
    assert repo._shared_reads.get() is None


def test_one_failing_result_does_not_fail_the_others(plant, monkeypatch):
    db, client, _ = plant
    from app.spc import basic_stats

    def broken(*a, **k):
        raise RuntimeError("calculation failure made by this test")

    monkeypatch.setattr(basic_stats, "median", broken)
    results = _combined(client, "quick")
    assert results["median"] == {"status": 500, "body": {"code": "INTERNAL_ERROR", "detail": "Internal server error"}}
    assert results["mean"]["status"] == 200 and sum(r["status"] == 500 for r in results.values()) == 1


def test_a_failed_read_is_not_shared_as_a_success_or_kept(monkeypatch):
    calls = []

    def flaky(sql, params):
        calls.append(sql)
        if len(calls) == 1:
            raise RuntimeError("first read fails")
        import pandas as pd
        return repo.FrameResult(pd.DataFrame({"A": [1]}), "q")

    monkeypatch.setattr(repo, "_fetch_frame", flaky)

    async def run():
        with repo.shared_reads():
            first = await asyncio.gather(repo.fetch_frame("SELECT 1"), repo.fetch_frame("SELECT 1"), return_exceptions=True)
            again = await repo.fetch_frame("SELECT 1")
            again.frame.loc[0, "A"] = 99                                            # a reader changing its copy ...
            other = await repo.fetch_frame("SELECT 1")
        return first, other

    first, other = asyncio.run(run())
    assert all(isinstance(x, RuntimeError) for x in first) and other.frame["A"].tolist() == [1] and len(calls) == 2           # ... does not change the others'


def test_two_requests_at_the_same_time_do_not_share(monkeypatch):
    calls = []

    def read(sql, params):
        calls.append(sql)
        import pandas as pd
        return repo.FrameResult(pd.DataFrame({"A": [len(calls)]}), "q")

    monkeypatch.setattr(repo, "_fetch_frame", read)

    async def one_request():
        with repo.shared_reads():
            await repo.fetch_frame("SELECT 1")
            await asyncio.sleep(0.01)
            await repo.fetch_frame("SELECT 1")

    async def run():
        await asyncio.gather(one_request(), one_request())

    asyncio.run(run())
    assert len(calls) == 2


def test_the_caller_cannot_add_min_n_a_path_or_role_headers(plant):
    db, client, _ = plant
    plain = _combined(client, "slow")
    before = db.snapshot()
    tried = _combined(client, "slow", headers={"X-User": "mia", "X-Role": "quality_manager"}, min_n=2, override_reason="trying to reach the override",
                      path="/api/v1/charts/1/signals")
    assert db.snapshot() == before and db.rows("AUDIT_LOG") == []
    assert {k: _comparable(v["body"]) for k, v in tried.items()} == {k: _comparable(v["body"]) for k, v in plain.items()}


@pytest.mark.parametrize("bad", [{"group": "all"}, {"group": "quick", "subgroup_size": 1}, {"group": "quick", "product_id": ""}, {"group": "quick", "confidence": 2}])
def test_bad_input_is_refused(plant, bad):
    db, client, _ = plant
    r = client.get("/api/v1/parameters/1001/page-statistics", params={**SELECTION, "subgroup_size": 5, **bad})
    assert r.status_code == 400 and r.json()["code"] == "INVALID_INPUT"
