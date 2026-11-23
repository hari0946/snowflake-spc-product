"""Unit tests for app/db/repo.py with a fake connection. No database is touched."""
import asyncio
from contextlib import contextmanager
from datetime import datetime, timedelta, timezone

import pandas as pd
import pytest

from app.db import repo


class FakeCursor:
    def __init__(self, script):
        self.log = []          # (sql, params)
        self.script = script   # callable(sql, params) -> frame | tuple | None
        self.sfqid = "q0"
        self.rowcount = 0
        self._last = None
        self._n = 0

    def execute(self, sql, params=None):
        self._n += 1
        self.sfqid = f"q{self._n}"
        self.log.append((sql, params))
        self._last = self.script(sql, params)
        return self

    def fetch_pandas_all(self):
        return self._last

    def fetchone(self):
        return self._last

    def fetchall(self):
        return self._last if isinstance(self._last, list) else []     # the acknowledgement read before a window replace

    def close(self):
        pass


class FakePool:
    def __init__(self, cur):
        self.cur = cur

    @contextmanager
    def connection(self):
        class C:
            def cursor(_):
                return self.cur
        yield C()


@pytest.fixture
def fake(monkeypatch):
    def install(script):
        cur = FakeCursor(script)
        monkeypatch.setattr(repo, "_get_pool", lambda: FakePool(cur))
        return cur
    return install


def sig(point, rule="R1", side="UP"):
    return dict(point_id=point, rule_code=rule, side=side, severity="high", pattern_point_ids=[point],
                limit_id=1, detected_at=datetime(2026, 1, 1))


def test_insert_signals_inserts_only_missing_in_one_transaction(fake):
    def script(sql, params):
        if sql.startswith("SELECT POINT_ID"):
            return pd.DataFrame({"POINT_ID": [1], "RULE_CODE": ["R1"], "SIDE": ["UP"]})
    cur = fake(script)
    res = asyncio.run(repo.insert_signals(7, [sig(1), sig(2), sig(2)]))
    sqls = [s.split()[0] for s, _ in cur.log]
    assert sqls[0] == "BEGIN" and sqls[-1] == "COMMIT" and "ROLLBACK" not in sqls
    inserts = [(s, p) for s, p in cur.log if s.startswith("INSERT")]
    assert len(inserts) == 1 and inserts[0][1]["point_id0"] == 2 and "point_id1" not in inserts[0][1]
    assert (res.inserted, res.skipped_existing, res.deleted) == (1, 1, 0)
    assert res.query_id == "q3"  # statements: BEGIN, SELECT keys, INSERT (last data statement)


def test_insert_signals_window_deletes_by_time_window_then_inserts(fake):
    cur = fake(lambda s, p: None)
    window = (3, datetime(2026, 1, 1, tzinfo=timezone.utc), datetime(2026, 1, 2))
    res = asyncio.run(repo.insert_signals(7, [sig(5), sig(6)], window=window))
    kinds = [s.split()[0] for s, _ in cur.log]
    assert kinds == ["BEGIN", "SELECT", "DELETE", "INSERT", "COMMIT"]
    sql, params = cur.log[1]
    assert "POINT_ID IN (SELECT MEASUREMENT_ID FROM V_MEASUREMENT WHERE PARAM_ID = %(param_id)s" in sql
    assert params == {"chart_id": 7, "param_id": 3, "t_from": datetime(2026, 1, 1), "t_to": datetime(2026, 1, 2)}
    assert res.inserted == 2


def test_insert_signals_window_with_no_rows_still_clears_the_window(fake):
    cur = fake(lambda s, p: None)
    res = asyncio.run(repo.insert_signals(7, [], window=(3, datetime(2026, 1, 1), datetime(2026, 1, 2))))
    assert [s.split()[0] for s, _ in cur.log] == ["BEGIN", "SELECT", "DELETE", "COMMIT"] and res.inserted == 0


def test_fetch_signals_sql(monkeypatch):
    seen = _fetch_stub(monkeypatch, pd.DataFrame())
    asyncio.run(repo.fetch_signals(7, 3, datetime(2026, 1, 1), datetime(2026, 1, 2), "R1"))
    assert "JOIN V_MEASUREMENT m ON m.MEASUREMENT_ID = s.POINT_ID" in seen["sql"]
    assert "s.RULE_CODE = %(rule_code)s" in seen["sql"] and seen["params"]["rule_code"] == "R1"
    seen = _fetch_stub(monkeypatch, pd.DataFrame())
    asyncio.run(repo.fetch_signals(7, 3, datetime(2026, 1, 1), datetime(2026, 1, 2)))
    assert "rule_code" not in seen["params"]


def test_transaction_rolls_back_on_error(fake):
    def script(sql, params):
        if sql.startswith("INSERT"):
            raise RuntimeError("boom")
    cur = fake(script)
    with pytest.raises(RuntimeError):
        asyncio.run(repo.insert_signals(7, [sig(1)], window=(3, datetime(2026, 1, 1), datetime(2026, 1, 2))))
    kinds = [s.split()[0] for s, _ in cur.log]
    assert kinds == ["BEGIN", "SELECT", "DELETE", "INSERT", "ROLLBACK"]


def test_insert_limits_returns_id_and_query_id(fake):
    def script(sql, params):
        if sql.startswith("SELECT LIMIT_ID"):
            return (42,)
    cur = fake(script)
    kw = dict(chart_id=1, cl=1.0, ucl=2.0, lcl=0.0, sigma=0.3, sigma_method="X", n_points=5,
              limit_source="B", valid_from=datetime(2026, 1, 1, tzinfo=timezone(timedelta(hours=2))),
              valid_to=None, locked_by="u", locked_at=None, constants_version=None, source_query_id="q")
    res = asyncio.run(repo.insert_limits(**kw))
    assert res.limit_id == 42 and res.query_id == "q2"  # INSERT was the 2nd statement (after BEGIN)
    assert [s.split()[0] for s, _ in cur.log] == ["BEGIN", "INSERT", "SELECT", "COMMIT"]
    assert cur.log[1][1]["valid_from"] == datetime(2025, 12, 31, 22, 0)  # aware -> naive UTC
    assert "%(chart_id)s" in cur.log[1][0]


def _fetch_stub(monkeypatch, frame):
    seen = {}

    async def fake_fetch(sql, params=None):
        seen["sql"], seen["params"] = sql, params
        return repo.FrameResult(frame, "qq")

    monkeypatch.setattr(repo, "fetch_frame", fake_fetch)
    return seen


def test_fetch_measurements_sql(monkeypatch):
    seen = _fetch_stub(monkeypatch, pd.DataFrame())
    asyncio.run(repo.fetch_measurements(3, datetime(2026, 1, 1), datetime(2026, 1, 2), machine_id="M", product_id="P", limit=9))
    sql = seen["sql"]
    assert "MEASURED_AT >= %(t_from)s" in sql and "MEASURED_AT < %(t_to)s" in sql
    assert "MACHINE_ID = %(machine_id)s" in sql and "PRODUCT_ID = %(product_id)s" in sql
    assert sql.endswith("ORDER BY MEASURED_AT, MEASUREMENT_ID LIMIT %(limit)s") and seen["params"]["limit"] == 9
    seen = _fetch_stub(monkeypatch, pd.DataFrame())
    asyncio.run(repo.fetch_measurements(3, datetime(2026, 1, 1), datetime(2026, 1, 2)))
    assert "LIMIT" not in seen["sql"] and "machine_id" not in seen["params"]


def test_fetch_events_and_limits_overlap_sql(monkeypatch):
    seen = _fetch_stub(monkeypatch, pd.DataFrame())
    asyncio.run(repo.fetch_events("M", datetime(2026, 1, 1), datetime(2026, 1, 2)))
    assert "STARTED_AT < %(t_to)s AND (ENDED_AT IS NULL OR ENDED_AT >= %(t_from)s)" in seen["sql"]
    asyncio.run(repo.fetch_limits(1, datetime(2026, 1, 1), datetime(2026, 1, 2)))
    assert "VALID_FROM < %(t_to)s AND (VALID_TO IS NULL OR VALID_TO > %(t_from)s)" in seen["sql"]


def test_fetch_parameter_dict_and_missing(monkeypatch):
    _fetch_stub(monkeypatch, pd.DataFrame([{"PARAM_ID": 1, "LSL": float("nan"), "TAG": "T"}]))
    r = asyncio.run(repo.fetch_parameter(1))
    assert r.row == {"PARAM_ID": 1, "LSL": None, "TAG": "T"} and r.query_id == "qq"
    _fetch_stub(monkeypatch, pd.DataFrame(columns=["PARAM_ID"]))
    assert asyncio.run(repo.fetch_chart(1)).row is None


def test_fetch_msa_study_missing_skips_readings(monkeypatch):
    calls = []

    async def fake_fetch(sql, params=None):
        calls.append(sql)
        return repo.FrameResult(pd.DataFrame(columns=["STUDY_ID"]), "q-study")

    monkeypatch.setattr(repo, "fetch_frame", fake_fetch)
    r = asyncio.run(repo.fetch_msa_study(1))
    assert r.study is None and len(r.readings) == 0 and r.query_id == "q-study" and len(calls) == 1


def test_only_repo_imports_snowflake_connector():
    import pathlib
    root = pathlib.Path(__file__).resolve().parents[1]
    offenders = [str(p.relative_to(root)) for p in root.rglob("*.py")
                 if ".venv" not in p.parts and p.name != "repo.py" and "tests" not in p.parts
                 and "snowflake.connector" in p.read_text() and "import" in p.read_text()
                 and any(l.strip().startswith(("import snowflake", "from snowflake")) for l in p.read_text().splitlines())]
    assert offenders == []


def test_window_replace_keeps_acknowledgements(fake):
    at = datetime(2026, 1, 1, 12)
    cur = fake(lambda s, p: [(5, "R1", "UP", "alice", at, "checked", "acknowledged", None, None, None, None, None)] if s.startswith("SELECT POINT_ID, RULE_CODE, SIDE, ACKNOWLEDGED_BY") else None)
    asyncio.run(repo.insert_signals(7, [sig(5), sig(6)], window=(3, datetime(2026, 1, 1), datetime(2026, 1, 2))))
    kinds = [s.split()[0] for s, _ in cur.log]
    assert kinds == ["BEGIN", "SELECT", "DELETE", "INSERT", "UPDATE", "COMMIT"]
    sql, params = cur.log[4]
    assert "ACKNOWLEDGED_BY" in sql and params["pid"] == 5 and params["by"] == "alice" and params["note"] == "checked" and params["code"] == "R1"


def test_insert_limits_stores_the_baseline_window(fake):
    cur = fake(lambda s, p: (11,) if s.startswith("SELECT LIMIT_ID") else None)
    res = asyncio.run(repo.insert_limits(chart_id=7, cl=1.0, ucl=2.0, lcl=0.0, sigma=0.3, sigma_method="mr", n_points=10, limit_source="BASELINE", valid_from=datetime(2026, 1, 1, 1),
                                         valid_to=None, locked_by="alice", locked_at=datetime(2026, 1, 1, 2), constants_version="v", source_query_id="q",
                                         baseline_from=datetime(2026, 1, 1), baseline_to=datetime(2026, 1, 1, 1)))
    sql, params = cur.log[1]
    assert "BASELINE_FROM, BASELINE_TO" in sql and params["baseline_from"] == datetime(2026, 1, 1) and params["baseline_to"] == datetime(2026, 1, 1, 1) and res.limit_id == 11


def test_insert_audit_appends_one_row(fake):
    cur = fake(lambda s, p: None)
    repo._insert_audit(dict(event_at=datetime(2026, 1, 1), actor="alice", role="quality_engineer", action="LIMITS_FREEZE", entity_type="CHART", entity_id="10",
                            details='{"a": 1}', query_id="q9"))        # (repo.insert_audit itself is stubbed for every test by conftest)
    sql, params = cur.log[1]
    assert sql.startswith("INSERT INTO AUDIT_LOG") and "PARSE_JSON(%(details)s)" in sql and params["actor"] == "alice" and params["query_id"] == "q9"



def test_window_replace_keeps_when_a_signal_was_first_detected(fake):
    first = datetime(2026, 1, 1, 9)
    cur = fake(lambda s, p: [(5, "R1", "UP", None, None, None, None, None, None, None, None, None, first)] if s.startswith("SELECT POINT_ID, RULE_CODE, SIDE, ACKNOWLEDGED_BY") else None)
    asyncio.run(repo.insert_signals(7, [{**sig(5), "detected_at": datetime(2026, 1, 2)}], window=(3, datetime(2026, 1, 1), datetime(2026, 1, 3))))
    insert = [(s, p) for s, p in cur.log if s.startswith("INSERT")][0][1]
    assert insert["detected_at0"] == first and not [1 for s, _ in cur.log if s.startswith("UPDATE")]
