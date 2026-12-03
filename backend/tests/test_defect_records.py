"""The defect file: inspections, events and defect classes with counts in ONE csv, saved in ONE transaction. Fake cursor / fake repo: this does not verify Snowflake."""
import asyncio

import pytest
from fastapi.testclient import TestClient

from app.db import repo
from app.errors import PreconditionFailed
from app.main import app
from app.services.csv_defect_records import DefectRecordsCsvError, parse_defect_records_csv
from tests.fakes import FakeRepo
from tests.test_csv_events_defects import Cur, cursor, kinds      # noqa: F401  (cursor is a fixture)

HEAD = "RECORD_TYPE,MACHINE_ID,TAG,TS,SAMPLE_SIZE,DEFECTIVES,DEFECTS,OPPORTUNITIES,EVENT_TYPE,STARTED_AT,ENDED_AT,NOTE,DEFECT_CLASS,DEFECT_COUNT,WEIGHT\n"
FILE = (HEAD
        + "INSPECTION,M1,CHECK,2026-01-01 08:00:00,50,3,3,,,,,,,,\n"
        + "INSPECTION,M1,CHECK,2026-01-01 09:00:00,50,1,1,,,,,,,,\n"
        + "EVENT,M1,,,,,,,BREAKDOWN,2026-01-01 08:30:00,2026-01-01 08:40:00,motor,,,\n"
        + "DEFECT,M1,CHECK,2026-01-01 08:00:00,,,,,,,,,SCRATCH,3,1\n"
        + "DEFECT,M1,CHECK,2026-01-01 09:00:00,,,,,,,,,SCRATCH,1,1\n")


def test_the_three_kinds_are_told_apart_and_parsed():
    parts = parse_defect_records_csv(FILE.encode())
    assert len(parts["inspections"]) == 2 and len(parts["events"]) == 1 and len(parts["defects"]) == 2
    assert parts["inspections"]["SAMPLE_SIZE"].tolist() == [50.0, 50.0] and parts["events"]["EVENT_TYPE"].iloc[0] == "BREAKDOWN"
    assert parts["defects"]["DEFECT_CLASS"].tolist() == ["SCRATCH", "SCRATCH"]


def test_a_file_with_only_one_kind_is_fine():
    parts = parse_defect_records_csv((HEAD + "EVENT,M1,,,,,,,BREAKDOWN,2026-01-01 08:30:00,,,,,\n").encode())
    assert parts["inspections"] is None and parts["defects"] is None and len(parts["events"]) == 1


@pytest.mark.parametrize("text, fragment", [
    ("MACHINE_ID,TAG\nM1,A\n", "missing column RECORD_TYPE"),
    (HEAD + "THING,M1,,,,,,,,,,,,,\n", "RECORD_TYPE must be INSPECTION, EVENT or DEFECT on row(s) [2]"),
    (HEAD + "INSPECTION,M1,CHECK,2026-01-01,50,3,3,,,,,,,,\n" + "INSPECTION,M1,CHECK,2026-01-02,50,99,3,,,,,,,,\n", "DEFECTIVES is larger than SAMPLE_SIZE on row(s) [3]"),
    (HEAD + "EVENT,M1,,,,,,,BREAKDOWN,never,,,,,\n", "STARTED_AT cannot be parsed on row(s) [2]"),
    (HEAD + "DEFECT,M1,CHECK,2026-01-01,,,,,,,,,SCRATCH,-1,1\n", "DEFECT_COUNT must be a whole number of 0 or more on row(s) [2]"),
    (HEAD, "no data rows"),
])
def test_bad_rows_are_refused_with_the_row_numbers_of_the_whole_file(text, fragment):
    with pytest.raises(DefectRecordsCsvError if "RECORD_TYPE" in fragment or "no data" in fragment else Exception) as e:
        parse_defect_records_csv(text.encode())
    assert fragment in str(e.value.detail)


def test_the_route_saves_through_the_repo_once(monkeypatch):
    fake = FakeRepo(monkeypatch)
    with TestClient(app) as c:
        r = c.post("/api/v1/defect-records/csv", files={"file": ("d.csv", FILE.encode(), "text/csv")})
        bad = c.post("/api/v1/defect-records/csv", files={"file": ("d.csv", (HEAD + "THING,M1,,,,,,,,,,,,,\n").encode(), "text/csv")})
    assert r.status_code == 201 and r.json()["data"]["rows_loaded"] == 5, r.text
    assert len(fake.record_uploads) == 1 and bad.status_code == 400


class FullCur(Cur):
    def execute(self, sql, params=None):
        out = super().execute(sql, params)
        s = sql.strip()
        if s.startswith("SELECT COUNT(*) FROM INSPECTIONS"):
            self._r = (0,)
        elif s.startswith("SELECT COUNT(*) FROM DIM_PARAMETER WHERE MACHINE_ID"):
            self._r = (1,)
        return out


@pytest.fixture
def full(monkeypatch):
    from contextlib import contextmanager
    cur = FullCur()

    class P:
        @contextmanager
        def connection(self):
            class C:
                def cursor(_):
                    return cur
            yield C()
    monkeypatch.setattr(repo, "_get_pool", lambda: P())
    return cur


def test_everything_is_saved_in_one_transaction_in_a_safe_order(full):
    parts = parse_defect_records_csv(FILE.encode())
    res = asyncio.run(repo.upload_defect_records(parts["inspections"], parts["events"], parts["defects"]))
    order = [s.split(" (")[0].split(" WHERE")[0] for s, _ in full.log if s.startswith("INSERT")]
    assert order.index("INSERT INTO INSPECTIONS") < order.index("INSERT INTO FACT_EVENT") < order.index("INSERT INTO DIM_DEFECT_CLASS") < order.index("INSERT INTO INSPECTION_DEFECT_COUNT")
    assert kinds(full)[0] == "BEGIN" and kinds(full)[-1] == "COMMIT" and kinds(full).count("BEGIN") == 1 and "ROLLBACK" not in kinds(full)
    assert "DELETE" not in kinds(full) and "UPDATE" not in kinds(full) and res.rows_loaded == 5


def test_a_refusal_in_the_last_part_saves_nothing_of_the_first_parts(monkeypatch):
    from contextlib import contextmanager
    cur = FullCur(inserted=0)                      # the defect counts find no inspection

    class P:
        @contextmanager
        def connection(self):
            class C:
                def cursor(_):
                    return cur
            yield C()
    monkeypatch.setattr(repo, "_get_pool", lambda: P())
    parts = parse_defect_records_csv(FILE.encode())
    with pytest.raises(PreconditionFailed) as e:
        asyncio.run(repo.upload_defect_records(parts["inspections"], parts["events"], parts["defects"]))
    assert e.value.code == "INSPECTION_NOT_FOUND" and kinds(cur)[-1] == "ROLLBACK" and "COMMIT" not in kinds(cur)
