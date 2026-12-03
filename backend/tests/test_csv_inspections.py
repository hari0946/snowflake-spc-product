"""Inspection counts upload (the records behind the P, NP, C, U, Laney, Z and exact-limits charts). Fake cursor and fake repo: this does not verify Snowflake."""
import asyncio
from datetime import datetime

import pytest
from fastapi.testclient import TestClient

from app.db import repo
from app.main import app
from app.services.csv_inspections import InspectionCsvError, parse_inspections_csv
from tests.fakes import FakeRepo
from tests.test_csv_upload import Cur, fake_cur      # noqa: F401  (fake_cur is a fixture)

HEADER = "MACHINE_ID,TAG,TS,SAMPLE_SIZE,DEFECTIVES,DEFECTS,OPPORTUNITIES\n"
GOOD = HEADER + "M1,A,2026-01-01 08:00:00,50,2,3,5\nM1,A,2026-01-01 09:00:00,50,,4,\n"
URL = "/api/v1/inspections/csv"


def test_a_good_file_parses_and_blank_counts_stay_blank():
    df = parse_inspections_csv(GOOD.encode())
    assert df["SAMPLE_SIZE"].tolist() == [50.0, 50.0] and df["DEFECTIVES"].iloc[0] == 2.0
    assert df["DEFECTIVES"].isna().tolist() == [False, True] and df["OPPORTUNITIES"].isna().tolist() == [False, True]
    assert df["TS"].iloc[0] == datetime(2026, 1, 1, 8, 0)


@pytest.mark.parametrize("text, fragment", [
    ("MACHINE_ID,TAG,TS,DEFECTIVES\nM1,A,2026-01-01,1\n", "missing column"),
    ("MACHINE_ID,TAG,TS,SAMPLE_SIZE\nM1,A,2026-01-01,50\n", "DEFECTIVES column"),
    (HEADER + "M1,A,2026-01-01,0,0,0,\n", "SAMPLE_SIZE must be a whole number of 1 or more on row(s) [2]"),
    (HEADER + "M1,A,2026-01-01,50,51,0,\n", "DEFECTIVES is larger than SAMPLE_SIZE on row(s) [2]"),
    (HEADER + "M1,A,2026-01-01,50,1.5,0,\n", "DEFECTIVES must be a whole number"),
    (HEADER + "M1,A,2026-01-01,50,-1,0,\n", "DEFECTIVES must be a whole number"),
    (HEADER + "M1,A,2026-01-01,50,,,\n", "both DEFECTIVES and DEFECTS are blank on row(s) [2]"),
    (HEADER + "M1,A,not a time,50,1,1,\n", "TS cannot be parsed on row(s) [2]"),
    (HEADER + "M1,A,2026-01-01,50,1,1,0\n", "OPPORTUNITIES must be a whole number of 1 or more"),
    (HEADER, "no data rows"),
])
def test_bad_files_are_refused_with_row_numbers(text, fragment):
    with pytest.raises(InspectionCsvError) as e:
        parse_inspections_csv(text.encode())
    assert fragment in str(e.value.detail)


def test_the_route_saves_through_the_repo_and_audits(monkeypatch):
    fake = FakeRepo(monkeypatch)
    with TestClient(app) as c:
        r = c.post(URL, files={"file": ("i.csv", GOOD.encode(), "text/csv")})
    assert r.status_code == 201, r.text
    assert r.json()["data"]["rows_loaded"] == 2 and r.json()["data"]["parameters"][0]["tag"] == "A"
    assert len(fake.inspection_uploads) == 1


def test_a_bad_file_is_a_400_and_saves_nothing(monkeypatch):
    fake = FakeRepo(monkeypatch)
    with TestClient(app) as c:
        r = c.post(URL, files={"file": ("i.csv", (HEADER + "M1,A,2026-01-01,50,99,0,\n").encode(), "text/csv")})
    assert r.status_code == 400 and not getattr(fake, "inspection_uploads", [])


def frame():
    return parse_inspections_csv(GOOD.encode())


def counting(cur, stored):
    """The shared fake cursor does not know the inspections table: `stored` records already exist for every pair."""
    plain = cur.execute

    def execute(sql, params=None):
        out = plain(sql, params)
        if sql.strip().startswith("SELECT COUNT(*) FROM INSPECTIONS"):
            cur._r = (stored,)
        return out
    cur.execute = execute
    return cur


def test_transaction_sequence_and_rows(fake_cur):                                  # noqa: F811
    cur = counting(fake_cur({}), 0)
    res = asyncio.run(repo.upload_inspections(frame()))
    kinds = [s.split()[0] for s, _ in cur.log]
    assert kinds[0] == "BEGIN" and kinds[-1] == "COMMIT" and "ROLLBACK" not in kinds and "DELETE" not in kinds and "UPDATE" not in kinds
    sql, rows = next((s, r) for s, r in cur.log if s.startswith("INSERT INTO INSPECTIONS"))
    assert rows[0] == {"m": "M1", "t": "A", "ts": datetime(2026, 1, 1, 8, 0), "n": 50, "d": 2, "f": 3, "o": 5}
    assert rows[1] == {"m": "M1", "t": "A", "ts": datetime(2026, 1, 1, 9, 0), "n": 50, "d": None, "f": 4, "o": None}
    assert res.rows_loaded == 2 and res.parameters[0]["tag"] == "A"


def test_existing_records_are_refused_and_never_replaced(fake_cur):                # noqa: F811
    cur = counting(fake_cur({}), 3)
    with pytest.raises(repo.DataExists):
        asyncio.run(repo.upload_inspections(frame()))
    kinds = [s.split()[0] for s, _ in cur.log]
    assert "INSERT" not in kinds and "DELETE" not in kinds and kinds[-1] == "ROLLBACK"


def test_a_new_parameter_with_an_id_already_in_use_saves_nothing(fake_cur):        # noqa: F811
    from app.errors import PreconditionFailed
    cur = counting(fake_cur({"same_id": 2}), 0)
    with pytest.raises(PreconditionFailed) as e:
        asyncio.run(repo.upload_inspections(frame()))
    assert e.value.code == "PARAM_ID_IN_USE" and [s.split()[0] for s, _ in cur.log][-1] == "ROLLBACK"
