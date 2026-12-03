"""Event records and defect classes / counts uploads (the records behind the G, T, CCC, Demerit and Pareto charts). Fake cursor and fake repo: this does not
verify Snowflake."""
import asyncio
from contextlib import contextmanager
from datetime import datetime

import pytest
from fastapi.testclient import TestClient

from app.db import repo
from app.errors import PreconditionFailed
from app.main import app
from app.services.csv_defects import DefectCsvError, parse_defects_csv
from app.services.csv_events import EventCsvError, parse_events_csv
from tests.fakes import FakeRepo

EVENTS = "MACHINE_ID,EVENT_TYPE,STARTED_AT,ENDED_AT,NOTE\nM1,BREAKDOWN,2026-01-01 08:00:00,2026-01-01 08:10:00,motor\nM1,BREAKDOWN,2026-01-01 12:00:00,,\n"
DEFECTS = "MACHINE_ID,TAG,TS,DEFECT_CLASS,DEFECT_COUNT,WEIGHT\nM1,CHECK,2026-01-01 08:00:00,SCRATCH,2,1\nM1,CHECK,2026-01-01 08:00:00,DENT,1,5\nM1,CHECK,2026-01-01 09:00:00,SCRATCH,0,1\n"


# ---- parsers ----

def test_events_parse_and_blank_stays_blank():
    df = parse_events_csv(EVENTS.encode())
    assert df["STARTED_AT"].iloc[0] == datetime(2026, 1, 1, 8, 0) and df["ENDED_AT"].iloc[0] == datetime(2026, 1, 1, 8, 10)
    assert df["ENDED_AT"].isna().tolist() == [False, True] and df["NOTE"].tolist() == ["motor", None]


@pytest.mark.parametrize("text, fragment", [
    ("MACHINE_ID,EVENT_TYPE\nM1,X\n", "missing column"),
    ("MACHINE_ID,EVENT_TYPE,STARTED_AT\nM1,,2026-01-01\n", "EVENT_TYPE is blank on row(s) [2]"),
    ("MACHINE_ID,EVENT_TYPE,STARTED_AT\nM1,X,soon\n", "STARTED_AT cannot be parsed on row(s) [2]"),
    ("MACHINE_ID,EVENT_TYPE,STARTED_AT,ENDED_AT\nM1,X,2026-01-02,2026-01-01\n", "ENDED_AT is before STARTED_AT on row(s) [2]"),
    ("MACHINE_ID,EVENT_TYPE,STARTED_AT,ENDED_AT\nM1,X,2026-01-02,never\n", "ENDED_AT cannot be parsed"),
    ("MACHINE_ID,EVENT_TYPE,STARTED_AT\nM1,X,2026-01-02\nM1,X,2026-01-02\n", "appear again on row(s) [3]"),
    ("MACHINE_ID,EVENT_TYPE,STARTED_AT\n", "no data rows"),
])
def test_bad_events_are_refused_with_row_numbers(text, fragment):
    with pytest.raises(EventCsvError) as e:
        parse_events_csv(text.encode())
    assert fragment in str(e.value.detail)


def test_defects_parse():
    df = parse_defects_csv(DEFECTS.encode())
    assert df["DEFECT_COUNT"].tolist() == [2, 1, 0] and df["WEIGHT"].tolist() == [1.0, 5.0, 1.0] and df["TS"].iloc[0] == datetime(2026, 1, 1, 8, 0)


@pytest.mark.parametrize("text, fragment", [
    ("MACHINE_ID,TAG,TS,DEFECT_CLASS,DEFECT_COUNT\nM1,C,2026-01-01,A,1\n", "missing column"),
    ("MACHINE_ID,TAG,TS,DEFECT_CLASS,DEFECT_COUNT,WEIGHT\nM1,C,2026-01-01,A,-1,1\n", "DEFECT_COUNT must be a whole number of 0 or more on row(s) [2]"),
    ("MACHINE_ID,TAG,TS,DEFECT_CLASS,DEFECT_COUNT,WEIGHT\nM1,C,2026-01-01,A,1.5,1\n", "DEFECT_COUNT must be a whole number"),
    ("MACHINE_ID,TAG,TS,DEFECT_CLASS,DEFECT_COUNT,WEIGHT\nM1,C,2026-01-01,A,1,0\n", "WEIGHT must be a number above 0 on row(s) [2]"),
    ("MACHINE_ID,TAG,TS,DEFECT_CLASS,DEFECT_COUNT,WEIGHT\nM1,C,2026-01-01,A,1,1\nM1,C,2026-01-02,A,1,2\n", "different WEIGHT values"),
    ("MACHINE_ID,TAG,TS,DEFECT_CLASS,DEFECT_COUNT,WEIGHT\nM1,C,2026-01-01,A,1,1\nM1,C,2026-01-01,A,2,1\n", "appear again on row(s) [3]"),
    ("MACHINE_ID,TAG,TS,DEFECT_CLASS,DEFECT_COUNT,WEIGHT\nM1,C,nope,A,1,1\n", "TS cannot be parsed"),
])
def test_bad_defects_are_refused_with_row_numbers(text, fragment):
    with pytest.raises(DefectCsvError) as e:
        parse_defects_csv(text.encode())
    assert fragment in str(e.value.detail)


# ---- routes (fake repo) ----

@pytest.mark.parametrize("url, text, name", [("/api/v1/events/csv", EVENTS, "events"), ("/api/v1/defects/csv", DEFECTS, "defects")])
def test_the_routes_save_through_the_repo(monkeypatch, url, text, name):
    fake = FakeRepo(monkeypatch)
    with TestClient(app) as c:
        r = c.post(url, files={"file": ("f.csv", text.encode(), "text/csv")})
        bad = c.post(url, files={"file": ("f.csv", b"a,b\n1,2\n", "text/csv")})
    assert r.status_code == 201, r.text
    assert r.json()["data"]["rows_loaded"] in (2, 3) and r.json()["data"]["items"]
    assert len(getattr(fake, f"{name}_uploads")) == 1 and bad.status_code == 400


# ---- repository transactions (fake cursor) ----

class Cur:
    def __init__(self, **cfg):
        self.cfg, self.log, self.n, self._r, self.rowcount, self.sfqid = cfg, [], 0, None, 0, "q0"

    def execute(self, sql, params=None):
        self.n += 1
        self.sfqid = f"q{self.n}"
        self.log.append((sql, params))
        s = sql.strip()
        self.rowcount = 1
        if s.startswith("SELECT STARTED_AT FROM FACT_EVENT"):
            self._rows = [(t,) for t in self.cfg.get("have_events", [])]
        elif s.startswith("SELECT COUNT(*) - COUNT(DISTINCT EVENT_ID)"):
            self._r = (self.cfg.get("same_event_id", 0),)
        elif s.startswith("SELECT PARAM_ID FROM DIM_PARAMETER"):
            self._r = (7,) if self.cfg.get("param", True) else None
        elif s.startswith("SELECT DEFECT_CLASS_ID, WEIGHT"):
            self._r = self.cfg.get("class", {}).get(params["c"])
        elif s.startswith("SELECT COUNT(*) FROM INSPECTION_DEFECT_COUNT"):
            self._r = (self.cfg.get("have_counts", 0),)
        elif s.startswith("SELECT COUNT(*) - COUNT(DISTINCT DEFECT_CLASS_ID)"):
            self._r = (0,)
        elif s.startswith("INSERT INTO INSPECTION_DEFECT_COUNT"):
            self.rowcount = self.cfg.get("inserted", 1)
        return self

    def executemany(self, sql, rows):
        self.n += 1
        self.sfqid = f"q{self.n}"
        self.log.append((sql, list(rows)))

    def fetchone(self):
        return self._r

    def fetchall(self):
        return self._rows

    def close(self):
        pass


@pytest.fixture
def cursor(monkeypatch):
    def install(**cfg):
        cur = Cur(**cfg)

        class P:
            @contextmanager
            def connection(self):
                class C:
                    def cursor(_):
                        return cur
                yield C()

        monkeypatch.setattr(repo, "_get_pool", lambda: P())
        return cur
    return install


def kinds(cur):
    return [s.split()[0] for s, _ in cur.log]


def test_events_are_saved_in_one_transaction(cursor):
    cur = cursor()
    res = asyncio.run(repo.upload_events(parse_events_csv(EVENTS.encode())))
    assert kinds(cur)[0] == "BEGIN" and kinds(cur)[-1] == "COMMIT" and "ROLLBACK" not in kinds(cur) and "DELETE" not in kinds(cur) and "UPDATE" not in kinds(cur)
    rows = next(r for s, r in cur.log if s.startswith("INSERT INTO FACT_EVENT"))
    assert rows[0] == {"m": "M1", "t": "BREAKDOWN", "s": datetime(2026, 1, 1, 8, 0), "e": datetime(2026, 1, 1, 8, 10), "n": "motor"} and rows[1]["e"] is None
    assert res.rows_loaded == 2 and res.items == ["M1 / BREAKDOWN"]


def test_events_that_exist_are_refused_and_never_replaced(cursor):
    cur = cursor(have_events=[datetime(2026, 1, 1, 8, 0)])
    with pytest.raises(PreconditionFailed) as e:
        asyncio.run(repo.upload_events(parse_events_csv(EVENTS.encode())))
    assert e.value.code == "DATA_EXISTS" and "INSERT" not in kinds(cur) and kinds(cur)[-1] == "ROLLBACK"


def test_two_events_with_one_id_save_nothing(cursor):
    cur = cursor(same_event_id=1)
    with pytest.raises(PreconditionFailed) as e:
        asyncio.run(repo.upload_events(parse_events_csv(EVENTS.encode())))
    assert e.value.code == "EVENT_ID_IN_USE" and kinds(cur)[-1] == "ROLLBACK" and "COMMIT" not in kinds(cur)


def test_defect_counts_are_saved_with_new_classes_in_one_transaction(cursor):
    cur = cursor()
    res = asyncio.run(repo.upload_defects(parse_defects_csv(DEFECTS.encode())))
    assert kinds(cur)[0] == "BEGIN" and kinds(cur)[-1] == "COMMIT" and "ROLLBACK" not in kinds(cur) and "DELETE" not in kinds(cur) and "UPDATE" not in kinds(cur)
    classes = [p for s, p in cur.log if s.startswith("INSERT INTO DIM_DEFECT_CLASS")]
    assert sorted(c["c"] for c in classes) == ["DENT", "SCRATCH"] and {c["c"]: c["w"] for c in classes} == {"SCRATCH": 1.0, "DENT": 5.0}
    counts = [p for s, p in cur.log if s.startswith("INSERT INTO INSPECTION_DEFECT_COUNT")]
    assert len(counts) == 3 and counts[0] == {"n": 2, "c": "SCRATCH", "p": 7, "ts": datetime(2026, 1, 1, 8, 0)}
    assert res.rows_loaded == 3


def test_defects_without_inspections_save_nothing(cursor):
    cur = cursor(param=False)
    with pytest.raises(PreconditionFailed) as e:
        asyncio.run(repo.upload_defects(parse_defects_csv(DEFECTS.encode())))
    assert e.value.code == "INSPECTIONS_REQUIRED" and kinds(cur)[-1] == "ROLLBACK"


def test_a_count_that_finds_no_inspection_saves_nothing(cursor):
    cur = cursor(inserted=0)
    with pytest.raises(PreconditionFailed) as e:
        asyncio.run(repo.upload_defects(parse_defects_csv(DEFECTS.encode())))
    assert e.value.code == "INSPECTION_NOT_FOUND" and kinds(cur)[-1] == "ROLLBACK" and "COMMIT" not in kinds(cur)


def test_a_known_class_with_another_weight_saves_nothing(cursor):
    cur = cursor(**{"class": {"SCRATCH": (3, 9.0)}})
    with pytest.raises(PreconditionFailed) as e:
        asyncio.run(repo.upload_defects(parse_defects_csv(DEFECTS.encode())))
    assert e.value.code == "DEFECT_WEIGHT_DIFFERS" and kinds(cur)[-1] == "ROLLBACK"


def test_counts_that_exist_are_refused(cursor):
    cur = cursor(have_counts=1)
    with pytest.raises(PreconditionFailed) as e:
        asyncio.run(repo.upload_defects(parse_defects_csv(DEFECTS.encode())))
    assert e.value.code == "DATA_EXISTS" and kinds(cur)[-1] == "ROLLBACK"
