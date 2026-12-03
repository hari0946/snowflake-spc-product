import io
import json
from datetime import datetime
from pathlib import Path

import pandas as pd
import pytest
from fastapi.testclient import TestClient

from app.db import repo
from app.errors import InvalidInput
from app.main import app
from app.services.csv_readings import CsvError, parse_readings_csv
from tests.fakes import FakeRepo

SAMPLE = Path(__file__).resolve().parents[1] / "scripts" / "sample_readings.csv"
HEADER = "MACHINE_ID,TAG,TS,VALUE,QUALITY\n"
URL = "/api/v1/readings/csv"


def upload(c, text, **params):
    return c.post(URL, files={"file": ("r.csv", text if isinstance(text, bytes) else text.encode(), "text/csv")},
                  params=params)


# ---- parser ----

def test_sample_csv_parses():
    df = parse_readings_csv(SAMPLE.read_bytes())
    assert len(df) == 49 and set(df["TAG"]) == {"SAMPLE_A", "SAMPLE_B", "SAMPLE_C", "SAMPLE_E"}
    assert df[df["TAG"] == "SAMPLE_A"]["VALUE"].sum() == 135.0 and set(df["QUALITY"]) == {192}


def test_timestamps_become_naive_utc_and_blank_value_is_null():
    text = "machine_id, tag ,ts,value,quality\nM1,T1,2026-01-01T05:30:00+05:30,1.5,192\nM1,T1,2026-01-01 01:00:00,,192\n"
    df = parse_readings_csv(text.encode())
    assert df["TS"].tolist() == [pd.Timestamp("2026-01-01 00:00:00"), pd.Timestamp("2026-01-01 01:00:00")]
    assert df["VALUE"].iloc[0] == 1.5 and pd.isna(df["VALUE"].iloc[1])
    assert str(df["QUALITY"].dtype) == "int64"


@pytest.mark.parametrize("text,fragment", [
    ("MACHINE_ID,TAG,TS,VALUE\nM1,T1,2026-01-01,1\n", "missing column"),
    (HEADER, "no data rows"),
    (HEADER + ",T1,2026-01-01,1,192\n", "MACHINE_ID is blank"),
    (HEADER + "M1,T1,not-a-date,1,192\n", "TS cannot be parsed"),
    (HEADER + "M1,T1,2026-01-01,abc,192\n", "VALUE is not a number"),
    (HEADER + "M1,T1,2026-01-01,1,1.5\n", "QUALITY must be an integer"),
    (HEADER + "M1,T1,2026-01-01,1,\n", "QUALITY must be an integer"),
])
def test_bad_csv_rejected_with_row_numbers(text, fragment):
    with pytest.raises(CsvError) as e:
        parse_readings_csv(text.encode())
    assert fragment in e.value.detail


def test_row_numbers_are_spreadsheet_rows_and_max_rows():
    with pytest.raises(CsvError, match=r"\[3\]"):
        parse_readings_csv((HEADER + "M1,T1,2026-01-01,1,192\nM1,T1,garbage,1,192\n").encode())
    with pytest.raises(CsvError, match="more than the limit of 2"):
        parse_readings_csv((HEADER + "M1,T1,2026-01-01,1,192\n" * 3).encode(), max_rows=2)


def test_product_id_column_is_optional():
    with_p = parse_readings_csv(
        b"MACHINE_ID,TAG,TS,VALUE,QUALITY,PRODUCT_ID\nM1,T1,2026-01-01,1,192,P7\nM1,T1,2026-01-02,2,192,\n")
    assert with_p["PRODUCT_ID"].tolist() == ["P7", None]
    without = parse_readings_csv((HEADER + "M1,T1,2026-01-01,1,192\n").encode())
    assert without["PRODUCT_ID"].tolist() == [None]


def test_sample_csv_has_product_p1():
    assert set(parse_readings_csv(SAMPLE.read_bytes())["PRODUCT_ID"]) == {"P1"}


def test_csv_error_is_a_400_invalid_input():
    assert issubclass(CsvError, InvalidInput) and CsvError.status_code == 400


# ---- route ----

GOOD = HEADER + "M1,A,2026-01-01T08:00:00Z,12,192\nM1,A,2026-01-01T08:01:00Z,15,192\nM1,B,2026-01-01T09:00:00Z,7,192\n"


def test_upload_success(monkeypatch):
    fake = FakeRepo(monkeypatch)
    with TestClient(app) as c:
        r = upload(c, GOOD)
    assert r.status_code == 201, r.text
    d, m = r.json()["data"], r.json()["meta"]
    assert d == {"rows_loaded": 3,
                 "parameters": [{"param_id": 10, "machine_id": "M1", "tag": "A"},
                                {"param_id": 11, "machine_id": "M1", "tag": "B"}],
                 "from": "2026-01-01T08:00:00.000000Z", "to": "2026-01-01T09:00:00.000000Z"}
    assert m["query_id"] == "q-upload" and set(m) >= {"computed_at", "n_used"}
    frame, replace = fake.uploads[0]
    assert len(frame) == 3 and replace is False


def test_replace_flag_is_passed_through(monkeypatch):
    fake = FakeRepo(monkeypatch)
    with TestClient(app) as c:
        assert upload(c, GOOD, replace="true").status_code == 201
    assert fake.uploads[0][1] is True


def test_existing_data_is_a_409(monkeypatch):
    fake = FakeRepo(monkeypatch)
    fake.upload_error = repo.DataExists([("M1", "A")])
    with TestClient(app) as c:
        r = upload(c, GOOD)
    assert r.status_code == 409 and r.json()["code"] == "DATA_EXISTS" and "replace=true" in r.json()["detail"]


@pytest.mark.parametrize("content,fragment", [
    (b"", "empty"),
    (HEADER.encode(), "no data rows"),
    ((HEADER + "M1,A,bad,1,192\n").encode(), "TS cannot be parsed"),
    (b"just,some\nrandom,text\n", "missing column"),
])
def test_bad_files_are_400(monkeypatch, content, fragment):
    FakeRepo(monkeypatch)
    with TestClient(app) as c:
        r = upload(c, content)
    assert r.status_code == 400 and r.json()["code"] == "INVALID_INPUT" and fragment in r.json()["detail"]


def test_missing_file_is_400(monkeypatch):
    FakeRepo(monkeypatch)
    with TestClient(app) as c:
        assert c.post(URL).status_code == 400


def test_max_rows_limit(monkeypatch):
    FakeRepo(monkeypatch)
    monkeypatch.setenv("APP_CONFIG", json.dumps({"GOOD_QUALITY_CODES": [192], "MAX_ROWS": 2}))
    with TestClient(app) as c:
        r = upload(c, GOOD)
    assert r.status_code == 400 and "limit of 2" in r.json()["detail"]


def test_old_json_route_is_untouched():
    from app.main import app as a
    paths = {(m, r.path) for r in a.routes if hasattr(r, "methods") for m in r.methods}
    ops = {(m.upper(), p) for p, o in a.openapi()["paths"].items() for m in o}
    assert ("POST", "/api/v1/readings") in ops and ("GET", "/api/v1/readings") in ops and ("POST", URL) in ops


# ---- repository transaction (fake cursor) ----

class Cur:
    def __init__(self, counts):
        self.counts, self.log, self.n, self._r = counts, [], 0, None
        self.rowcount = 0

    def execute(self, sql, params=None):
        self.n += 1
        self.sfqid = f"q{self.n}"
        self.log.append((sql, params))
        s = sql.strip()
        if s.startswith("SELECT COUNT(*) FROM UPLOADED_READINGS"):
            self._r = (self.counts.get("up", {}).get((params["m"], params["t"]), 0),)
        elif s.startswith("SELECT COUNT(*) FROM DIM_PARAMETER WHERE PARAM_ID"):
            self._r = (self.counts.get("same_id", 1),)
        elif s.startswith("SELECT COUNT(*) FROM DIM_PARAMETER"):
            self._r = (self.counts.get("dim", {}).get((params["m"], params["t"]), 0),)
        elif s.startswith("SELECT PARAM_ID"):
            self._r = (100 + len(self.log),)
        return self

    def executemany(self, sql, rows):
        self.n += 1
        self.sfqid = f"q{self.n}"
        self.log.append((sql, list(rows)))

    def fetchone(self):
        return self._r

    def close(self):
        pass


@pytest.fixture
def fake_cur(monkeypatch):
    def install(counts):
        cur = Cur(counts)

        class P:
            from contextlib import contextmanager

            @contextmanager
            def connection(self):
                class C:
                    def cursor(_):
                        return cur
                yield C()

        monkeypatch.setattr(repo, "_get_pool", lambda: P())
        return cur
    return install


def frame():
    return parse_readings_csv(GOOD.encode())


def test_upload_transaction_sequence(fake_cur):
    import asyncio
    cur = fake_cur({"dim": {("M1", "A"): 1}})        # A is already registered, B is new
    res = asyncio.run(repo.upload_readings(frame()))
    kinds = [s.split()[0] + (" " + s.split()[1] if s.split()[0] == "INSERT" else "") for s, _ in cur.log]
    assert kinds[0] == "BEGIN" and kinds[-1] == "COMMIT" and "ROLLBACK" not in kinds
    inserts = [s for s, _ in cur.log if s.startswith("INSERT INTO DIM_PARAMETER")]
    assert len(inserts) == 1                           # only the new pair is registered
    assert res.rows_loaded == 3 and [p["tag"] for p in res.parameters] == ["A", "B"]
    assert res.first_ts == datetime(2026, 1, 1, 8, 0) and res.last_ts == datetime(2026, 1, 1, 9, 0)
    rows = next(r for s, r in cur.log if s.startswith("INSERT INTO UPLOADED_READINGS"))
    assert rows[0] == {"m": "M1", "t": "A", "ts": datetime(2026, 1, 1, 8, 0), "v": 12.0, "q": 192, "p": None}


def test_upload_existing_data_rolls_back_unless_replace(fake_cur):
    import asyncio
    cur = fake_cur({"up": {("M1", "A"): 2}})
    with pytest.raises(repo.DataExists):
        asyncio.run(repo.upload_readings(frame()))
    kinds = [s.split()[0] for s, _ in cur.log]
    assert "DELETE" not in kinds and "INSERT" not in kinds and kinds[-1] == "ROLLBACK"

    cur = fake_cur({"up": {("M1", "A"): 2}})
    asyncio.run(repo.upload_readings(frame(), replace=True))
    sqls = [s for s, _ in cur.log]
    assert sum(s.startswith("DELETE FROM UPLOADED_READINGS") for s in sqls) == 1   # only the pair that had data
    assert sqls[-1] == "COMMIT"


def test_product_id_reaches_the_insert(fake_cur):
    import asyncio
    cur = fake_cur({})
    asyncio.run(repo.upload_readings(parse_readings_csv(
        b"MACHINE_ID,TAG,TS,VALUE,QUALITY,PRODUCT_ID\nM1,T1,2026-01-01,1,192,P7\n")))
    sql, rows = next((s, r) for s, r in cur.log if s.startswith("INSERT INTO UPLOADED_READINGS"))
    assert "PRODUCT_ID" in sql and rows[0]["p"] == "P7"


def test_a_new_parameter_with_an_id_already_in_use_saves_nothing(fake_cur):
    import asyncio
    from app.errors import PreconditionFailed
    cur = fake_cur({"same_id": 2})                    # the database numbered the new parameter like an existing one
    with pytest.raises(PreconditionFailed) as e:
        asyncio.run(repo.upload_readings(frame()))
    assert e.value.code == "PARAM_ID_IN_USE"
    kinds = [s.split()[0] for s, _ in cur.log]
    assert kinds[-1] == "ROLLBACK" and "COMMIT" not in kinds


def test_only_new_parameters_are_checked_for_a_used_id(fake_cur):
    import asyncio
    cur = fake_cur({"dim": {("M1", "A"): 1, ("M1", "B"): 1}, "same_id": 2})      # both already registered: nothing new to check
    asyncio.run(repo.upload_readings(frame()))
    assert cur.log[-1][0] == "COMMIT" and not any("WHERE PARAM_ID" in s for s, _ in cur.log)
