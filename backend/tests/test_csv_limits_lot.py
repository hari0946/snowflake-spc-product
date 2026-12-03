"""The readings upload with the optional columns LOT_ID, LSL, USL and TARGET. Fake cursor: this does not verify Snowflake."""
import asyncio
from contextlib import contextmanager

import pytest

from app.db import repo
from app.errors import PreconditionFailed
from app.services.csv_readings import CsvError, parse_readings_csv
from tests.test_csv_upload import Cur

HEADER = "MACHINE_ID,TAG,TS,VALUE,QUALITY,PRODUCT_ID,LOT_ID,LSL,USL,TARGET\n"
GOOD = HEADER + "M1,A,2026-01-01 08:00:00,10.1,192,P1,LOT1,9,11,10\nM1,A,2026-01-01 08:01:00,10.2,192,P1,LOT1,9,11,10\nM1,B,2026-01-01 08:00:00,5,192,P1,LOT1,,,\n"


def test_the_new_columns_are_read_and_blank_stays_blank():
    df = parse_readings_csv(GOOD.encode())
    assert df["LOT_ID"].tolist() == ["LOT1", "LOT1", "LOT1"]
    assert df["LSL"].iloc[0] == 9.0 and df["USL"].iloc[0] == 11.0 and df["TARGET"].iloc[1] == 10.0
    assert df["LSL"].isna().tolist() == [False, False, True]


def test_a_file_without_them_has_exactly_the_old_columns():
    df = parse_readings_csv(b"MACHINE_ID,TAG,TS,VALUE,QUALITY\nM1,A,2026-01-01,1,192\n")
    assert list(df.columns) == ["MACHINE_ID", "TAG", "TS", "VALUE", "QUALITY", "PRODUCT_ID"]


@pytest.mark.parametrize("rows, fragment", [
    ("M1,A,2026-01-01,1,192,P1,L,nine,11,\n", "LSL is not a number on row(s) [2]"),
    ("M1,A,2026-01-01,1,192,P1,L,9,11,\nM1,A,2026-01-02,1,192,P1,L,9,12,\n", "USL has different values for the same measurement: M1 / A"),
    ("M1,A,2026-01-01,1,192,P1,L,12,11,\n", "LSL must be below USL on row(s) [2]"),
])
def test_bad_limit_columns_are_refused_with_row_numbers(rows, fragment):
    with pytest.raises(CsvError) as e:
        parse_readings_csv((HEADER + rows).encode())
    assert fragment in str(e.value.detail)


class LimitCur(Cur):
    def __init__(self, counts, stored=None):
        super().__init__(counts)
        self.stored = stored

    def execute(self, sql, params=None):
        out = super().execute(sql, params)
        if sql.strip().startswith("SELECT LSL, USL, TARGET FROM DIM_PARAMETER"):
            self._r = self.stored
        return out


@pytest.fixture
def cursor(monkeypatch):
    def install(counts, stored=None):
        cur = LimitCur(counts, stored)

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


def test_a_new_measurement_is_saved_with_its_limits_and_the_lot_ids_reach_the_rows(cursor):
    cur = cursor({})
    asyncio.run(repo.upload_readings(parse_readings_csv(GOOD.encode())))
    inserts = [(s, p) for s, p in cur.log if s.startswith("INSERT INTO DIM_PARAMETER")]
    assert len(inserts) == 2
    with_limits = next(p for s, p in inserts if "LSL" in s)
    assert with_limits == {"m": "M1", "t": "A", "lsl": 9.0, "usl": 11.0, "tg": 10.0}
    assert any(s == "INSERT INTO DIM_PARAMETER (MACHINE_ID, TAG) VALUES (%(m)s, %(t)s)" and p["t"] == "B" for s, p in inserts)      # no limits given: as before
    sql, rows = next((s, r) for s, r in cur.log if s.startswith("INSERT INTO UPLOADED_READINGS"))
    assert "LOT_ID" in sql and rows[0]["l"] == "LOT1" and cur.log[-1][0] == "COMMIT"


def test_limits_of_a_measurement_that_exists_must_match_or_nothing_is_saved(cursor):
    cur = cursor({"dim": {("M1", "A"): 1, ("M1", "B"): 1}}, stored=(9.0, 11.0, 10.0))
    asyncio.run(repo.upload_readings(parse_readings_csv(GOOD.encode())))               # the same limits: fine
    assert cur.log[-1][0] == "COMMIT"
    cur = cursor({"dim": {("M1", "A"): 1, ("M1", "B"): 1}}, stored=(None, None, None))
    with pytest.raises(PreconditionFailed) as e:
        asyncio.run(repo.upload_readings(parse_readings_csv(GOOD.encode())))
    assert e.value.code == "LIMITS_DIFFER" and cur.log[-1][0] == "ROLLBACK" and not any(s.startswith("UPDATE") for s, _ in cur.log)


def test_a_file_without_the_new_columns_inserts_as_before(cursor):
    cur = cursor({})
    asyncio.run(repo.upload_readings(parse_readings_csv(b"MACHINE_ID,TAG,TS,VALUE,QUALITY\nM1,A,2026-01-01,1,192\n")))
    sql = next(s for s, _ in cur.log if s.startswith("INSERT INTO UPLOADED_READINGS"))
    assert sql == "INSERT INTO UPLOADED_READINGS (MACHINE_ID, TAG, TS, VALUE, QUALITY, PRODUCT_ID) VALUES (%(m)s, %(t)s, %(ts)s, %(v)s, %(q)s, %(p)s)"
