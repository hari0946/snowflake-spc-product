"""The real app and the REAL SQL of app.db.repo on an in-memory SQLite database, for an end-to-end check in a browser: upload a file, then see it on the other
pages. V_MEASUREMENT is a VIEW over UPLOADED_READINGS joined to DIM_PARAMETER, as app/setup_script.sql defines it.

    python -m tests.ui_sqlite_server [--port 8003]        (run from backend/)

NOTHING here touches Snowflake. It does NOT verify Snowflake SQL, types, the real view, roles or real data. Everything is lost when it stops."""
import argparse
import json
import os
import zlib

from pytest import MonkeyPatch

from app.db import repo
from tests.sqlite_snowflake import SqliteSnowflake


def _hash(*parts):
    """A stand-in for Snowflake HASH(): a stable whole number per (machine, tag, time). Not the same numbers as Snowflake."""
    return zlib.crc32("|".join(str(p) for p in parts).encode()) + 1


def database() -> SqliteSnowflake:
    db = SqliteSnowflake()
    db.conn.create_function("HASH", -1, _hash)
    db.conn.execute("DROP TABLE V_MEASUREMENT")
    db.conn.execute(
        "CREATE VIEW V_MEASUREMENT AS SELECT HASH(s.MACHINE_ID, s.TAG, s.TS) AS MEASUREMENT_ID, p.PARAM_ID AS PARAM_ID, s.MACHINE_ID AS MACHINE_ID, "
        "s.PRODUCT_ID AS PRODUCT_ID, s.TS AS MEASURED_AT, NULL AS SUBGROUP_ID, s.LOT_ID AS LOT_ID, NULL AS SEQ_IN_SUBGROUP, s.VALUE AS VALUE, s.QUALITY AS QUALITY "
        "FROM UPLOADED_READINGS s LEFT JOIN DIM_PARAMETER p ON p.MACHINE_ID = s.MACHINE_ID AND p.TAG = s.TAG")
    # inspections: a customer-shaped table and the view of app/setup_script.sql over it
    db.conn.execute("DROP TABLE V_INSPECTION")
    db.conn.execute("CREATE TABLE INSPECTIONS (MACHINE_ID, TAG, TS, SAMPLE_SIZE, DEFECTIVES, DEFECTS, OPPORTUNITIES)")
    db.conn.execute(
        "CREATE VIEW V_INSPECTION AS SELECT HASH(i.MACHINE_ID, i.TAG, i.TS) AS INSPECTION_ID, p.PARAM_ID AS PARAM_ID, i.TS AS INSPECTED_AT, i.SAMPLE_SIZE AS SAMPLE_SIZE, "
        "i.DEFECTIVES AS DEFECTIVES, i.DEFECTS AS DEFECTS, i.OPPORTUNITIES AS OPPORTUNITIES, NULL AS UNITS "
        "FROM INSPECTIONS i LEFT JOIN DIM_PARAMETER p ON p.MACHINE_ID = i.MACHINE_ID AND p.TAG = i.TAG")
    return db


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--port", type=int, default=8003)
    a = ap.parse_args()
    os.environ["APP_CONFIG"] = json.dumps({"GOOD_QUALITY_CODES": [192], "MAX_ROWS": 200000})
    mp = MonkeyPatch()
    database().install(mp)
    assert repo._get_pool() is not None
    import uvicorn

    from app.main import app
    print("IN-MEMORY SQLITE ONLY - no Snowflake connection")
    uvicorn.run(app, host="127.0.0.1", port=a.port, log_level="warning")


if __name__ == "__main__":
    main()
