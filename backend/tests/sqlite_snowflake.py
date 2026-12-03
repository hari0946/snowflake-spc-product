"""An in-memory SQLite database that stands in for the Snowflake connection, so that the REAL SQL of app.db.repo runs, writes included.

Only the connection is replaced: every repo function, every statement and every transaction is the product's own. Tests can then compare every row of
every table before and after a request. This does NOT verify Snowflake behaviour (types, SQL dialect, roles, transactions): SQLite is not Snowflake.
Tables come from app/setup_script.sql; the views V_MEASUREMENT / V_INSPECTION are plain tables here."""
import datetime as dt
import pathlib
import re
import sqlite3
import threading
from contextlib import contextmanager

import numpy as np
import pandas as pd

from app.db import repo

SETUP = pathlib.Path(__file__).resolve().parents[2] / "app" / "setup_script.sql"
VIEWS = {
    "V_MEASUREMENT": ["MEASUREMENT_ID", "PARAM_ID", "MACHINE_ID", "PRODUCT_ID", "MEASURED_AT", "SUBGROUP_ID", "SEQ_IN_SUBGROUP", "LOT_ID", "VALUE", "QUALITY"],
    "V_INSPECTION": ["INSPECTION_ID", "PARAM_ID", "INSPECTED_AT", "SAMPLE_SIZE", "DEFECTIVES", "DEFECTS", "OPPORTUNITIES", "UNITS"],
}


def _is_time(column):
    return column.endswith("_AT") or column in ("VALID_FROM", "VALID_TO", "BASELINE_FROM", "BASELINE_TO")


def _value(v):
    if isinstance(v, (pd.Timestamp, dt.datetime)):
        return None if pd.isna(v) else pd.Timestamp(v).strftime("%Y-%m-%d %H:%M:%S.%f")
    if isinstance(v, np.generic):
        v = v.item()
    return None if isinstance(v, float) and v != v else v


def _schema():
    """{table: [(column, is_autoincrement)]} from every CREATE TABLE and ADD COLUMN of the setup script."""
    sql = re.sub(r"--[^\n]*", "", SETUP.read_text(encoding="utf-8"))
    tables = {}
    for name, body in re.findall(r"CREATE TABLE IF NOT EXISTS CORE\.(\w+)\s*\((.*?)\n\)\s*;", sql, flags=re.S):
        cols = re.findall(r"(?:^|,)\s*([A-Z_][A-Z0-9_]*)\s+(?:NUMBER|VARCHAR|FLOAT|BOOLEAN|TIMESTAMP_NTZ|VARIANT|ARRAY|DATE|STRING|INTEGER|TEXT)(?:\([\d, ]*\))?([^,\n]*)", body)
        tables[name] = [(c, "AUTOINCREMENT" in rest or "IDENTITY" in rest) for c, rest in cols]
    for name, col in re.findall(r"ALTER TABLE CORE\.(\w+) ADD COLUMN IF NOT EXISTS (\w+)", sql):
        if name in tables and col not in [c for c, _ in tables[name]]:
            tables[name].append((col, False))
    return tables


def _for_sqlite(sql):
    """The only dialect translations: pyformat parameters, and 'QUALIFY ROW_NUMBER() OVER (...) = 1' (SQLite has no QUALIFY) as a sub-query with the same window function."""
    sql = re.sub(r"%\((\w+)\)s", r":\1", sql)
    m = re.fullmatch(r"\s*SELECT (?P<cols>.+?) FROM (?P<rest>.+?) QUALIFY (?P<window>ROW_NUMBER\(\) OVER \(.+?\)) = 1(?P<tail>.*)", sql, flags=re.S)
    if m:
        outer = ", ".join(c.strip().split(".")[-1] for c in m["cols"].split(","))
        sql = f"SELECT {outer} FROM (SELECT {m['cols']}, {m['window']} AS QUALIFY_RN FROM {m['rest']}) WHERE QUALIFY_RN = 1{m['tail']}"
    return sql


class _Cursor:
    def __init__(self, db):
        self._db, self._cur, self.sfqid, self.rowcount = db, db.conn.cursor(), None, 0

    def execute(self, sql, params=None):
        self._db.statements.append(" ".join(sql.split()))
        self._db.calls.append((" ".join(sql.split()), repr(sorted((params or {}).items()))))
        self._cur.execute(_for_sqlite(sql), {k: _value(v) for k, v in (params or {}).items()})
        self.sfqid, self.rowcount = f"sqlite-{len(self._db.statements)}", self._cur.rowcount
        return self

    def executemany(self, sql, rows):
        for r in rows:
            self.execute(sql, r)

    def fetchall(self):
        return self._cur.fetchall()

    def fetchone(self):
        return self._cur.fetchone()

    def fetch_pandas_all(self):
        cols = [d[0].upper() for d in self._cur.description]
        frame = pd.DataFrame(self._cur.fetchall(), columns=cols)
        for c in cols:
            if _is_time(c) or c in ("FIRST_AT", "LAST_AT"):
                frame[c] = pd.to_datetime(frame[c], format="mixed")
        return frame

    def close(self):
        self._cur.close()


class SqliteSnowflake:
    def __init__(self):
        self.conn = sqlite3.connect(":memory:", check_same_thread=False, isolation_level=None)
        self.conn.create_function("PARSE_JSON", 1, lambda x: x)
        self.conn.create_function("EQUAL_NULL", 2, lambda a, b: int(a == b))
        self._lock = threading.RLock()
        self.statements = []
        self.calls = []                      # (statement, parameters) of every execute
        self.tables = _schema()
        for name, cols in self.tables.items():
            self.conn.execute(f"CREATE TABLE {name} (" + ", ".join(f"{c} INTEGER PRIMARY KEY AUTOINCREMENT" if auto else c for c, auto in cols) + ")")
        for name, cols in VIEWS.items():
            self.conn.execute(f"CREATE TABLE {name} ({', '.join(cols)})")
            self.tables[name] = [(c, False) for c in cols]
        self.conn.execute("CREATE VIEW V_EVENT AS SELECT EVENT_ID, MACHINE_ID, EVENT_TYPE, STARTED_AT, ENDED_AT, NOTE FROM FACT_EVENT")      # as in app/setup_script.sql

    # what app.db.repo asks of its pool
    @contextmanager
    def connection(self):
        with self._lock:
            yield self

    def cursor(self):
        return _Cursor(self)

    def close(self):
        pass

    def install(self, monkeypatch):
        def _refuse(*a, **k):
            raise RuntimeError("tests must never connect to Snowflake")

        monkeypatch.setattr(repo, "_get_pool", lambda: self)
        monkeypatch.setattr(repo, "get_connection", _refuse)

    # test helpers
    def insert(self, table, **row):
        cur = self.conn.execute(f"INSERT INTO {table} ({', '.join(row)}) VALUES ({', '.join('?' * len(row))})", [_value(v) for v in row.values()])
        return cur.lastrowid

    def rows(self, table):
        cur = self.conn.execute(f"SELECT * FROM {table}")
        names = [d[0] for d in cur.description]
        return [dict(zip(names, r)) for r in cur.fetchall()]

    def snapshot(self):
        """Every row of every table, with every column, in a stable order."""
        return {t: sorted((tuple(r.values()) for r in self.rows(t)), key=repr) for t in sorted(self.tables)}
