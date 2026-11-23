"""Load a readings CSV into a LOCAL DEV schema of SPC_APP so the stats/chart routes can be tried.

CSV columns (header required, any case): MACHINE_ID, TAG, TS, VALUE, QUALITY  (see app/services/csv_readings.py)

What it does (only inside database SPC_APP, schema DEV by default; nothing else is touched):
  1. creates the schema once, with the app tables from app/setup_script.sql (incl. UPLOADED_READINGS), a
     customer-shaped READINGS table (stand-in for the READINGS reference) and the combined V_MEASUREMENT view
     (same SQL as the Native App callback), so the CSV upload route works against this schema too;
  2. with a CSV: registers every new (MACHINE_ID, TAG) in DIM_PARAMETER, prints its PARAM_ID and loads the rows
     into the customer-shaped READINGS table. Data that already exists is refused unless --replace.
     (You can instead upload through POST /api/v1/readings/csv, which fills UPLOADED_READINGS.)

Run from backend/:
   python scripts/load_dev_data.py --init-only                      # just create the schema
   python scripts/load_dev_data.py path/to/readings.csv [--schema DEV] [--replace]
"""
import argparse
import re
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.db import repo
from app.services.csv_readings import CsvError, parse_readings_csv

DATABASE = "SPC_APP"
ROOT = Path(__file__).resolve().parents[2]
SETUP_SCRIPT = ROOT / "app" / "setup_script.sql"
FORBIDDEN_SCHEMAS = {"CORE", "PUBLIC", "INFORMATION_SCHEMA"}
CHUNK = 5000


class LoadError(Exception):
    pass


def validate_schema(name: str) -> str:
    s = name.strip().upper()
    if not re.fullmatch(r"[A-Z][A-Z0-9_]{0,63}", s):
        raise LoadError(f"invalid schema name {name!r}: use letters, digits and underscore")
    if s in FORBIDDEN_SCHEMAS:
        raise LoadError(f"schema {s} is not allowed for dev data")
    return s


def read_readings_csv(path: str | Path) -> pd.DataFrame:
    try:
        return parse_readings_csv(Path(path).read_bytes())
    except CsvError as e:
        raise LoadError(e.detail) from None


def app_table_statements(schema: str) -> list[str]:
    """CREATE TABLE IF NOT EXISTS ... for every app-owned table, taken from the Native App setup script."""
    text = SETUP_SCRIPT.read_text()
    stmts = re.findall(r"CREATE TABLE IF NOT EXISTS CORE\.\w+ \(.*?\n\);", text, flags=re.S)
    if len(stmts) < 12:
        raise LoadError(f"expected 12 app tables in {SETUP_SCRIPT.name}, found {len(stmts)}")
    return [s.rstrip(";").replace("CORE.", f"{schema}.") for s in stmts]


def app_alter_statements(schema: str) -> list[str]:
    """ALTER TABLE ... ADD COLUMN IF NOT EXISTS for the columns added after the first release (so an older dev schema is brought up to date)."""
    text = SETUP_SCRIPT.read_text()
    return [s.rstrip(";").replace("CORE.", f"{schema}.") for s in re.findall(r"ALTER TABLE CORE\.\w+ ADD COLUMN IF NOT EXISTS [^;]+;", text)]


def readings_table_statement(schema: str) -> str:
    return (f"CREATE TABLE IF NOT EXISTS {schema}.READINGS (MACHINE_ID VARCHAR, TAG VARCHAR, "
            "TS TIMESTAMP_NTZ, VALUE NUMBER(18,6), QUALITY NUMBER)")


def measurement_view_statement(schema: str) -> str:
    """The combined V_MEASUREMENT (customer READINGS + UPLOADED_READINGS) exactly as the Native App callback
    creates it, with the READINGS reference pointed at the local READINGS table."""
    text = SETUP_SCRIPT.read_text()
    variants = [m.group(1) for m in re.finditer(r"(CREATE OR REPLACE VIEW CORE\.V_MEASUREMENT AS[^;]*?)'?;", text, flags=re.S)]
    combined = [v for v in variants if "UNION ALL" in v]
    if not combined:
        raise LoadError("combined V_MEASUREMENT definition not found in setup_script.sql")
    return combined[0].replace("reference(''READINGS'')", f"{schema}.READINGS").replace("CORE.", f"{schema}.")


def load(path: str | None, schema: str, replace: bool, uom: str | None, target: float | None) -> None:
    schema = validate_schema(schema)
    df = read_readings_csv(path) if path else None
    pairs = df[["MACHINE_ID", "TAG"]].drop_duplicates().to_dict("records") if df is not None else []

    conn = repo.get_connection(with_database=False)
    cur = conn.cursor()
    try:
        cur.execute(f"USE DATABASE {DATABASE}")
        cur.execute("SELECT CURRENT_DATABASE()")
        if cur.fetchone()[0] != DATABASE:
            raise LoadError(f"refusing to run outside {DATABASE}")
        cur.execute(f"CREATE SCHEMA IF NOT EXISTS {schema}")
        for stmt in app_table_statements(schema):
            cur.execute(stmt)
        for stmt in app_alter_statements(schema):
            cur.execute(stmt)
        # older dev schemas were created without PRODUCT_ID
        cur.execute(f"ALTER TABLE {schema}.UPLOADED_READINGS ADD COLUMN IF NOT EXISTS PRODUCT_ID VARCHAR")
        cur.execute(readings_table_statement(schema))
        cur.execute(measurement_view_statement(schema))
        if df is None:
            print(f"Schema {DATABASE}.{schema} is ready (tables and V_MEASUREMENT). Start the server with:")
            print(f"  python scripts/run_dev.py --good-quality <code> --schema {schema}")
            return

        existing = []
        for p in pairs:
            cur.execute(f"SELECT COUNT(*) FROM {schema}.READINGS WHERE MACHINE_ID = %(m)s AND TAG = %(t)s",
                        {"m": p["MACHINE_ID"], "t": p["TAG"]})
            if cur.fetchone()[0]:
                existing.append((p["MACHINE_ID"], p["TAG"]))
        if existing and not replace:
            raise LoadError(f"{schema}.READINGS already has data for {existing}; use --replace to reload them")
        for m, t in existing:
            cur.execute(f"DELETE FROM {schema}.READINGS WHERE MACHINE_ID = %(m)s AND TAG = %(t)s", {"m": m, "t": t})

        for p in pairs:
            cur.execute(f"SELECT COUNT(*) FROM {schema}.DIM_PARAMETER WHERE MACHINE_ID = %(m)s AND TAG = %(t)s",
                        {"m": p["MACHINE_ID"], "t": p["TAG"]})
            if not cur.fetchone()[0]:
                cur.execute(f"INSERT INTO {schema}.DIM_PARAMETER (MACHINE_ID, TAG, UOM, TARGET) "
                            "VALUES (%(m)s, %(t)s, %(u)s, %(g)s)",
                            {"m": p["MACHINE_ID"], "t": p["TAG"], "u": uom, "g": target})

        rows = [{"m": r.MACHINE_ID, "t": r.TAG, "ts": r.TS.to_pydatetime(),
                 "v": None if pd.isna(r.VALUE) else float(r.VALUE), "q": int(r.QUALITY)}
                for r in df.itertuples(index=False)]
        for i in range(0, len(rows), CHUNK):
            cur.executemany(f"INSERT INTO {schema}.READINGS (MACHINE_ID, TAG, TS, VALUE, QUALITY) "
                            "VALUES (%(m)s, %(t)s, %(ts)s, %(v)s, %(q)s)", rows[i:i + CHUNK])

        print(f"Loaded {len(rows)} rows into {DATABASE}.{schema}.READINGS")
        cur.execute(f"SELECT PARAM_ID, MACHINE_ID, TAG, UOM, TARGET FROM {schema}.DIM_PARAMETER ORDER BY PARAM_ID")
        print("Parameters (use PARAM_ID in the routes):")
        for pid, m, t, u, g in cur.fetchall():
            print(f"  param_id={pid}  machine={m}  tag={t}  uom={u}  target={g}")
        cur.execute(f"SELECT MIN(TS), MAX(TS) FROM {schema}.READINGS")
        lo, hi = cur.fetchone()
        print(f"Readings span {lo} .. {hi} (UTC): use from/to that cover this range")
    finally:
        cur.close()
        conn.close()
        repo.close_pool()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("csv", nargs="?", help="readings CSV (omit with --init-only)")
    ap.add_argument("--init-only", action="store_true", help="only create the schema, tables and view")
    ap.add_argument("--schema", default="DEV")
    ap.add_argument("--replace", action="store_true", help="reload (MACHINE_ID, TAG) pairs that already have data")
    ap.add_argument("--uom", default=None, help="unit for NEWLY registered parameters")
    ap.add_argument("--target", type=float, default=None, help="TARGET for NEWLY registered parameters")
    a = ap.parse_args()
    if not a.csv and not a.init_only:
        ap.error("give a CSV file, or --init-only")
    try:
        load(None if a.init_only else a.csv, a.schema, a.replace, a.uom, a.target)
    except LoadError as e:
        sys.exit(f"error: {e}")


if __name__ == "__main__":
    main()
