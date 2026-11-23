"""One-time setup: creates the NEW SPC_APP database/schema/tables (local dev only).

Refuses to run if the database already exists, so it can never touch an existing database.
Connects through app.db.repo (the only module allowed to import snowflake.connector).
Run from backend/:  python scripts/init_db.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.config import get_settings
from app.db import repo


def main() -> None:
    s = get_settings()
    conn = repo.get_connection(with_database=False)
    cur = conn.cursor()
    try:
        cur.execute("SHOW DATABASES")
        existing = {row[1].upper() for row in cur.fetchall()}
        print("Existing databases (untouched):", ", ".join(sorted(existing)))
        if s.spc_database.upper() in existing:
            sys.exit(f"{s.spc_database} already exists - aborting without changes.")
        sql = (Path(__file__).resolve().parents[1] / "sql" / "001_schema.sql").read_text()
        for stmt in [p.strip() for p in sql.split(";") if p.strip()]:
            cur.execute(stmt)
        print("Done.")
    finally:
        cur.close()
        conn.close()


if __name__ == "__main__":
    main()
