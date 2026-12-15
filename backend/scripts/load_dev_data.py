# Describe what this script does: it loads a readings CSV into the DEV schema.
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
# Import argparse to read options typed on the command line.
import argparse
# Import re for text pattern matching.
import re
# Import sys to stop the script and to change the search path.
import sys
# Import Path to work with file paths.
from pathlib import Path

# Import pandas to work with tables of data.
import pandas as pd

# Add the backend folder to the search path so the app code can be imported.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

# Import the database helper module.
from app.db import repo
# Import the CSV reader and its error type.
from app.services.csv_readings import CsvError, parse_readings_csv

# Name the only database this script may touch.
DATABASE = "SPC_APP"
# Work out the root folder of the project.
ROOT = Path(__file__).resolve().parents[2]
# Point to the setup script that holds the table definitions.
SETUP_SCRIPT = ROOT / "app" / "setup_script.sql"
# List the schema names that must never be used.
FORBIDDEN_SCHEMAS = {"CORE", "PUBLIC", "INFORMATION_SCHEMA"}
# Set how many rows are inserted in one go.
CHUNK = 5000


# Define an error type for problems in this script.
class LoadError(Exception):
    # Give it no extra behaviour.
    pass


# Define a function that checks a schema name.
def validate_schema(name: str) -> str:
    # Clean the name and make it capital letters.
    s = name.strip().upper()
    # Check whether the name has anything other than letters, digits and underscores.
    if not re.fullmatch(r"[A-Z][A-Z0-9_]{0,63}", s):
        # If so, stop with an error.
        raise LoadError(f"invalid schema name {name!r}: use letters, digits and underscore")
    # Check whether the name is one that is not allowed.
    if s in FORBIDDEN_SCHEMAS:
        # If so, stop with an error.
        raise LoadError(f"schema {s} is not allowed for dev data")
    # Return the clean name.
    return s


# Define a function that reads the readings CSV file.
def read_readings_csv(path: str | Path) -> pd.DataFrame:
    # Start a block to catch CSV errors.
    try:
        # Read and check the file, then return its rows.
        return parse_readings_csv(Path(path).read_bytes())
    # If the file has a problem, handle the error.
    except CsvError as e:
        # Stop with an error that carries the reason.
        raise LoadError(e.detail) from None


# Define a function that builds the statements that create the app tables.
def app_table_statements(schema: str) -> list[str]:
    # Explain that the statements come from the setup script.
    """CREATE TABLE IF NOT EXISTS ... for every app-owned table, taken from the Native App setup script."""
    # Read the setup script.
    text = SETUP_SCRIPT.read_text()
    # Find every create-table statement in it.
    stmts = re.findall(r"CREATE TABLE IF NOT EXISTS CORE\.\w+ \(.*?\n\);", text, flags=re.S)
    # Check whether fewer than 12 tables were found.
    if len(stmts) < 12:
        # If so, stop with an error.
        raise LoadError(f"expected 12 app tables in {SETUP_SCRIPT.name}, found {len(stmts)}")
    # Return the statements, pointed at the chosen schema.
    return [s.rstrip(";").replace("CORE.", f"{schema}.") for s in stmts]


# Define a function that builds the statements that add later columns.
def app_alter_statements(schema: str) -> list[str]:
    # Explain what the statements are for.
    """ALTER TABLE ... ADD COLUMN IF NOT EXISTS for the columns added after the first release (so an older dev schema is brought up to date)."""
    # Read the setup script.
    text = SETUP_SCRIPT.read_text()
    # Find every add-column statement and return it, pointed at the chosen schema.
    return [s.rstrip(";").replace("CORE.", f"{schema}.") for s in re.findall(r"ALTER TABLE CORE\.\w+ ADD COLUMN IF NOT EXISTS [^;]+;", text)]


# Define a function that builds the statement for the readings table.
def readings_table_statement(schema: str) -> str:
    # Return a statement that creates the readings table with its first columns.
    return (f"CREATE TABLE IF NOT EXISTS {schema}.READINGS (MACHINE_ID VARCHAR, TAG VARCHAR, "
            # Add the remaining columns.
            "TS TIMESTAMP_NTZ, VALUE NUMBER(18,6), QUALITY NUMBER)")


# Define a function that builds the statement for the measurement view.
def measurement_view_statement(schema: str) -> str:
    # Explain that it copies the view from the setup script.
    """The combined V_MEASUREMENT (customer READINGS + UPLOADED_READINGS) exactly as the Native App callback
    creates it, with the READINGS reference pointed at the local READINGS table."""
    # Read the setup script.
    text = SETUP_SCRIPT.read_text()
    # Find every definition of the measurement view.
    variants = [m.group(1) for m in re.finditer(r"(CREATE OR REPLACE VIEW CORE\.V_MEASUREMENT AS[^;]*?)'?;", text, flags=re.S)]
    # Keep only the one that joins customer readings with uploads.
    combined = [v for v in variants if "UNION ALL" in v]
    # Check whether none was found.
    if not combined:
        # If so, stop with an error.
        raise LoadError("combined V_MEASUREMENT definition not found in setup_script.sql")
    # Return it, pointed at the local readings table and the chosen schema.
    return combined[0].replace("reference(''READINGS'')", f"{schema}.READINGS").replace("CORE.", f"{schema}.")


# Define the function that loads the data.
def load(path: str | None, schema: str, replace: bool, uom: str | None, target: float | None) -> None:
    # Check the schema name.
    schema = validate_schema(schema)
    # Read the CSV file, or use none if no file was given.
    df = read_readings_csv(path) if path else None
    # Collect each machine and tag pair in the file.
    pairs = df[["MACHINE_ID", "TAG"]].drop_duplicates().to_dict("records") if df is not None else []

    # Open a database connection without choosing a database.
    conn = repo.get_connection(with_database=False)
    # Create a cursor to run commands.
    cur = conn.cursor()
    # Start a block that always closes the connection at the end.
    try:
        # Switch to the allowed database.
        cur.execute(f"USE DATABASE {DATABASE}")
        # Ask which database is now in use.
        cur.execute("SELECT CURRENT_DATABASE()")
        # Check that it is the allowed one.
        if cur.fetchone()[0] != DATABASE:
            # If not, stop with an error.
            raise LoadError(f"refusing to run outside {DATABASE}")
        # Create the schema if it does not exist yet.
        cur.execute(f"CREATE SCHEMA IF NOT EXISTS {schema}")
        # Loop over the create-table statements.
        for stmt in app_table_statements(schema):
            # Run each one.
            cur.execute(stmt)
        # Loop over the add-column statements.
        for stmt in app_alter_statements(schema):
            # Run each one.
            cur.execute(stmt)
        # older dev schemas were created without PRODUCT_ID
        # Add the product column to the uploaded readings table if it is missing.
        cur.execute(f"ALTER TABLE {schema}.UPLOADED_READINGS ADD COLUMN IF NOT EXISTS PRODUCT_ID VARCHAR")
        # Create the readings table if it is missing.
        cur.execute(readings_table_statement(schema))
        # Create the measurement view.
        cur.execute(measurement_view_statement(schema))
        # Check whether there is no file to load.
        if df is None:
            # If so, print that the schema is ready.
            print(f"Schema {DATABASE}.{schema} is ready (tables and V_MEASUREMENT). Start the server with:")
            # Print how to start the server.
            print(f"  python scripts/run_dev.py --good-quality <code> --schema {schema}")
            # Stop here.
            return

        # Start an empty list of pairs that already have data.
        existing = []
        # Loop over each machine and tag pair.
        for p in pairs:
            # Count the rows that already exist for the pair.
            cur.execute(f"SELECT COUNT(*) FROM {schema}.READINGS WHERE MACHINE_ID = %(m)s AND TAG = %(t)s",
                        # Pass the machine and tag as values.
                        {"m": p["MACHINE_ID"], "t": p["TAG"]})
            # Check whether any rows exist.
            if cur.fetchone()[0]:
                # If so, remember the pair.
                existing.append((p["MACHINE_ID"], p["TAG"]))
        # Check whether data exists and replacing was not asked for.
        if existing and not replace:
            # If so, stop with an error.
            raise LoadError(f"{schema}.READINGS already has data for {existing}; use --replace to reload them")
        # Loop over the pairs that will be replaced.
        for m, t in existing:
            # Delete their old rows.
            cur.execute(f"DELETE FROM {schema}.READINGS WHERE MACHINE_ID = %(m)s AND TAG = %(t)s", {"m": m, "t": t})

        # Loop over each pair again.
        for p in pairs:
            # Count how many parameters already exist for it.
            cur.execute(f"SELECT COUNT(*) FROM {schema}.DIM_PARAMETER WHERE MACHINE_ID = %(m)s AND TAG = %(t)s",
                        # Pass the machine and tag as values.
                        {"m": p["MACHINE_ID"], "t": p["TAG"]})
            # Check whether it does not exist yet.
            if not cur.fetchone()[0]:
                # If so, add it to the parameter table with its unit and target.
                cur.execute(f"INSERT INTO {schema}.DIM_PARAMETER (MACHINE_ID, TAG, UOM, TARGET) "
                            # Name the values to insert.
                            "VALUES (%(m)s, %(t)s, %(u)s, %(g)s)",
                            # Pass the machine, tag, unit and target.
                            {"m": p["MACHINE_ID"], "t": p["TAG"], "u": uom, "g": target})

        # Turn each row of the file into a dictionary of values.
        rows = [{"m": r.MACHINE_ID, "t": r.TAG, "ts": r.TS.to_pydatetime(),
                 # Turn a missing value into none, and the quality into a whole number.
                 "v": None if pd.isna(r.VALUE) else float(r.VALUE), "q": int(r.QUALITY)}
                # Do this for every row of the file.
                for r in df.itertuples(index=False)]
        # Loop over the rows in chunks.
        for i in range(0, len(rows), CHUNK):
            # Insert one chunk of rows into the readings table.
            cur.executemany(f"INSERT INTO {schema}.READINGS (MACHINE_ID, TAG, TS, VALUE, QUALITY) "
                            # Name the values to insert, then pass the chunk.
                            "VALUES (%(m)s, %(t)s, %(ts)s, %(v)s, %(q)s)", rows[i:i + CHUNK])

        # Print how many rows were loaded.
        print(f"Loaded {len(rows)} rows into {DATABASE}.{schema}.READINGS")
        # Ask for the list of parameters.
        cur.execute(f"SELECT PARAM_ID, MACHINE_ID, TAG, UOM, TARGET FROM {schema}.DIM_PARAMETER ORDER BY PARAM_ID")
        # Print the heading of the list.
        print("Parameters (use PARAM_ID in the routes):")
        # Loop over the parameters.
        for pid, m, t, u, g in cur.fetchall():
            # Print each parameter with its id, machine, tag, unit and target.
            print(f"  param_id={pid}  machine={m}  tag={t}  uom={u}  target={g}")
        # Ask for the first and last reading time.
        cur.execute(f"SELECT MIN(TS), MAX(TS) FROM {schema}.READINGS")
        # Read those two times.
        lo, hi = cur.fetchone()
        # Print them so that the user knows which dates to use.
        print(f"Readings span {lo} .. {hi} (UTC): use from/to that cover this range")
    # Whatever happens, do the next lines.
    finally:
        # Close the cursor.
        cur.close()
        # Close the connection.
        conn.close()
        # Close the pool of connections.
        repo.close_pool()


# Define the main function.
def main() -> None:
    # Create the reader of command line options.
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    # Add the optional file name option.
    ap.add_argument("csv", nargs="?", help="readings CSV (omit with --init-only)")
    # Add the option that only creates the schema.
    ap.add_argument("--init-only", action="store_true", help="only create the schema, tables and view")
    # Add the schema option, with DEV as the default.
    ap.add_argument("--schema", default="DEV")
    # Add the option that replaces data that already exists.
    ap.add_argument("--replace", action="store_true", help="reload (MACHINE_ID, TAG) pairs that already have data")
    # Add the option for the unit of new parameters.
    ap.add_argument("--uom", default=None, help="unit for NEWLY registered parameters")
    # Add the option for the target of new parameters.
    ap.add_argument("--target", type=float, default=None, help="TARGET for NEWLY registered parameters")
    # Read the options that the user typed.
    a = ap.parse_args()
    # Check whether neither a file nor the init-only option was given.
    if not a.csv and not a.init_only:
        # If so, show an error message.
        ap.error("give a CSV file, or --init-only")
    # Start a block to catch errors from loading.
    try:
        # Load the data with the chosen options.
        load(None if a.init_only else a.csv, a.schema, a.replace, a.uom, a.target)
    # If loading failed, handle the error.
    except LoadError as e:
        # Stop and print the reason.
        sys.exit(f"error: {e}")


# Check whether this file is run directly, and not imported.
if __name__ == "__main__":
    # If so, run main.
    main()
