# Describe what this script does: one-time setup of the new database.
"""One-time setup: creates the NEW SPC_APP database/schema/tables (local dev only).

Refuses to run if the database already exists, so it can never touch an existing database.
Connects through app.db.repo (the only module allowed to import snowflake.connector).
Run from backend/:  python scripts/init_db.py
"""
# Import sys to stop the script and to change the search path.
import sys
# Import Path to work with file paths.
from pathlib import Path

# Add the backend folder to the search path so the app code can be imported.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

# Import the function that reads the settings.
from app.config import get_settings
# Import the database helper module.
from app.db import repo


# Define the main function.
def main() -> None:
    # Read the settings.
    s = get_settings()
    # Open a database connection without choosing a database.
    conn = repo.get_connection(with_database=False)
    # Create a cursor to run commands.
    cur = conn.cursor()
    # Start a block that always closes the connection at the end.
    try:
        # Ask the database for the list of existing databases.
        cur.execute("SHOW DATABASES")
        # Collect their names in capital letters.
        existing = {row[1].upper() for row in cur.fetchall()}
        # Print the existing databases, which are not touched.
        print("Existing databases (untouched):", ", ".join(sorted(existing)))
        # Check whether the new database already exists.
        if s.spc_database.upper() in existing:
            # If so, stop without changing anything.
            sys.exit(f"{s.spc_database} already exists - aborting without changes.")
        # Read the setup SQL file.
        sql = (Path(__file__).resolve().parents[1] / "sql" / "001_schema.sql").read_text()
        # Split it into separate statements.
        for stmt in [p.strip() for p in sql.split(";") if p.strip()]:
            # Run each statement.
            cur.execute(stmt)
        # Print that the work is done.
        print("Done.")
    # Whatever happens, do the next lines.
    finally:
        # Close the cursor.
        cur.close()
        # Close the connection.
        conn.close()


# Check whether this file is run directly, and not imported.
if __name__ == "__main__":
    # If so, run main.
    main()
