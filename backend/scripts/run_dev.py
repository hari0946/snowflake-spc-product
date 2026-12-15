# Describe what this script does: it starts the app locally against the DEV schema.
"""Start the API locally against the DEV schema, so Swagger (/docs) works on your uploaded data.

    python scripts/run_dev.py --good-quality 192 [--good-quality 0 ...] [--schema DEV] [--port 8001]

Sets, for this process only (your .env and the product code are not changed):
  SPC_SCHEMA   the dev schema in SPC_APP loaded by scripts/load_dev_data.py
  APP_CONFIG   {"GOOD_QUALITY_CODES": [...]}  (the warehouse comes from SNOWFLAKE_WAREHOUSE in .env)
Run from backend/.
"""
# Import argparse to read options typed on the command line.
import argparse
# Import json to turn settings into text.
import json
# Import os to set environment variables.
import os
# Import sys to change the search path.
import sys
# Import Path to work with file paths.
from pathlib import Path

# Add the backend folder to the search path so the app code can be imported.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


# Define the main function.
def main() -> None:
    # Create the reader of command line options.
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    # Add the required option for the quality codes that count as good.
    ap.add_argument("--good-quality", type=int, action="append", required=True,
                    # Explain the option, which can be repeated.
                    help="QUALITY code(s) that count as good readings; repeat for several")
    # Add the schema option, with DEV as the default.
    ap.add_argument("--schema", default="DEV")
    # Add the port option, with 8001 as the default.
    ap.add_argument("--port", type=int, default=8001)
    # Add the maximum rows option, with 200,000 as the default.
    ap.add_argument("--max-rows", type=int, default=200_000)
    # Read the options that the user typed.
    a = ap.parse_args()

    # Set the schema as an environment variable, for this process only.
    os.environ["SPC_SCHEMA"] = a.schema.upper()
    # Set the app settings as an environment variable, for this process only.
    os.environ["APP_CONFIG"] = json.dumps({"GOOD_QUALITY_CODES": a.good_quality, "MAX_ROWS": a.max_rows})
    # Import uvicorn, the program that serves the app.
    import uvicorn

    # Print the address of the interactive docs page.
    print(f"Swagger: http://127.0.0.1:{a.port}/docs   (schema SPC_APP.{os.environ['SPC_SCHEMA']}, "
          # Add the schema and the good quality codes to the message.
          f"good quality codes {a.good_quality})")
    # Start the server on the local machine at the chosen port.
    uvicorn.run("app.main:app", host="127.0.0.1", port=a.port)


# Check whether this file is run directly, and not imported.
if __name__ == "__main__":
    # If so, run main.
    main()
