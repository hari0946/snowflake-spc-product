"""Start the API locally against the DEV schema, so Swagger (/docs) works on your uploaded data.

    python scripts/run_dev.py --good-quality 192 [--good-quality 0 ...] [--schema DEV] [--port 8001]

Sets, for this process only (your .env and the product code are not changed):
  SPC_SCHEMA   the dev schema in SPC_APP loaded by scripts/load_dev_data.py
  APP_CONFIG   {"GOOD_QUALITY_CODES": [...]}  (the warehouse comes from SNOWFLAKE_WAREHOUSE in .env)
Run from backend/.
"""
import argparse
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--good-quality", type=int, action="append", required=True,
                    help="QUALITY code(s) that count as good readings; repeat for several")
    ap.add_argument("--schema", default="DEV")
    ap.add_argument("--port", type=int, default=8001)
    ap.add_argument("--max-rows", type=int, default=200_000)
    a = ap.parse_args()

    os.environ["SPC_SCHEMA"] = a.schema.upper()
    os.environ["APP_CONFIG"] = json.dumps({"GOOD_QUALITY_CODES": a.good_quality, "MAX_ROWS": a.max_rows})
    import uvicorn

    print(f"Swagger: http://127.0.0.1:{a.port}/docs   (schema SPC_APP.{os.environ['SPC_SCHEMA']}, "
          f"good quality codes {a.good_quality})")
    uvicorn.run("app.main:app", host="127.0.0.1", port=a.port)


if __name__ == "__main__":
    main()
