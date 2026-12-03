"""The real FastAPI app on made-up in-memory data, for frontend development and browser tests.

    python -m tests.ui_fake_server [--port 8002]        (run from backend/)

NOTHING here touches Snowflake: the connection functions are replaced by one that raises. Whatever works against this server shows that the page and the
route logic fit together; it does NOT verify Snowflake SQL, schemas, roles or real data.
"""
import argparse

import numpy as np
import pandas as pd
from pytest import MonkeyPatch

from app.db import repo
from app.spc.constants import CONSTANTS_VERSION
from tests.fakes import FakeRepo, measurements_frame

# PARAM_ID -> (tag, uom, lsl, usl, target, {product: values})
_rng = np.random.default_rng(7)
DATA = {
    1: ("DEMO_FILL_WEIGHT", "g", 47.0, 53.0, 50.0, {"P1": list(np.round(_rng.normal(50, 0.8, 100), 3))}),
    2: ("DEMO_NO_SPEC_SKEWED", "s", None, None, None, {"P1": list(np.round(_rng.gamma(2.0, 1.5, 40) + 1, 3))}),
    3: ("DEMO_TWO_PRODUCTS", "mm", None, None, None, {"A": list(np.round(_rng.normal(10, 0.2, 12), 3)), "B": list(np.round(_rng.normal(12, 0.2, 11), 3))}),
    4: ("DEMO_SINGLE_READING", "mm", None, None, None, {"P1": [5.0]}),
    5: ("DEMO_NO_READINGS", "mm", None, None, None, {}),
}


def _frames(param_id):
    out = []
    for i, (product, values) in enumerate(DATA.get(param_id, (None,) * 5 + ({},))[5].items()):
        df = measurements_frame(values, first_id=1000 * param_id + 500 * i)
        df["PARAM_ID"], df["PRODUCT_ID"], df["MACHINE_ID"] = param_id, product, "M1"
        out.append(df)
    return pd.concat(out, ignore_index=True) if out else measurements_frame([])


def _select(param_id, from_ts, to_ts, machine_id=None, product_id=None):
    df = _frames(param_id)
    df = df[(df["MEASURED_AT"] >= pd.Timestamp(from_ts)) & (df["MEASURED_AT"] < pd.Timestamp(to_ts))]
    if machine_id is not None:
        df = df[df["MACHINE_ID"] == machine_id]
    if product_id is not None:
        df = df[df["PRODUCT_ID"] == product_id]
    return df.sort_values(["MEASURED_AT", "MEASUREMENT_ID"]).reset_index(drop=True)


async def fetch_measurements(param_id, from_ts, to_ts, machine_id=None, product_id=None, limit=None):
    df = _select(param_id, from_ts, to_ts, machine_id, product_id)
    return repo.FrameResult(df if limit is None else df.head(limit), "fake-measurements")


async def fetch_parameter(param_id):
    if param_id not in DATA:
        return repo.DictResult(None, "fake-parameter")
    tag, uom, lsl, usl, target, _ = DATA[param_id]
    return repo.DictResult({"PARAM_ID": param_id, "MACHINE_ID": "M1", "TAG": tag, "UOM": uom, "LSL": lsl, "USL": usl, "TARGET": target, "RESOLUTION": None, "IS_ONE_SIDED": False,
                            "IS_CONTROL_MATERIAL": False, "EXPECTED_DRIFT": False, "IS_CUSTOMER_CRITICAL": False}, "fake-parameter")


async def fetch_parameter_catalog():
    rows = []
    for pid, (tag, uom, *_rest, products) in DATA.items():
        df = _frames(pid)
        if not products:
            rows.append({"PARAM_ID": pid, "MACHINE_ID": "M1", "TAG": tag, "UOM": uom, "PRODUCT_ID": None, "FIRST_AT": pd.NaT, "LAST_AT": pd.NaT, "N_READINGS": np.nan})
        for product, g in df.groupby("PRODUCT_ID"):
            rows.append({"PARAM_ID": pid, "MACHINE_ID": "M1", "TAG": tag, "UOM": uom, "PRODUCT_ID": product, "FIRST_AT": g["MEASURED_AT"].min(),
                         "LAST_AT": g["MEASURED_AT"].max(), "N_READINGS": len(g)})
    return repo.FrameResult(pd.DataFrame(rows), "fake-catalog")


# made-up stored warnings of the demo machine, for the Warnings page. Nothing here is a real signal.
DEMO_SIGNALS = [
    {"SIGNAL_ID": 1, "CHART_ID": 1, "POINT_ID": 1020, "RULE_CODE": "beyond_limit", "SIDE": "above", "SEVERITY": "high", "LIMIT_ID": 1, "DETECTED_AT": pd.Timestamp("2026-01-01 00:20")},
    {"SIGNAL_ID": 2, "CHART_ID": 1, "POINT_ID": 1051, "RULE_CODE": "beyond_limit", "SIDE": "below", "SEVERITY": "medium", "LIMIT_ID": 1, "DETECTED_AT": pd.Timestamp("2026-01-01 00:51"),
     "STATUS": "in_action", "ACKNOWLEDGED_BY": "demo user", "CAUSE_CODE": "DEMO_CAUSE", "ACTION_TEXT": "made-up action for the demo"},
]
_SIGNAL_COLUMNS = repo._SIGNAL_COLS.split(", ")


async def fetch_charts_of_machine(machine_id):
    return repo.FrameResult(pd.DataFrame([{"CHART_ID": 1}] if machine_id == "M1" else [], columns=["CHART_ID"]), "fake-charts")


async def fetch_signals_of_charts(chart_ids, status=None):
    rows = [r for r in DEMO_SIGNALS if r["CHART_ID"] in chart_ids]
    if status == "open":
        rows = [r for r in rows if r.get("STATUS") in (None, "open")]
    elif status:
        rows = [r for r in rows if r.get("STATUS") == status]
    return repo.FrameResult(pd.DataFrame(rows, columns=_SIGNAL_COLUMNS), "fake-signals")


# one made-up chart of the demo parameter 1, with made-up frozen limits, for the Charts page
DEMO_CHART = {"CHART_ID": 1, "PARAM_ID": 1, "CHART_TYPE": "I_MR", "SUBGROUP_MODE": "column", "SUBGROUP_SIZE": None, "SUBGROUP_SECONDS": None, "RULE_SET": "WE",
              "BASELINE_FROM": pd.Timestamp("2026-01-01 00:00"), "BASELINE_TO": pd.Timestamp("2026-01-01 00:25"), "LAMBDA": None, "EWMA_L": None, "CUSUM_K": None, "CUSUM_H": None,
              "IS_ACTIVE": True, "IS_CRITICAL": False, "MACHINE_ID": None, "PRODUCT_ID": None}
DEMO_LIMIT = {"LIMIT_ID": 1, "CHART_ID": 1, "CL": 50.0, "UCL": 51.5, "LCL": 48.5, "SIGMA": 0.5, "SIGMA_METHOD": "mr", "N_POINTS": 25, "LIMIT_SOURCE": "phase1",
              "VALID_FROM": pd.Timestamp("2025-12-31"), "VALID_TO": None, "LOCKED_BY": "demo", "LOCKED_AT": pd.Timestamp("2025-12-31"), "CONSTANTS_VERSION": CONSTANTS_VERSION,
              "SOURCE_QUERY_ID": "demo", "BASELINE_FROM": None, "BASELINE_TO": None}


async def fetch_chart_catalog():
    df = _frames(1)
    row = {**{k: DEMO_CHART[k] for k in ("CHART_ID", "PARAM_ID", "CHART_TYPE", "SUBGROUP_MODE", "SUBGROUP_SIZE", "RULE_SET", "IS_ACTIVE")}, "CHART_MACHINE_ID": None,
           "CHART_PRODUCT_ID": None, "MACHINE_ID": "M1", "TAG": DATA[1][0], "UOM": DATA[1][1], "N_FROZEN": 1, "M_FIRST_AT": df["MEASURED_AT"].min(), "M_LAST_AT": df["MEASURED_AT"].max(),
           "M_ROWS": len(df), "I_FIRST_AT": pd.NaT, "I_LAST_AT": pd.NaT, "I_ROWS": None, "E_FIRST_AT": pd.NaT, "E_LAST_AT": pd.NaT, "E_ROWS": None}
    return repo.FrameResult(pd.DataFrame([row]), "fake-chart-list")


def _no_snowflake(*a, **k):
    raise RuntimeError("the UI fake server must never connect to Snowflake")


def install(mp: MonkeyPatch) -> None:
    FakeRepo(mp, values=[], chart=dict(DEMO_CHART), limits=[dict(DEMO_LIMIT)])
    for name in ("fetch_measurements", "fetch_parameter", "fetch_parameter_catalog", "fetch_charts_of_machine", "fetch_signals_of_charts", "fetch_chart_catalog"):
        mp.setattr(repo, name, globals()[name])
    for name in ("get_connection", "_get_pool"):
        mp.setattr(repo, name, _no_snowflake)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--port", type=int, default=8002)
    a = ap.parse_args()
    install(MonkeyPatch())
    import uvicorn

    from app.main import app
    print("IN-MEMORY TEST DATA ONLY - no Snowflake connection")
    uvicorn.run(app, host="127.0.0.1", port=a.port, log_level="warning")


if __name__ == "__main__":
    main()
