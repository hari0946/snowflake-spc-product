# A note at the top: this file lists the configured charts; it is read only and calculates nothing.
"""The list of configured charts, for a client to choose from. Read only; no chart is calculated here."""
# Import Any, a type that means "any kind of value".
from typing import Any

# Import pandas, the table tool, under the short name pd.
import pandas as pd

# Import the database helper functions.
from app.db import repo
# Import the chart types, under the name chart_types.
from app.spc import charts as chart_types

# Say which short code stands for each source of data.
_SOURCES = {"measurements": "M", "inspections": "I", "events": "E"}
# List the chart types that are drawn from inspection counts.
_ATTRIBUTE = ("p_chart", "np_chart", "c_chart", "u_chart", "laney", "zattr", "d_chart")      # drawn from V_INSPECTION
# List the chart types that are drawn from event records.
_EVENT = ("g_chart", "t_chart", "ccc")                                                      # drawn from FACT_EVENT


# Define the function that tells where a chart type gets its data.
def source_of(code: str) -> str | None:
    # Look up the chart type by its code.
    ctype = chart_types.CHART_TYPES.get(code)
    # If the code is unknown, do the next line.
    if ctype is None:
        # Return nothing.
        return None
    # If the chart type is one of the event charts, do the next line.
    if any(getattr(ctype, flag, False) for flag in _EVENT):
        # Return "events".
        return "events"
    # If the chart type is one of the count charts, do the next line.
    if any(getattr(ctype, flag, False) for flag in _ATTRIBUTE):
        # Return "inspections".
        return "inspections"
    # Otherwise return "measurements".
    return "measurements"


# Define a helper that turns empty values into None.
def _value(v: Any) -> Any:
    # Return None for a missing value, otherwise return the value.
    return None if v is None or (not isinstance(v, str) and pd.isna(v)) else v


# Define the function that turns one database row into the item sent to the browser.
def item(row: dict) -> dict:
    # Clean every value of the row.
    r = {k: _value(v) for k, v in row.items()}
    # Find the source of data of the chart.
    source = source_of(str(r["CHART_TYPE"]))
    # Find the column prefix that belongs to this source.
    prefix = _SOURCES.get(source)
    # Take the time of the first reading from the row.
    first = r.get(f"{prefix}_FIRST_AT") if prefix else None
    # Take the time of the last reading from the row.
    last = r.get(f"{prefix}_LAST_AT") if prefix else None
    # Define a small helper that turns a value into text, or nothing.
    text = lambda v: None if v is None else str(v)                                            # noqa: E731
    # Start the item with the chart, parameter, tag, machine and unit.
    return {"chart_id": int(r["CHART_ID"]), "param_id": int(r["PARAM_ID"]), "tag": text(r["TAG"]), "machine_id": text(r["MACHINE_ID"]), "uom": text(r["UOM"]),
            # Add the chart type and the subgroup mode.
            "chart_type": str(r["CHART_TYPE"]), "subgroup_mode": text(r["SUBGROUP_MODE"]),
            # Add the subgroup size and the rule set.
            "subgroup_size": None if r["SUBGROUP_SIZE"] is None else int(r["SUBGROUP_SIZE"]), "rule_set": text(r["RULE_SET"]),
            # Add the machine and product the chart is for.
            "chart_machine_id": text(r["CHART_MACHINE_ID"]), "chart_product_id": text(r["CHART_PRODUCT_ID"]),
            # Add whether it is active, whether it has frozen limits and its source.
            "is_active": None if r["IS_ACTIVE"] is None else bool(r["IS_ACTIVE"]), "has_frozen_limits": bool(r["N_FROZEN"]), "source": source,
            # Add the first and last time as date and time values.
            "first_at": None if first is None else pd.Timestamp(first).to_pydatetime(), "last_at": None if last is None else pd.Timestamp(last).to_pydatetime(),
            # Add the number of rows.
            "n_rows": int(r.get(f"{prefix}_ROWS") or 0) if prefix else 0}


# Define the function that gives the list of charts.
async def list_charts() -> tuple[list[dict], str]:
    # Ask the database for the catalogue of charts.
    res = await repo.fetch_chart_catalog()
    # Return one item for each row, and the query id.
    return [item(r) for r in res.frame.to_dict("records")], res.query_id
