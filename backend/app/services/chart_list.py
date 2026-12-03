"""The list of configured charts, for a client to choose from. Read only; no chart is calculated here."""
from typing import Any

import pandas as pd

from app.db import repo
from app.spc import charts as chart_types

_SOURCES = {"measurements": "M", "inspections": "I", "events": "E"}
_ATTRIBUTE = ("p_chart", "np_chart", "c_chart", "u_chart", "laney", "zattr", "d_chart")      # drawn from V_INSPECTION
_EVENT = ("g_chart", "t_chart", "ccc")                                                      # drawn from FACT_EVENT


def source_of(code: str) -> str | None:
    ctype = chart_types.CHART_TYPES.get(code)
    if ctype is None:
        return None
    if any(getattr(ctype, flag, False) for flag in _EVENT):
        return "events"
    if any(getattr(ctype, flag, False) for flag in _ATTRIBUTE):
        return "inspections"
    return "measurements"


def _value(v: Any) -> Any:
    return None if v is None or (not isinstance(v, str) and pd.isna(v)) else v


def item(row: dict) -> dict:
    r = {k: _value(v) for k, v in row.items()}
    source = source_of(str(r["CHART_TYPE"]))
    prefix = _SOURCES.get(source)
    first = r.get(f"{prefix}_FIRST_AT") if prefix else None
    last = r.get(f"{prefix}_LAST_AT") if prefix else None
    text = lambda v: None if v is None else str(v)                                            # noqa: E731
    return {"chart_id": int(r["CHART_ID"]), "param_id": int(r["PARAM_ID"]), "tag": text(r["TAG"]), "machine_id": text(r["MACHINE_ID"]), "uom": text(r["UOM"]),
            "chart_type": str(r["CHART_TYPE"]), "subgroup_mode": text(r["SUBGROUP_MODE"]),
            "subgroup_size": None if r["SUBGROUP_SIZE"] is None else int(r["SUBGROUP_SIZE"]), "rule_set": text(r["RULE_SET"]),
            "chart_machine_id": text(r["CHART_MACHINE_ID"]), "chart_product_id": text(r["CHART_PRODUCT_ID"]),
            "is_active": None if r["IS_ACTIVE"] is None else bool(r["IS_ACTIVE"]), "has_frozen_limits": bool(r["N_FROZEN"]), "source": source,
            "first_at": None if first is None else pd.Timestamp(first).to_pydatetime(), "last_at": None if last is None else pd.Timestamp(last).to_pydatetime(),
            "n_rows": int(r.get(f"{prefix}_ROWS") or 0) if prefix else 0}


async def list_charts() -> tuple[list[dict], str]:
    res = await repo.fetch_chart_catalog()
    return [item(r) for r in res.frame.to_dict("records")], res.query_id
