"""Standard fetch: repository -> pure cleaning/subgrouping in the threadpool."""
from dataclasses import dataclass
from datetime import datetime
from typing import Any, Mapping

import pandas as pd

from app import appconfig, executor
from app.db import repo
from app.errors import WindowTooLarge
from app.spc.prepare import PrepareCounts, prepare_measurements


@dataclass(frozen=True)
class MeasurementsResult:
    frame: pd.DataFrame
    counts: PrepareCounts
    query_ids: list[str]

    @property
    def measurements_query_id(self) -> str:
        """Query id of the V_MEASUREMENT fetch (the first statement)."""
        return self.query_ids[0]


async def load_measurements(
    chart: Mapping[str, Any],
    t_from: datetime,
    t_to: datetime,
    machine_id: Any = None,
    product_id: Any = None,
    apply_exclusions: bool = True,
) -> MeasurementsResult:
    """`chart` is a CTRL_CHART_CONFIG row (repo.fetch_chart(...).row). apply_exclusions=False keeps the points listed in
    CTRL_EXCLUSION (Phase I: they are only excluded when they fall beyond the limits); bad-quality and NULL readings are
    still dropped."""
    cfg = appconfig.get_app_config()
    qids: list[str] = []
    param_id = chart["PARAM_ID"]
    own = lambda k: None if chart.get(k) is None or (not isinstance(chart.get(k), str) and pd.isna(chart.get(k))) else chart.get(k)       # noqa: E731  the chart's own stream
    machine_id = machine_id if machine_id is not None else own("MACHINE_ID")
    product_id = product_id if product_id is not None else own("PRODUCT_ID")

    # Fetch one extra row so an oversized window is detected without any SQL COUNT.
    rows = await repo.fetch_measurements(param_id, t_from, t_to, machine_id, product_id, cfg.max_rows + 1)
    qids.append(rows.query_id)
    if len(rows.frame) > cfg.max_rows:
        raise WindowTooLarge(cfg.max_rows)

    corr = await repo.select_corrections(param_id, t_from, t_to, machine_id, product_id)         # a corrected reading is read with its corrected value
    qids.append(corr.query_id)
    if len(corr.frame):
        new = dict(zip(corr.frame["MEASUREMENT_ID"].astype("int64"), corr.frame["NEW_VALUE"].astype("float64")))
        rows = repo.FrameResult(rows.frame.assign(VALUE=[new.get(int(i), v) for i, v in zip(rows.frame["MEASUREMENT_ID"], rows.frame["VALUE"])]), rows.query_id)
    if apply_exclusions:
        excl = await repo.select_exclusion_ids(param_id, t_from, t_to, machine_id, product_id)
        qids.append(excl.query_id)
        excluded_ids = excl.frame["MEASUREMENT_ID"].tolist()
    else:
        excluded_ids = []

    size = chart.get("SUBGROUP_SIZE")
    seconds = chart.get("SUBGROUP_SECONDS")
    prepared = await executor.run_light(
        prepare_measurements,
        rows.frame,
        cfg.good_quality_codes,
        excluded_ids,
        chart["SUBGROUP_MODE"],
        None if size is None or pd.isna(size) else int(size),
        None if seconds is None or pd.isna(seconds) else float(seconds),
    )
    return MeasurementsResult(prepared.frame, prepared.counts, qids)


@dataclass(frozen=True)
class InspectionsResult:
    frame: pd.DataFrame
    counts: PrepareCounts
    query_ids: list[str]


async def load_inspections(param_id: Any, t_from: datetime, t_to: datetime) -> InspectionsResult:
    """V_INSPECTION rows of a parameter in [t_from, t_to). No cleaning rules exist for inspections yet,
    so rows are returned as fetched (counts: all used, none excluded)."""
    cfg = appconfig.get_app_config()
    res = await repo.fetch_inspections(param_id, t_from, t_to, cfg.max_rows + 1)
    if len(res.frame) > cfg.max_rows:
        raise WindowTooLarge(cfg.max_rows)
    n = len(res.frame)
    return InspectionsResult(res.frame, PrepareCounts(n, 0, 0, n, 0, 0), [res.query_id])
