# A note at the top: this file reads readings from the database and then cleans and groups them.
"""Standard fetch: repository -> pure cleaning/subgrouping in the threadpool."""
# Import dataclass, a shortcut to make a simple class that holds data.
from dataclasses import dataclass
# Import datetime, the type for dates and times.
from datetime import datetime
# Import the types for any value and for lookups.
from typing import Any, Mapping

# Import pandas, the table tool, under the short name pd.
import pandas as pd

# Import the app settings and the executor that runs calculations.
from app import appconfig, executor
# Import the database helper functions.
from app.db import repo
# Import the error used when a window holds too many rows.
from app.errors import WindowTooLarge
# Import the counts type and the cleaning function.
from app.spc.prepare import PrepareCounts, prepare_measurements


# Make the next class a dataclass that cannot be changed after it is created.
@dataclass(frozen=True)
# Define the result of loading readings.
class MeasurementsResult:
    # The table of readings.
    frame: pd.DataFrame
    # The counts of readings used, excluded and empty.
    counts: PrepareCounts
    # The ids of the database queries that were run.
    query_ids: list[str]

    # Make the next function readable like a value.
    @property
    # Define the function that gives the id of the first query.
    def measurements_query_id(self) -> str:
        # A description of what it returns.
        """Query id of the V_MEASUREMENT fetch (the first statement)."""
        # Return the first id.
        return self.query_ids[0]


# Define the function that loads readings of a chart.
async def load_measurements(
    # The chart settings row.
    chart: Mapping[str, Any],
    # The start of the time window.
    t_from: datetime,
    # The end of the time window.
    t_to: datetime,
    # The machine, if any.
    machine_id: Any = None,
    # The product, if any.
    product_id: Any = None,
    # Whether excluded readings are removed; the default is yes.
    apply_exclusions: bool = True,
# The function returns a result.
) -> MeasurementsResult:
    # A description of the inputs.
    """`chart` is a CTRL_CHART_CONFIG row (repo.fetch_chart(...).row). apply_exclusions=False keeps the points listed in
    CTRL_EXCLUSION (Phase I: they are only excluded when they fall beyond the limits); bad-quality and NULL readings are
    still dropped."""
    # Read the app settings.
    cfg = appconfig.get_app_config()
    # Make a list for the query ids.
    qids: list[str] = []
    # Take the parameter of the chart.
    param_id = chart["PARAM_ID"]
    # Define a helper that reads a setting of the chart, or nothing if it is empty.
    own = lambda k: None if chart.get(k) is None or (not isinstance(chart.get(k), str) and pd.isna(chart.get(k))) else chart.get(k)       # noqa: E731  the chart's own stream
    # Use the given machine, otherwise the chart's own machine.
    machine_id = machine_id if machine_id is not None else own("MACHINE_ID")
    # Use the given product, otherwise the chart's own product.
    product_id = product_id if product_id is not None else own("PRODUCT_ID")

    # Fetch one extra row so an oversized window is detected without any SQL COUNT.
    # Ask the database for the readings, one row more than the limit.
    rows = await repo.fetch_measurements(param_id, t_from, t_to, machine_id, product_id, cfg.max_rows + 1)
    # Remember the id of that query.
    qids.append(rows.query_id)
    # If there are more rows than the limit, do the next line.
    if len(rows.frame) > cfg.max_rows:
        # Raise an error saying the window is too large.
        raise WindowTooLarge(cfg.max_rows)

    # Ask the database for corrections of readings in the window.
    corr = await repo.select_corrections(param_id, t_from, t_to, machine_id, product_id)         # a corrected reading is read with its corrected value
    # Remember the id of that query.
    qids.append(corr.query_id)
    # If there are corrections, do the next lines.
    if len(corr.frame):
        # Make a table of the new value of each corrected reading.
        new = dict(zip(corr.frame["MEASUREMENT_ID"].astype("int64"), corr.frame["NEW_VALUE"].astype("float64")))
        # Replace the values of the corrected readings with their new values.
        rows = repo.FrameResult(rows.frame.assign(VALUE=[new.get(int(i), v) for i, v in zip(rows.frame["MEASUREMENT_ID"], rows.frame["VALUE"])]), rows.query_id)
    # If exclusions are applied, do the next lines.
    if apply_exclusions:
        # Ask the database for the excluded readings.
        excl = await repo.select_exclusion_ids(param_id, t_from, t_to, machine_id, product_id)
        # Remember the id of that query.
        qids.append(excl.query_id)
        # Make a list of their ids.
        excluded_ids = excl.frame["MEASUREMENT_ID"].tolist()
    # Otherwise do the next line.
    else:
        # Use an empty list of excluded readings.
        excluded_ids = []

    # Take the subgroup size of the chart.
    size = chart.get("SUBGROUP_SIZE")
    # Take the subgroup length in seconds of the chart.
    seconds = chart.get("SUBGROUP_SECONDS")
    # Clean and group the readings in a worker thread.
    prepared = await executor.run_light(
        # Use the cleaning function.
        prepare_measurements,
        # Give it the table of readings.
        rows.frame,
        # Give it the good quality codes.
        cfg.good_quality_codes,
        # Give it the excluded ids.
        excluded_ids,
        # Give it the subgroup mode.
        chart["SUBGROUP_MODE"],
        # Give it the subgroup size, or nothing.
        None if size is None or pd.isna(size) else int(size),
        # Give it the subgroup seconds, or nothing.
        None if seconds is None or pd.isna(seconds) else float(seconds),
    )
    # Return the cleaned readings, the counts and the query ids.
    return MeasurementsResult(prepared.frame, prepared.counts, qids)


# Make the next class a dataclass that cannot be changed after it is created.
@dataclass(frozen=True)
# Define the result of loading inspections.
class InspectionsResult:
    # The table of inspections.
    frame: pd.DataFrame
    # The counts of inspections.
    counts: PrepareCounts
    # The ids of the database queries that were run.
    query_ids: list[str]


# Define the function that loads the inspections of a parameter.
async def load_inspections(param_id: Any, t_from: datetime, t_to: datetime) -> InspectionsResult:
    # A description: rows are returned as fetched, since there are no cleaning rules yet.
    """V_INSPECTION rows of a parameter in [t_from, t_to). No cleaning rules exist for inspections yet,
    so rows are returned as fetched (counts: all used, none excluded)."""
    # Read the app settings.
    cfg = appconfig.get_app_config()
    # Ask the database for the inspections, one row more than the limit.
    res = await repo.fetch_inspections(param_id, t_from, t_to, cfg.max_rows + 1)
    # If there are more rows than the limit, do the next line.
    if len(res.frame) > cfg.max_rows:
        # Raise an error saying the window is too large.
        raise WindowTooLarge(cfg.max_rows)
    # Count the rows.
    n = len(res.frame)
    # Return the rows with counts that say all were used and none excluded.
    return InspectionsResult(res.frame, PrepareCounts(n, 0, 0, n, 0, 0), [res.query_id])
