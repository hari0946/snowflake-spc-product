from datetime import datetime

from app import executor
from app.db import repo
from app.errors import ParameterNotFound
from app.services.charts import Outcome
from app.services.measurements import load_inspections, load_measurements
from app.spc import advisor


async def recommend(param_id: int, kind: str, t_from: datetime, t_to: datetime, intent: str) -> Outcome:
    if (await repo.fetch_parameter(param_id)).row is None:
        raise ParameterNotFound(param_id)
    if kind == "attribute":
        loaded = await load_inspections(param_id, t_from, t_to)
    else:
        # No chart is involved, so subgroups are only those already present in the data (mode 'column').
        chart = {"PARAM_ID": param_id, "SUBGROUP_MODE": "column", "SUBGROUP_SIZE": None, "SUBGROUP_SECONDS": None}
        loaded = await load_measurements(chart, t_from, t_to)
    profile = await executor.run_light(advisor.build_data_profile, loaded.frame, intent)
    advice = await executor.run_light(advisor.advise, profile)
    return Outcome({"profile": profile, **advice}, loaded.query_ids[-1], loaded.counts)
