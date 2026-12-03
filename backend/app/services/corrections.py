"""Data-entry corrections: a new value is stored beside the original (never an edit of the reading), with the original kept on the correction row and in the audit table."""
import math
from datetime import datetime, timezone

from app.db import repo
from app.errors import InvalidInput, MeasurementNotFound, ReasonRequired
from app.services.charts import Outcome


async def correct_measurement(measurement_id: int, value: float, reason: str | None, user: str) -> Outcome:
    if not (reason and len(reason.strip()) >= 10):
        raise ReasonRequired("A reason of at least 10 characters is required")
    if not math.isfinite(value):
        raise InvalidInput("the corrected value must be a finite number")
    m = (await repo.fetch_measurement(measurement_id)).row
    if m is None:
        raise MeasurementNotFound(measurement_id)
    at = datetime.now(timezone.utc)
    original = float(m["VALUE"])                         # V_MEASUREMENT keeps the value as it was entered
    res = await repo.insert_correction(measurement_id, original, float(value), reason.strip(), user, at)
    from app.services import logic as lsvc
    notices = await lsvc.note_baseline_change(m["PARAM_ID"], m["MEASURED_AT"], measurement_id, user, False, action="corrected")
    return Outcome({"measurement_id": measurement_id, "original_value": original, "value": float(value), "reason": reason.strip(), "corrected_by": user, "corrected_at": at,
                    "baseline_notices": notices}, res.query_id)
