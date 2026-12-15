# A note at the top: a correction is stored next to the original reading; the original is never changed.
"""Data-entry corrections: a new value is stored beside the original (never an edit of the reading), with the original kept on the correction row and in the audit table."""
# Import math, used to check that the new value is a real number.
import math
# Import datetime and timezone to read the current time in UTC.
from datetime import datetime, timezone

# Import the database helper functions.
from app.db import repo
# Import the errors that can be raised.
from app.errors import InvalidInput, MeasurementNotFound, ReasonRequired
# Import the shape of a service answer.
from app.services.charts import Outcome


# Define the function that corrects one measurement.
async def correct_measurement(measurement_id: int, value: float, reason: str | None, user: str) -> Outcome:
    # If the reason is missing or shorter than 10 characters, do the next line.
    if not (reason and len(reason.strip()) >= 10):
        # Refuse with an error asking for a reason.
        raise ReasonRequired("A reason of at least 10 characters is required")
    # If the new value is not a real number, do the next line.
    if not math.isfinite(value):
        # Refuse with an error saying the value must be a finite number.
        raise InvalidInput("the corrected value must be a finite number")
    # Read the measurement from the database.
    m = (await repo.fetch_measurement(measurement_id)).row
    # If the measurement does not exist, do the next line.
    if m is None:
        # Refuse with an error saying it was not found.
        raise MeasurementNotFound(measurement_id)
    # Read the current time in UTC.
    at = datetime.now(timezone.utc)
    # Take the original value, as it was entered.
    original = float(m["VALUE"])                         # V_MEASUREMENT keeps the value as it was entered
    # Save the correction in the database with the original, the new value, the reason, the user and the time.
    res = await repo.insert_correction(measurement_id, original, float(value), reason.strip(), user, at)
    # Import the logic service here, only when needed.
    from app.services import logic as lsvc
    # Tell the logic service that the baseline data changed.
    notices = await lsvc.note_baseline_change(m["PARAM_ID"], m["MEASURED_AT"], measurement_id, user, False, action="corrected")
    # Return the details of the correction.
    return Outcome({"measurement_id": measurement_id, "original_value": original, "value": float(value), "reason": reason.strip(), "corrected_by": user, "corrected_at": at,
                    # Add the baseline notices and the query id.
                    "baseline_notices": notices}, res.query_id)
