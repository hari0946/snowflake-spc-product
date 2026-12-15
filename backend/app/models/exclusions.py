# Import the base class for data shapes and Field for rules about each value.
from pydantic import BaseModel, Field

# Import the shape of a UTC date and time.
from app.models.schemas import UtcDatetime


# Define the shape of the request that excludes or includes one reading.
class ExclusionIn(BaseModel):
    # Whether the reading is excluded.
    is_excluded: bool
    # The reason code, needed to exclude.
    code: str | None = None            # reason code, e.g. BAD_BATCH (required to exclude)
    # The reason text, at least 10 characters.
    reason: str | None = None          # free text, at least 10 characters (400 REASON_REQUIRED otherwise)
    # The linked event; bulk exclusions need one.
    event_id: int | None = None        # linked FACT_EVENT (bulk exclusions need one)


# Define the shape of the answer after an exclusion change.
class ExclusionOut(BaseModel):
    # The reading number.
    measurement_id: int
    # Whether the reading is excluded now.
    is_excluded: bool
    # The reason.
    reason: str
    # The reason code.
    code: str | None = None
    # The linked event.
    event_id: int | None = None
    # Who excluded it; empty when the exclusion was removed.
    excluded_by: str | None            # the X-User header; null when the exclusion was removed
    # When it was excluded.
    excluded_at: UtcDatetime | None
    # How many chart baselines were noticed to have changed.
    baseline_notices: int = 0          # BASELINE_CHANGED notices stored on charts whose frozen baseline holds this reading
    # How many stored signals of this point were closed.
    signals_withdrawn: int = 0         # stored signals of this point, closed with the exclusion reason
    # How many baseline readings are excluded in total.
    n_excluded_baseline: int | None = None
    # The audit trail entry written for this action.
    audit: dict | None = None          # the audit entry written for this action


# Define the shape of one item in the list of exclusions.
class ExclusionListItem(BaseModel):
    # The reading number.
    measurement_id: str
    # When the reading was measured.
    measured_at: UtcDatetime
    # The value of the reading.
    value: float
    # The reason.
    reason: str | None
    # The reason code.
    code: str | None
    # The linked event.
    event_id: int | None
    # Who excluded it.
    excluded_by: str | None
    # When it was excluded.
    excluded_at: UtcDatetime | None


# Define the shape of the request that corrects a reading.
class CorrectionIn(BaseModel):
    # The corrected value; the original is kept in a table and in the audit trail.
    value: float                       # the corrected (new) reading; the original is kept in CTRL_MEASUREMENT_CORRECTION and in the audit table
    # The reason, at least 10 characters.
    reason: str | None = None          # at least 10 characters (400 REASON_REQUIRED otherwise)


# Define the shape of the answer after a correction.
class CorrectionOut(BaseModel):
    # The reading number.
    measurement_id: int
    # The original value.
    original_value: float
    # The new value.
    value: float
    # The reason.
    reason: str
    # Who corrected it.
    corrected_by: str
    # When it was corrected.
    corrected_at: UtcDatetime
    # How many baselines were noticed to have changed.
    baseline_notices: int = 0
    # The audit trail entry written for this action.
    audit: dict | None = None


# Define the shape of the request that records an event.
class EventIn(BaseModel):
    # The machine.
    machine_id: str
    # The type of event, for example a changeover or tool change.
    event_type: str                    # e.g. CORRECTIVE_ACTION, CHANGEOVER, TOOL_CHANGE: the types that restart or split a chart
    # When the event started.
    started_at: UtcDatetime
    # When the event ended, if known.
    ended_at: UtcDatetime | None = None
    # The reason, at least 10 characters.
    reason: str                        # at least 10 characters (400 REASON_REQUIRED otherwise); stored as FACT_EVENT.NOTE


# Define the shape of the answer after an event was recorded.
class EventOut(BaseModel):
    # The event number.
    event_id: int
    # The machine.
    machine_id: str
    # The type of event.
    event_type: str
    # When it started.
    started_at: UtcDatetime
    # When it ended.
    ended_at: UtcDatetime | None = None
    # The reason.
    reason: str
    # Who recorded it.
    recorded_by: str
    # The audit trail entry written for this action.
    audit: dict | None = None          # the audit entry written for this action


# Define the shape of the request that excludes several readings.
class BulkExclusionIn(BaseModel):
    # The list of readings, from 2 to 1000.
    measurement_ids: list[int] = Field(min_length=2, max_length=1000)
    # The reason code.
    code: str
    # The reason.
    reason: str
    # The linked event.
    event_id: int


# Define the shape of the answer after a bulk exclusion.
class BulkExclusionOut(BaseModel):
    # How many readings were excluded.
    n_excluded: int
    # The linked event.
    event_id: int
    # The reason code.
    code: str
    # The readings that were excluded.
    measurement_ids: list[int]
    # How many stored signals were closed.
    signals_withdrawn: int
