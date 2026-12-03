from pydantic import BaseModel, Field

from app.models.schemas import UtcDatetime


class ExclusionIn(BaseModel):
    is_excluded: bool
    code: str | None = None            # reason code, e.g. BAD_BATCH (required to exclude)
    reason: str | None = None          # free text, at least 10 characters (400 REASON_REQUIRED otherwise)
    event_id: int | None = None        # linked FACT_EVENT (bulk exclusions need one)


class ExclusionOut(BaseModel):
    measurement_id: int
    is_excluded: bool
    reason: str
    code: str | None = None
    event_id: int | None = None
    excluded_by: str | None            # the X-User header; null when the exclusion was removed
    excluded_at: UtcDatetime | None
    baseline_notices: int = 0          # BASELINE_CHANGED notices stored on charts whose frozen baseline holds this reading
    signals_withdrawn: int = 0         # stored signals of this point, closed with the exclusion reason
    n_excluded_baseline: int | None = None
    audit: dict | None = None          # the audit entry written for this action


class ExclusionListItem(BaseModel):
    measurement_id: str
    measured_at: UtcDatetime
    value: float
    reason: str | None
    code: str | None
    event_id: int | None
    excluded_by: str | None
    excluded_at: UtcDatetime | None


class CorrectionIn(BaseModel):
    value: float                       # the corrected (new) reading; the original is kept in CTRL_MEASUREMENT_CORRECTION and in the audit table
    reason: str | None = None          # at least 10 characters (400 REASON_REQUIRED otherwise)


class CorrectionOut(BaseModel):
    measurement_id: int
    original_value: float
    value: float
    reason: str
    corrected_by: str
    corrected_at: UtcDatetime
    baseline_notices: int = 0
    audit: dict | None = None


class EventIn(BaseModel):
    machine_id: str
    event_type: str                    # e.g. CORRECTIVE_ACTION, CHANGEOVER, TOOL_CHANGE: the types that restart or split a chart
    started_at: UtcDatetime
    ended_at: UtcDatetime | None = None
    reason: str                        # at least 10 characters (400 REASON_REQUIRED otherwise); stored as FACT_EVENT.NOTE


class EventOut(BaseModel):
    event_id: int
    machine_id: str
    event_type: str
    started_at: UtcDatetime
    ended_at: UtcDatetime | None = None
    reason: str
    recorded_by: str
    audit: dict | None = None          # the audit entry written for this action


class BulkExclusionIn(BaseModel):
    measurement_ids: list[int] = Field(min_length=2, max_length=1000)
    code: str
    reason: str
    event_id: int


class BulkExclusionOut(BaseModel):
    n_excluded: int
    event_id: int
    code: str
    measurement_ids: list[int]
    signals_withdrawn: int
