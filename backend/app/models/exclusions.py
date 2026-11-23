from pydantic import BaseModel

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
