"""SPC logic sheet: request and response models."""
from typing import Annotated, Any, Literal

from pydantic import BaseModel, Field, StringConstraints

from app.models.schemas import UtcDatetime

Reason = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]


class NoticeOut(BaseModel):
    notice_id: int
    kind: str
    limit_id: int | None
    created_at: UtcDatetime | None
    created_by: str | None
    details: dict[str, Any]


class ExceptionOut(BaseModel):
    at: UtcDatetime | None
    actor: str | None
    role: str | None
    chart_id: str
    details: dict[str, Any]


class ChartStatusOut(BaseModel):
    chart_id: int | None = None
    status: Literal["in_control", "signal", "trial"] | None
    reason_code: str | None = None          # LIMITS_NOT_FROZEN: no status without frozen limits
    open_signals: int
    last_signal_at: UtcDatetime | None
    window_points: int
    notices: list[NoticeOut] = []         # BASELINE_CHANGED: baseline data changed after the freeze (the frozen limits are unchanged)


class LineStatusOut(BaseModel):
    line_id: str
    status: Literal["in_control", "signal", "trial"]
    open_signals: int
    last_signal_at: UtcDatetime | None
    charts: list[ChartStatusOut]


class ChartHealthOut(BaseModel):
    chart_id: int
    param_id: int
    chart_type: str
    health: Literal["healthy", "unhealthy", "not_checked"]
    reason: str
    open_warnings: int
    last_reading_at: UtcDatetime | None
    cpk: float | None = None
    cpk_note: str | None = None
    oee: float | None = None


class MachineHealthOut(BaseModel):
    line_id: str
    health: Literal["healthy", "unhealthy", "not_checked"]
    charts: list[ChartHealthOut]
    window_points: int
    max_reading_age_hours: int
    checked_at: UtcDatetime
    cpk: float | None = None          # the lowest Cpk among the machine's saved charts whose measurement has specification limits
    oee: float | None = None          # the lowest ESTIMATE among the machine's saved charts, worked out from the readings


class SignalCaseOut(BaseModel):
    signal_id: int
    chart_id: int
    point_id: str
    rule_code: str
    rule_codes: list[str]
    signal_ids: list[int] | None = None
    rule_name: str | None = None
    side: str | None
    severity: str | None
    status: Literal["open", "acknowledged", "in_action", "closed", "closed_no_cause"]
    is_overdue: bool = False
    escalation_level: int = 0            # 0 on time, 1 overdue, 2 overdue by 2x, 3 by 4x the service level (no notification is sent)
    detected_at: UtcDatetime | None
    acknowledged_by: str | None
    acknowledged_at: UtcDatetime | None
    cause_code: str | None
    action_text: str | None
    verification: str | None
    closed_by: str | None
    closed_at: UtcDatetime | None


class SignalAckIn(BaseModel):
    cause_code: str | None = Field(default=None, max_length=64)
    action_text: str | None = Field(default=None, max_length=1000)


class SignalCloseIn(BaseModel):
    cause_code: str | None = Field(default=None, max_length=64)
    action_text: str | None = Field(default=None, max_length=1000)
    verification: str | None = Field(default=None, max_length=1000)
    no_cause_found: bool = False


class ReactionMetricsOut(BaseModel):
    line_id: str
    open: int
    overdue: int
    median_minutes_to_ack: float | None
    median_hours_to_close: float | None
    pct_closed_with_cause: float | None


class ReactionPlanIn(BaseModel):
    steps: dict[str, list[str]] = Field(description="severity (high | medium | low) -> ordered step texts")


class ReactionPlanOut(BaseModel):
    chart_id: int
    steps: dict[str, list[str]]


class ActivateOut(BaseModel):
    chart_id: int
    is_active: bool
    plan_steps: int


class MixedSubgroupOut(BaseModel):
    subgroup_id: str
    reasons: list[str]


class SubgroupAuditOut(BaseModel):
    n_subgroups: int
    n_mixed: int
    mixed: list[MixedSubgroupOut]
    pct_mixed: float
    warnings: dict[str, list[str]]
    unverifiable: list[str]
    subgroups_excluded_from_rbar: list[str]
    max_span_s: float | None


class LimitVersionOut(BaseModel):
    limit_id: int
    state: Literal["trial", "frozen", "superseded"]
    cl: float
    ucl: float
    lcl: float
    sigma: float | None
    sigma_method: str | None
    n_points: int | None
    limit_source: str | None
    valid_from: UtcDatetime | None
    valid_to: UtcDatetime | None
    locked_by: str | None
    locked_at: UtcDatetime | None
    baseline_from: UtcDatetime | None
    baseline_to: UtcDatetime | None


class FreezeIn(BaseModel):
    """Optional body of POST .../limits/freeze: overrides are audited and need a reason."""
    force: bool = False
    force_unstable_baseline: bool = False
    acknowledge_autocorrelation: bool = False
    reason: str | None = Field(default=None, max_length=1000)


class ManualLimitsIn(BaseModel):
    mu0: float
    sigma0: float = Field(gt=0)
    justification: str = Field(min_length=10, max_length=1000)
    k: float = Field(default=3.0, gt=0)


class ManualLimitsOut(BaseModel):
    limit_id: int
    cl: float
    ucl: float
    lcl: float
    sigma: float | None
    limit_source: str
    justification: str


class ReviseIn(BaseModel):
    change_event_id: int | None = None
    justification: str = Field(min_length=20, max_length=2000)
    baseline_from: UtcDatetime
    baseline_to: UtcDatetime
    emergency_override: bool = False


class ReviseOut(BaseModel):
    revision_id: int
    status: Literal["approved", "pending_approval"]
    chart_id: int
    exception: bool
    n_points: int
    valid_from: UtcDatetime
    widened_after_signals: bool = False       # the new limits are wider than the old ones and signals exist: highlighted for review
    limit_id: int | None = None
    old_limit_id: int | None = None
    limit_status: str | None = None


class ApproveOut(BaseModel):
    revision_id: int
    status: str
    limit_id: int
    old_limit_id: int | None = None


class ResolutionOut(BaseModel):
    resolution_source: Literal["declared", "observed"] | None = None
    resolution_note: str | None = None
    note: str | None = None
    reason_code: str | None = None
    resolution_declared: float | None
    increment_observed: float | None
    n_distinct_ranges: int
    share_zero_ranges: float
    sigma_within: float
    increment_over_sigma: float | None
    status: Literal["adequate", "marginal", "inadequate"]
    warnings: list[str] = []


class StreamKeyOut(BaseModel):
    key: str
    n_levels: int
    f: float | None
    p_value: float | None
    between_share: float | None


class StreamCheckOut(BaseModel):
    keys: list[StreamKeyOut]
    rule_signals: dict[str, int]
    verdict: Literal["single_stream", "mixed", "cannot_check"]
    recommendation: str | None


class SampleSizeOut(BaseModel):
    model: Literal["binomial", "poisson"]
    rate: float
    n_min: float
    expected_count_min: float
    share_zero_samples: float
    status: Literal["adequate", "marginal", "inadequate"]
    recommended_n_for_lcl: int | None
    recommended_chart: str | None
    n_for_half_chance: int | None = None
    n_for_expected_5: int | None = None
    laney_suggested: bool = False
    dispersion_verdict: str | None = None


class RunsTestOut(BaseModel):
    runs: int
    expected: float
    direction: str
    p_value: float


class AdjustmentAuditOut(BaseModel):
    reason_code: str | None = None
    advisory: str | None = None
    adjustments: int
    unwarranted: int
    unwarranted_rate: float | None
    r1: float | None
    alternation_signals: int
    runs_test: RunsTestOut | None
    verdict: Literal["ok", "possible_tampering"] | None      # None: no adjustment recorded and too few points for any pattern test
    warnings: list[str]
    engineered_adjustments_excluded: int


class MsaStatusEntry(BaseModel):
    status: Literal["acceptable", "conditional", "unacceptable", "unknown", "expired"]
    basis: str
    pct_grr_tv: float | None
    pct_grr_tol: float | None
    ndc: int | None
    study_id: int | None
    study_date: str | None
    expired: bool
    part_range: float | None = None
    process_range: float | None = None
    warnings: list[str] = []


class MsaStatusOut(MsaStatusEntry):
    studies: list[MsaStatusEntry]
    study_kind: Literal["gauge_rr", "attribute_agreement"] = "gauge_rr"
    attribute_study_ids: list[int] = []


class SamplingFrequencyIn(BaseModel):
    chart_id: int | None = None
    design: dict[str, Any] | None = Field(default=None, description="{n, rules: [WE1, ...]} when no chart is given")
    shift_sigma: float | None = Field(default=None, gt=0)
    interval_s: int | None = Field(default=None, description="sampling interval in seconds; zero or negative -> 422 INVALID_INTERVAL")
    rate_per_h: float | None = Field(default=None, gt=0)


class IntervalRowOut(BaseModel):
    interval_s: float
    hours_to_detect: float
    units_before_detection: float | None


class ShiftRowOut(BaseModel):
    shift_sigma: float
    arl1: float
    hours_to_detect: float


class SamplingFrequencyOut(BaseModel):
    interval_s: float
    interval_source: Literal["given", "observed", "observed_p90"]
    arl0: float
    arl1: float
    hours_between_false_alarms: float
    hours_to_detect: float
    hours_to_detect_without_correction: float
    units_before_detection: float | None
    expected_nonconforming_units: float | None
    nonconforming_reason: str | None = None
    false_alarms_per_day: float
    table: list[IntervalRowOut]
    by_shift: list[ShiftRowOut]
    warnings: list[str]


class HistoryMeasurementOut(BaseModel):
    param_id: int
    tag: str
    product_id: str | None
    health: Literal["healthy", "unhealthy"]
    reason: str
    outside: int
    cl: float | None
    ucl: float | None
    lcl: float | None
    n_baseline: int
    n_new: int


class HistoryHealthOut(BaseModel):
    """Health from stored history: the new period compared with the base period. Not the live check."""
    line_id: str
    health: Literal["healthy", "unhealthy", "not_checked"]     # not_checked: the machine has no readings at all
    latest_reading_at: UtcDatetime | None
    base_from: UtcDatetime | None
    base_to: UtcDatetime | None
    new_from: UtcDatetime | None
    new_to: UtcDatetime | None
    measurements: list[HistoryMeasurementOut]
