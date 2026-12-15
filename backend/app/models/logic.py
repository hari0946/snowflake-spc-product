# Start of the file description: the request and answer shapes of the SPC logic sheet.
"""SPC logic sheet: request and response models."""
# Import types used to describe the allowed values.
from typing import Annotated, Any, Literal

# Import the base model class, the Field helper and a text rule helper.
from pydantic import BaseModel, Field, StringConstraints

# Import the UTC datetime type used for times.
from app.models.schemas import UtcDatetime

# Define a text type that is trimmed and must not be empty.
Reason = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]


# Define a notice about a chart.
class NoticeOut(BaseModel):
    # The notice id.
    notice_id: int
    # The kind of notice.
    kind: str
    # The limit it belongs to; it can be empty.
    limit_id: int | None
    # When it was created; it can be empty.
    created_at: UtcDatetime | None
    # Who created it; it can be empty.
    created_by: str | None
    # More details.
    details: dict[str, Any]


# Define one exception in the exceptions report.
class ExceptionOut(BaseModel):
    # When it happened.
    at: UtcDatetime | None
    # Who did it.
    actor: str | None
    # Their role.
    role: str | None
    # The chart it was done on.
    chart_id: str
    # More details.
    details: dict[str, Any]


# Define the status answer of one chart.
class ChartStatusOut(BaseModel):
    # The chart id, empty unless given.
    chart_id: int | None = None
    # The status: in control, signal or trial.
    status: Literal["in_control", "signal", "trial"] | None
    # The reason when there is no status, such as no frozen limits.
    reason_code: str | None = None          # LIMITS_NOT_FROZEN: no status without frozen limits
    # The number of open signals.
    open_signals: int
    # The time of the last signal.
    last_signal_at: UtcDatetime | None
    # The number of latest points looked at.
    window_points: int
    # Notices such as "baseline changed after the freeze".
    notices: list[NoticeOut] = []         # BASELINE_CHANGED: baseline data changed after the freeze (the frozen limits are unchanged)


# Define the status answer of one line.
class LineStatusOut(BaseModel):
    # The line id.
    line_id: str
    # The status: in control, signal or trial.
    status: Literal["in_control", "signal", "trial"]
    # The number of open signals.
    open_signals: int
    # The time of the last signal.
    last_signal_at: UtcDatetime | None
    # The status of each chart.
    charts: list[ChartStatusOut]


# Define the health of one chart.
class ChartHealthOut(BaseModel):
    # The chart id.
    chart_id: int
    # The parameter id.
    param_id: int
    # The chart type.
    chart_type: str
    # The health: healthy, unhealthy or not checked.
    health: Literal["healthy", "unhealthy", "not_checked"]
    # The reason for the health.
    reason: str
    # The number of open warnings.
    open_warnings: int
    # The time of the last reading.
    last_reading_at: UtcDatetime | None
    # The Cpk, empty unless given.
    cpk: float | None = None
    # A note about the Cpk, empty unless given.
    cpk_note: str | None = None
    # The OEE estimate, empty unless given.
    oee: float | None = None


# Define the health of a machine.
class MachineHealthOut(BaseModel):
    # The line id.
    line_id: str
    # The overall health.
    health: Literal["healthy", "unhealthy", "not_checked"]
    # The health of each chart.
    charts: list[ChartHealthOut]
    # The number of latest points looked at.
    window_points: int
    # The oldest a reading may be, in hours.
    max_reading_age_hours: int
    # When the check was made.
    checked_at: UtcDatetime
    # The lowest Cpk among the machine's charts.
    cpk: float | None = None          # the lowest Cpk among the machine's saved charts whose measurement has specification limits
    # The lowest OEE estimate among the machine's charts.
    oee: float | None = None          # the lowest ESTIMATE among the machine's saved charts, worked out from the readings


# Define one signal case.
class SignalCaseOut(BaseModel):
    # The signal id.
    signal_id: int
    # The chart id.
    chart_id: int
    # The point id.
    point_id: str
    # The rule code.
    rule_code: str
    # All rule codes on this point.
    rule_codes: list[str]
    # The ids of all signals on this point, empty unless given.
    signal_ids: list[int] | None = None
    # The rule name, empty unless given.
    rule_name: str | None = None
    # The side of the signal.
    side: str | None
    # The severity.
    severity: str | None
    # The status in the life cycle.
    status: Literal["open", "acknowledged", "in_action", "closed", "closed_no_cause"]
    # Whether it is overdue.
    is_overdue: bool = False
    # The escalation level; no notification is sent.
    escalation_level: int = 0            # 0 on time, 1 overdue, 2 overdue by 2x, 3 by 4x the service level (no notification is sent)
    # When it was detected.
    detected_at: UtcDatetime | None
    # Who acknowledged it.
    acknowledged_by: str | None
    # When it was acknowledged.
    acknowledged_at: UtcDatetime | None
    # The cause code.
    cause_code: str | None
    # The action text.
    action_text: str | None
    # The verification text.
    verification: str | None
    # Who closed it.
    closed_by: str | None
    # When it was closed.
    closed_at: UtcDatetime | None


# Define the request body to acknowledge a signal.
class SignalAckIn(BaseModel):
    # The cause code, up to 64 characters.
    cause_code: str | None = Field(default=None, max_length=64)
    # The action text, up to 1000 characters.
    action_text: str | None = Field(default=None, max_length=1000)


# Define the request body to close a signal.
class SignalCloseIn(BaseModel):
    # The cause code, up to 64 characters.
    cause_code: str | None = Field(default=None, max_length=64)
    # The action text, up to 1000 characters.
    action_text: str | None = Field(default=None, max_length=1000)
    # The verification text, up to 1000 characters.
    verification: str | None = Field(default=None, max_length=1000)
    # Whether no cause was found.
    no_cause_found: bool = False


# Define the reaction metrics answer.
class ReactionMetricsOut(BaseModel):
    # The line id.
    line_id: str
    # The number of open signals.
    open: int
    # The number of overdue signals.
    overdue: int
    # The median minutes to acknowledge.
    median_minutes_to_ack: float | None
    # The median hours to close.
    median_hours_to_close: float | None
    # The percent closed with a cause.
    pct_closed_with_cause: float | None


# Define the request body of a reaction plan.
class ReactionPlanIn(BaseModel):
    # The steps for each severity, in order.
    steps: dict[str, list[str]] = Field(description="severity (high | medium | low) -> ordered step texts")


# Define the answer of a reaction plan.
class ReactionPlanOut(BaseModel):
    # The chart id.
    chart_id: int
    # The steps for each severity.
    steps: dict[str, list[str]]


# Define the answer of activating a chart.
class ActivateOut(BaseModel):
    # The chart id.
    chart_id: int
    # Whether the chart is now active.
    is_active: bool
    # The number of steps in its plan.
    plan_steps: int


# Define one mixed subgroup.
class MixedSubgroupOut(BaseModel):
    # The subgroup id.
    subgroup_id: str
    # The reasons it is mixed.
    reasons: list[str]


# Define the subgroup audit answer.
class SubgroupAuditOut(BaseModel):
    # The number of subgroups.
    n_subgroups: int
    # The number of mixed subgroups.
    n_mixed: int
    # The mixed subgroups.
    mixed: list[MixedSubgroupOut]
    # The percent of mixed subgroups.
    pct_mixed: float
    # Warnings by kind.
    warnings: dict[str, list[str]]
    # The subgroups that could not be checked.
    unverifiable: list[str]
    # The subgroups left out of the average range.
    subgroups_excluded_from_rbar: list[str]
    # The longest time span of a subgroup.
    max_span_s: float | None


# Define one version of a chart's limits.
class LimitVersionOut(BaseModel):
    # The limit id.
    limit_id: int
    # The state: trial, frozen or superseded.
    state: Literal["trial", "frozen", "superseded"]
    # The centre line.
    cl: float
    # The upper limit.
    ucl: float
    # The lower limit.
    lcl: float
    # The sigma.
    sigma: float | None
    # The method used for sigma.
    sigma_method: str | None
    # The number of points used.
    n_points: int | None
    # Where the limits came from.
    limit_source: str | None
    # When the limits start.
    valid_from: UtcDatetime | None
    # When the limits end.
    valid_to: UtcDatetime | None
    # Who locked them.
    locked_by: str | None
    # When they were locked.
    locked_at: UtcDatetime | None
    # The start of the baseline.
    baseline_from: UtcDatetime | None
    # The end of the baseline.
    baseline_to: UtcDatetime | None


# Define the optional request body for freezing limits.
class FreezeIn(BaseModel):
    # Description text: overrides are audited and need a reason.
    """Optional body of POST .../limits/freeze: overrides are audited and need a reason."""
    # Whether to force the freeze.
    force: bool = False
    # Whether to freeze despite an unstable baseline.
    force_unstable_baseline: bool = False
    # Whether the autocorrelation is acknowledged.
    acknowledge_autocorrelation: bool = False
    # The reason, up to 1000 characters.
    reason: str | None = Field(default=None, max_length=1000)


# Define the request body for manual limits.
class ManualLimitsIn(BaseModel):
    # The known mean.
    mu0: float
    # The known sigma; it must be above zero.
    sigma0: float = Field(gt=0)
    # The justification, 10 to 1000 characters.
    justification: str = Field(min_length=10, max_length=1000)
    # The number of sigmas for the limits; 3 unless given.
    k: float = Field(default=3.0, gt=0)


# Define the answer for manual limits.
class ManualLimitsOut(BaseModel):
    # The limit id.
    limit_id: int
    # The centre line.
    cl: float
    # The upper limit.
    ucl: float
    # The lower limit.
    lcl: float
    # The sigma.
    sigma: float | None
    # Where the limits came from.
    limit_source: str
    # The justification.
    justification: str


# Define the request body for revising limits.
class ReviseIn(BaseModel):
    # The change event that justifies the revision, empty unless given.
    change_event_id: int | None = None
    # The justification, 20 to 2000 characters.
    justification: str = Field(min_length=20, max_length=2000)
    # The start of the new baseline.
    baseline_from: UtcDatetime
    # The end of the new baseline.
    baseline_to: UtcDatetime
    # Whether this is an emergency override.
    emergency_override: bool = False


# Define the answer of a limit revision.
class ReviseOut(BaseModel):
    # The revision id.
    revision_id: int
    # The status: approved or pending approval.
    status: Literal["approved", "pending_approval"]
    # The chart id.
    chart_id: int
    # Whether it was an exception.
    exception: bool
    # The number of points used.
    n_points: int
    # When the new limits start.
    valid_from: UtcDatetime
    # Whether the new limits are wider while signals exist, so they are highlighted for review.
    widened_after_signals: bool = False       # the new limits are wider than the old ones and signals exist: highlighted for review
    # The new limit id.
    limit_id: int | None = None
    # The old limit id.
    old_limit_id: int | None = None
    # The status of the limits.
    limit_status: str | None = None


# Define the answer of approving a revision.
class ApproveOut(BaseModel):
    # The revision id.
    revision_id: int
    # The status.
    status: str
    # The new limit id.
    limit_id: int
    # The old limit id, empty unless given.
    old_limit_id: int | None = None


# Define the answer of the resolution check.
class ResolutionOut(BaseModel):
    # Where the resolution came from: declared or observed.
    resolution_source: Literal["declared", "observed"] | None = None
    # A note about the resolution.
    resolution_note: str | None = None
    # A general note.
    note: str | None = None
    # A reason code.
    reason_code: str | None = None
    # The declared resolution.
    resolution_declared: float | None
    # The observed increment.
    increment_observed: float | None
    # The number of different ranges.
    n_distinct_ranges: int
    # The share of zero ranges.
    share_zero_ranges: float
    # The within sigma.
    sigma_within: float
    # The increment relative to sigma.
    increment_over_sigma: float | None
    # The status: adequate, marginal or inadequate.
    status: Literal["adequate", "marginal", "inadequate"]
    # A list of warnings.
    warnings: list[str] = []


# Define one key of the stream check.
class StreamKeyOut(BaseModel):
    # The name of the key.
    key: str
    # The number of levels.
    n_levels: int
    # The F value.
    f: float | None
    # The p value.
    p_value: float | None
    # The share of the variance that is between levels.
    between_share: float | None


# Define the answer of the stream check.
class StreamCheckOut(BaseModel):
    # The keys checked.
    keys: list[StreamKeyOut]
    # The number of signals for each rule.
    rule_signals: dict[str, int]
    # The verdict: single stream, mixed or cannot check.
    verdict: Literal["single_stream", "mixed", "cannot_check"]
    # A recommendation, or empty.
    recommendation: str | None


# Define the answer of the sample size check.
class SampleSizeOut(BaseModel):
    # The model: binomial or Poisson.
    model: Literal["binomial", "poisson"]
    # The rate.
    rate: float
    # The smallest sample size.
    n_min: float
    # The smallest expected count.
    expected_count_min: float
    # The share of samples with zero count.
    share_zero_samples: float
    # The status: adequate, marginal or inadequate.
    status: Literal["adequate", "marginal", "inadequate"]
    # The recommended size for a lower limit above zero.
    recommended_n_for_lcl: int | None
    # The recommended chart.
    recommended_chart: str | None
    # The size for a half chance of a signal.
    n_for_half_chance: int | None = None
    # The size for an expected count of 5.
    n_for_expected_5: int | None = None
    # Whether the Laney chart is suggested.
    laney_suggested: bool = False
    # The dispersion verdict.
    dispersion_verdict: str | None = None


# Define the runs test result.
class RunsTestOut(BaseModel):
    # The number of runs.
    runs: int
    # The expected number of runs.
    expected: float
    # The direction of the difference.
    direction: str
    # The p value.
    p_value: float


# Define the answer of the adjustment audit.
class AdjustmentAuditOut(BaseModel):
    # A reason code.
    reason_code: str | None = None
    # An advisory text.
    advisory: str | None = None
    # The number of adjustments.
    adjustments: int
    # The number of unwarranted adjustments.
    unwarranted: int
    # The unwarranted rate.
    unwarranted_rate: float | None
    # The lag-1 autocorrelation.
    r1: float | None
    # The number of alternating signals.
    alternation_signals: int
    # The runs test result.
    runs_test: RunsTestOut | None
    # The verdict: ok or possible tampering; empty when there is too little data.
    verdict: Literal["ok", "possible_tampering"] | None      # None: no adjustment recorded and too few points for any pattern test
    # A list of warnings.
    warnings: list[str]
    # The number of engineered adjustments left out.
    engineered_adjustments_excluded: int


# Define one entry of the measurement system status.
class MsaStatusEntry(BaseModel):
    # The status: acceptable, conditional, unacceptable, unknown or expired.
    status: Literal["acceptable", "conditional", "unacceptable", "unknown", "expired"]
    # The basis of the status.
    basis: str
    # The percent gauge R&R of the total variation.
    pct_grr_tv: float | None
    # The percent gauge R&R of the tolerance.
    pct_grr_tol: float | None
    # The number of distinct categories.
    ndc: int | None
    # The study id.
    study_id: int | None
    # The study date.
    study_date: str | None
    # Whether the study has expired.
    expired: bool
    # The part range, empty unless given.
    part_range: float | None = None
    # The process range, empty unless given.
    process_range: float | None = None
    # A list of warnings.
    warnings: list[str] = []


# Define the measurement system status answer, which is an entry plus the studies.
class MsaStatusOut(MsaStatusEntry):
    # The studies behind the status.
    studies: list[MsaStatusEntry]
    # The kind of study: gauge R&R or attribute agreement.
    study_kind: Literal["gauge_rr", "attribute_agreement"] = "gauge_rr"
    # The ids of the attribute studies.
    attribute_study_ids: list[int] = []


# Define the request body of the sampling frequency calculator.
class SamplingFrequencyIn(BaseModel):
    # The chart id, empty unless given.
    chart_id: int | None = None
    # The design (size and rules) when no chart is given.
    design: dict[str, Any] | None = Field(default=None, description="{n, rules: [WE1, ...]} when no chart is given")
    # The shift in sigma, empty unless given.
    shift_sigma: float | None = Field(default=None, gt=0)
    # The sampling interval in seconds; zero or negative is refused.
    interval_s: int | None = Field(default=None, description="sampling interval in seconds; zero or negative -> 422 INVALID_INTERVAL")
    # The production rate per hour, empty unless given.
    rate_per_h: float | None = Field(default=None, gt=0)


# Define one row of the interval table.
class IntervalRowOut(BaseModel):
    # The interval in seconds.
    interval_s: float
    # The hours to detect a shift.
    hours_to_detect: float
    # The units made before detection.
    units_before_detection: float | None


# Define one row of the shift table.
class ShiftRowOut(BaseModel):
    # The shift in sigma.
    shift_sigma: float
    # The average run length after the shift.
    arl1: float
    # The hours to detect it.
    hours_to_detect: float


# Define the answer of the sampling frequency calculator.
class SamplingFrequencyOut(BaseModel):
    # The interval in seconds.
    interval_s: float
    # Where the interval came from: given, observed or observed 90th percentile.
    interval_source: Literal["given", "observed", "observed_p90"]
    # The in-control average run length.
    arl0: float
    # The average run length after the shift.
    arl1: float
    # The hours between false alarms.
    hours_between_false_alarms: float
    # The hours to detect a shift.
    hours_to_detect: float
    # The hours to detect without the correction.
    hours_to_detect_without_correction: float
    # The units made before detection.
    units_before_detection: float | None
    # The expected number of nonconforming units.
    expected_nonconforming_units: float | None
    # The reason when that number is empty.
    nonconforming_reason: str | None = None
    # The false alarms per day.
    false_alarms_per_day: float
    # The table of intervals.
    table: list[IntervalRowOut]
    # The table of shifts.
    by_shift: list[ShiftRowOut]
    # A list of warnings.
    warnings: list[str]


# Define one measurement in the history check.
class HistoryMeasurementOut(BaseModel):
    # The parameter id.
    param_id: int
    # The tag.
    tag: str
    # The product id.
    product_id: str | None
    # The health: healthy or unhealthy.
    health: Literal["healthy", "unhealthy"]
    # The reason.
    reason: str
    # The number of points outside the limits.
    outside: int
    # The centre line.
    cl: float | None
    # The upper limit.
    ucl: float | None
    # The lower limit.
    lcl: float | None
    # The number of baseline readings.
    n_baseline: int
    # The number of new readings.
    n_new: int


# Define the answer of the history health check.
class HistoryHealthOut(BaseModel):
    # Description text: health from stored history, comparing the new period with the base period; it is not the live check.
    """Health from stored history: the new period compared with the base period. Not the live check."""
    # The line id.
    line_id: str
    # The health: healthy, unhealthy or not checked (no readings at all).
    health: Literal["healthy", "unhealthy", "not_checked"]     # not_checked: the machine has no readings at all
    # The time of the latest reading.
    latest_reading_at: UtcDatetime | None
    # The start of the base period.
    base_from: UtcDatetime | None
    # The end of the base period.
    base_to: UtcDatetime | None
    # The start of the new period.
    new_from: UtcDatetime | None
    # The end of the new period.
    new_to: UtcDatetime | None
    # The result for each measurement.
    measurements: list[HistoryMeasurementOut]
