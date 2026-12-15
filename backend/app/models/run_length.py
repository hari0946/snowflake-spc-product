# Import types used to describe the allowed values.
from typing import Any, Literal

# Import the base model class and the Field helper for extra rules.
from pydantic import BaseModel, Field


# Define the answer for an average run length (ARL) calculation.
class ArlOut(BaseModel):
    # The chart design details, as a dictionary.
    design: dict[str, Any]
    # The size of the shift being studied.
    shift: float
    # The average run length.
    arl: float
    # The standard deviation of the run length; it can be empty.
    sdrl: float | None
    # The median run length; it can be empty.
    median_run_length: float | None
    # The chance of a false alarm per point; it can be empty.
    false_alarm_prob_per_point: float | None
    # The chance of detecting the shift per point; it can be empty.
    detect_prob_per_point: float | None
    # The chance of detecting within a number of points; it can be empty.
    detect_within: dict[int, float] | None
    # The method used: a formula, a Markov chain or a simulation.
    method: Literal["closed_form", "markov", "simulation"]
    # The average run length when the process is in control.
    arl0: float
    # How many points are made per day; it can be empty.
    points_per_day: float | None
    # The expected false alarms per month; it can be empty.
    expected_false_alarms_per_month: float | None
    # The average time to signal in seconds; it can be empty.
    ats_seconds: float | None
    # The average time to signal in readable words; it can be empty.
    ats_human: str | None
    # The sampling interval in seconds; it can be empty.
    interval_seconds: float | None
    # Whether the interval was set by the user or seen in the data.
    interval_source: Literal["configured", "observed"] | None
    # Whether the sampling interval changes; it can be empty.
    interval_varies: bool | None
    # How many units may be made before a signal; it can be empty.
    units_at_risk: float | None
    # A list of warnings about the result.
    caveats: list[str]
    # The variation of the interval, empty unless given.
    interval_cv: float | None = None
    # A note about the interval, empty unless given.
    interval_note: str | None = None


# Define the input for the ARL calculator.
class ArlCalcIn(BaseModel):
    # Which chart family to use; Shewhart is the default.
    chart_family: Literal["shewhart", "xbar", "ewma", "cusum"] = "shewhart"
    # The subgroup size, at least 1.
    n: int = Field(default=1, ge=1)
    # The control limit width in sigma, above 0 and not infinite.
    L: float = Field(default=3.0, gt=0, allow_inf_nan=False)
    # The shift size to study; infinite values are refused.
    shift: float = Field(default=0.0, allow_inf_nan=False)
    # An optional list of rule names.
    rules: list[str] | None = None
    # The EWMA weight; it is sent as "lambda" because lambda is a Python word.
    lambda_: float | None = Field(default=None, alias="lambda")
    # The CUSUM reference value, empty unless given.
    k: float | None = None
    # The CUSUM decision limit, empty unless given.
    h: float | None = None

    # Allow the model to be filled by field name as well as by its alias.
    model_config = {"populate_by_name": True}


# Define the answer of the ARL calculator.
class ArlCalcOut(BaseModel):
    # The chart family used.
    chart_family: str
    # The shift that was studied.
    shift: float
    # The average run length, empty if it cannot be given.
    arl: float | None
    # The reason code when the value is empty.
    reason_code: str | None = None
    # The standard deviation of the run length; it can be empty.
    sdrl: float | None
    # The median run length; it can be empty.
    median_run_length: float | None
    # The chance of detecting the shift per point; it can be empty.
    detect_prob_per_point: float | None
    # The chance of detecting within a number of points; it can be empty.
    detect_within: dict[int, float] | None
    # The method used.
    method: Literal["closed_form", "markov", "simulation"]


# Define the input for the X-bar power calculation.
class XbarPowerIn(BaseModel):
    # The subgroup size, at least 1.
    n: int = Field(ge=1)
    # The shift size in sigma units, empty unless given.
    shift_sigma: float | None = Field(default=None, allow_inf_nan=False)
    # The shift size in the measurement units, empty unless given.
    shift_units: float | None = Field(default=None, allow_inf_nan=False)
    # The process sigma, empty unless given; it cannot be negative.
    sigma: float | None = Field(default=None, ge=0, allow_inf_nan=False)
    # An optional chart id to take the sigma from.
    chart_id: int | None = None
    # The control limit width in sigma, above 0.
    L: float = Field(default=3.0, gt=0, allow_inf_nan=False)


# Define one point on the power curve.
class CurvePointOut(BaseModel):
    # The size of the shift.
    delta: float
    # The chance of detecting it.
    power: float


# Define the answer of the X-bar power calculation.
class XbarPowerOut(BaseModel):
    # The subgroup size used.
    n: int
    # The shift size used.
    delta: float
    # The power at that shift.
    power: float
    # The average run length after the shift, empty if unknown.
    arl1: float | None
    # The whole power curve as a list of points.
    curve: list[CurvePointOut]


# Define the input for the average time to signal calculation.
class AtsIn(BaseModel):
    # The average run length; empty or infinite gives an empty answer with a reason.
    arl: float | None = Field(default=None, description="null or infinite: the ATS is null with a reason_code")
    # The sampling interval in seconds; missing, zero or negative is refused.
    interval: float | None = Field(default=None, allow_inf_nan=False, description="sampling interval in seconds (missing, zero or negative -> 422)")
    # The production rate in parts per hour, zero or more.
    rate: float | None = Field(default=None, ge=0, description="parts per hour")
    # The fraction of bad parts, between 0 and 1.
    fraction_nonconforming: float | None = Field(default=None, ge=0, le=1)


# Define the answer of the average time to signal calculation.
class AtsOut(BaseModel):
    # The average time to signal in seconds, empty if unknown.
    ats_seconds: float | None
    # The time to signal measured from the middle of an interval, empty if unknown.
    ats_mid_interval_seconds: float | None
    # The time to signal in readable words, empty if unknown.
    ats_human: str | None
    # The sampling interval in seconds.
    interval_seconds: float
    # How many units are at risk before a signal; it can be empty.
    units_at_risk: float | None
    # How many bad units are at risk; it can be empty.
    nonconforming_at_risk: float | None
    # The reason code when a value is empty.
    reason_code: str | None = None
    # Whether the time is clock time or operating time.
    time_basis: Literal["clock", "operating"] = "clock"
    # A calendar note, empty unless given.
    calendar_flag: str | None = None


# Define the input for the subgroup size calculation.
class SubgroupSizeIn(BaseModel):
    # The shift size in sigma units, empty unless given.
    shift_sigma: float | None = Field(default=None, allow_inf_nan=False)
    # The shift size in the measurement units, empty unless given.
    shift_units: float | None = Field(default=None, allow_inf_nan=False)
    # The process sigma, empty unless given.
    sigma: float | None = Field(default=None, ge=0, allow_inf_nan=False)
    # An optional chart id to take the sigma from.
    chart_id: int | None = None
    # The power wanted; the default is 0.5.
    power: float = Field(default=0.5, allow_inf_nan=False)
    # The control limit width in sigma, above 0.
    L: float = Field(default=3.0, gt=0, allow_inf_nan=False)
    # How many subgroups the detection may take; at least 1.
    within_m: int = Field(default=1, ge=1)


# Define one row of the subgroup size table.
class SizeRowOut(BaseModel):
    # The subgroup size.
    n: int
    # The power at that size.
    power: float
    # The average run length after the shift at that size.
    arl1: float


# Define the answer of the subgroup size calculation.
class SubgroupSizeOut(BaseModel):
    # The smallest subgroup size that meets the wish.
    n_required: int
    # The power that size reaches.
    achieved_power: float
    # The power reached within the allowed number of subgroups.
    achieved_power_within_m: float
    # The average run length after the shift.
    arl1: float
    # The table of sizes with their power.
    table: list[SizeRowOut]
    # Advice text, or empty.
    advice: str | None
    # A recommendation, empty unless given.
    recommendation: str | None = None
    # A list of warnings, empty unless given.
    warnings: list[str] = []


# Define the answer for the average run length with several rules together.
class RuleArlOut(BaseModel):
    # The names of the rules used.
    rules: list[str]
    # The shift that was studied.
    shift: float
    # The average run length.
    arl: float
    # The in-control average run length, or empty.
    arl0: float | None
    # The standard deviation of the run length.
    sdrl: float
    # The standard error of the estimate.
    se: float
    # The method used: a Markov chain or a simulation.
    method: Literal["markov", "simulation"]
    # The number of states used in the calculation.
    states: int
    # How many simulation runs were made, empty unless given.
    n_runs: int | None = None
    # The random seed used, empty unless given.
    seed: int | None = None
    # A list of warnings, empty unless given.
    caveats: list[str] = []
    # False alarms per 1000 points; it can be empty.
    false_alarms_per_1000_points: float | None
    # How this compares with using rule 1 only.
    vs_rule1_only: float
    # The list of rules this calculation supports.
    supported_rules: list[str]
