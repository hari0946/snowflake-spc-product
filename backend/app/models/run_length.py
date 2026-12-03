from typing import Any, Literal

from pydantic import BaseModel, Field


class ArlOut(BaseModel):
    design: dict[str, Any]
    shift: float
    arl: float
    sdrl: float | None
    median_run_length: float | None
    false_alarm_prob_per_point: float | None
    detect_prob_per_point: float | None
    detect_within: dict[int, float] | None
    method: Literal["closed_form", "markov", "simulation"]
    arl0: float
    points_per_day: float | None
    expected_false_alarms_per_month: float | None
    ats_seconds: float | None
    ats_human: str | None
    interval_seconds: float | None
    interval_source: Literal["configured", "observed"] | None
    interval_varies: bool | None
    units_at_risk: float | None
    caveats: list[str]
    interval_cv: float | None = None
    interval_note: str | None = None


class ArlCalcIn(BaseModel):
    chart_family: Literal["shewhart", "xbar", "ewma", "cusum"] = "shewhart"
    n: int = Field(default=1, ge=1)
    L: float = Field(default=3.0, gt=0, allow_inf_nan=False)
    shift: float = Field(default=0.0, allow_inf_nan=False)
    rules: list[str] | None = None
    lambda_: float | None = Field(default=None, alias="lambda")
    k: float | None = None
    h: float | None = None

    model_config = {"populate_by_name": True}


class ArlCalcOut(BaseModel):
    chart_family: str
    shift: float
    arl: float | None
    reason_code: str | None = None
    sdrl: float | None
    median_run_length: float | None
    detect_prob_per_point: float | None
    detect_within: dict[int, float] | None
    method: Literal["closed_form", "markov", "simulation"]


class XbarPowerIn(BaseModel):
    n: int = Field(ge=1)
    shift_sigma: float | None = Field(default=None, allow_inf_nan=False)
    shift_units: float | None = Field(default=None, allow_inf_nan=False)
    sigma: float | None = Field(default=None, ge=0, allow_inf_nan=False)
    chart_id: int | None = None
    L: float = Field(default=3.0, gt=0, allow_inf_nan=False)


class CurvePointOut(BaseModel):
    delta: float
    power: float


class XbarPowerOut(BaseModel):
    n: int
    delta: float
    power: float
    arl1: float | None
    curve: list[CurvePointOut]


class AtsIn(BaseModel):
    arl: float | None = Field(default=None, description="null or infinite: the ATS is null with a reason_code")
    interval: float | None = Field(default=None, allow_inf_nan=False, description="sampling interval in seconds (missing, zero or negative -> 422)")
    rate: float | None = Field(default=None, ge=0, description="parts per hour")
    fraction_nonconforming: float | None = Field(default=None, ge=0, le=1)


class AtsOut(BaseModel):
    ats_seconds: float | None
    ats_mid_interval_seconds: float | None
    ats_human: str | None
    interval_seconds: float
    units_at_risk: float | None
    nonconforming_at_risk: float | None
    reason_code: str | None = None
    time_basis: Literal["clock", "operating"] = "clock"
    calendar_flag: str | None = None


class SubgroupSizeIn(BaseModel):
    shift_sigma: float | None = Field(default=None, allow_inf_nan=False)
    shift_units: float | None = Field(default=None, allow_inf_nan=False)
    sigma: float | None = Field(default=None, ge=0, allow_inf_nan=False)
    chart_id: int | None = None
    power: float = Field(default=0.5, allow_inf_nan=False)
    L: float = Field(default=3.0, gt=0, allow_inf_nan=False)
    within_m: int = Field(default=1, ge=1)


class SizeRowOut(BaseModel):
    n: int
    power: float
    arl1: float


class SubgroupSizeOut(BaseModel):
    n_required: int
    achieved_power: float
    achieved_power_within_m: float
    arl1: float
    table: list[SizeRowOut]
    advice: str | None
    recommendation: str | None = None
    warnings: list[str] = []


class RuleArlOut(BaseModel):
    rules: list[str]
    shift: float
    arl: float
    arl0: float | None
    sdrl: float
    se: float
    method: Literal["markov", "simulation"]
    states: int
    n_runs: int | None = None
    seed: int | None = None
    caveats: list[str] = []
    false_alarms_per_1000_points: float | None
    vs_rule1_only: float
    supported_rules: list[str]
