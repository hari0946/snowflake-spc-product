from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from app.models.schemas import UtcDatetime

INTENTS = ("detect_small_shift", "weighted_quality", "lab_qc", "tolerate_small_shifts", "expected_drift", "find_variation_source", "prioritise", "setup_check",
           "qualify_measurement", "compare_groups", "lot_acceptance", "optimise_settings")
Intent = Literal["detect_small_shift", "weighted_quality", "lab_qc", "tolerate_small_shifts", "expected_drift", "find_variation_source", "prioritise", "setup_check",
                 "qualify_measurement", "compare_groups", "lot_acceptance", "optimise_settings"]


class SubjectIn(BaseModel):
    param_id: int
    kind: Literal["variable", "attribute", "events", "categories"] = "variable"
    param_ids: list[int] | None = Field(default=None, min_length=2, max_length=50, description="two or more parameters measured on the same unit: a multivariate question")


class WindowIn(BaseModel):
    model_config = ConfigDict(populate_by_name=True)

    from_: UtcDatetime = Field(alias="from")
    to: UtcDatetime

    @model_validator(mode="after")
    def _ordered(self):
        if not self.from_ < self.to:
            raise ValueError("window.from must be before window.to")
        return self


class AdviceIn(BaseModel):
    model_config = ConfigDict(extra="forbid")        # a client-sent profile (or any other unknown field) is refused: the profile is computed server-side only

    subject: SubjectIn
    window: WindowIn
    intent: Intent | None = Field(default=None, description="what the user wants to do; absent for plain monitoring; any other value -> 400")
    shift_of_interest: float | None = Field(default=None, gt=0, allow_inf_nan=False, description="the shift to detect, in within-sigma units (CS_SMALL_SHIFT)")
    delta: float = Field(default=0.01, gt=0, lt=1, allow_inf_nan=False, description="CS_ACCEPTANCE: largest acceptable fraction nonconforming (strictly between 0 and 1)")
    alpha: float = Field(default=0.00135, gt=0, lt=1, allow_inf_nan=False, description="CS_ACCEPTANCE: type-I error per side (strictly between 0 and 1)")
    candidate_factors: list[str] | None = Field(default=None, max_length=50, description="candidate factors of a designed experiment (CS_DOE)")
    known_important_factors: list[str] | None = Field(default=None, max_length=50)


class DataProfileOut(BaseModel):
    data_kind: Literal["variable", "attribute", "multivariate", "events", "categories"]
    intent: str | None
    n_points: int
    n_min: float | None
    n_max: float | None
    n_mode: float | None
    equal_n: bool | None
    n_streams: int | None
    lag1_autocorr: float | None
    lag1_autocorr_reason_code: str | None
    mann_kendall_p: float | None
    mann_kendall_p_reason_code: str | None
    normality_p: float | None
    normality_p_reason_code: str | None
    skewness: float | None
    skewness_reason_code: str | None
    expected_count_per_sample: float | None
    expected_count_per_sample_reason_code: str | None
    context: dict[str, Any] = {}


class PreconditionOut(BaseModel):
    name: str
    passed: bool
    detail: str


class RecommendationOut(BaseModel):
    rule_id: str
    priority: int | None = None
    chart_types: list[str]
    reason: str
    preconditions: list[PreconditionOut]
    alternatives: list[str]
    warnings: list[str] = []
    details: dict[str, Any] = {}


class AdviceOut(BaseModel):
    profile: DataProfileOut
    recommendations: list[RecommendationOut]
    warnings: list[str]
    rules_version: str | None
