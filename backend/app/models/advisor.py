from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from app.models.schemas import UtcDatetime


class SubjectIn(BaseModel):
    param_id: int
    kind: Literal["variable", "attribute"] = "variable"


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
    subject: SubjectIn
    window: WindowIn
    intent: str = Field(min_length=1, max_length=256)


class DataProfileOut(BaseModel):
    data_kind: Literal["variable", "attribute"]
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


class PreconditionOut(BaseModel):
    name: str
    passed: bool
    detail: str


class RecommendationOut(BaseModel):
    rule_id: str
    chart_types: list[str]
    reason: str
    preconditions: list[PreconditionOut]
    alternatives: list[str]


class AdviceOut(BaseModel):
    profile: DataProfileOut
    recommendations: list[RecommendationOut]
    warnings: list[str]
    rules_version: str | None
