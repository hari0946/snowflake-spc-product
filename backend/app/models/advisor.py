# Import Any and Literal, types for any value and for fixed choices.
from typing import Any, Literal

# Import the data shape tools of pydantic.
from pydantic import BaseModel, ConfigDict, Field, model_validator

# Import the shape of a UTC date and time.
from app.models.schemas import UtcDatetime

# List what the person may want to do.
INTENTS = ("detect_small_shift", "weighted_quality", "lab_qc", "tolerate_small_shifts", "expected_drift", "find_variation_source", "prioritise", "setup_check",
           # Continue the list of intents.
           "qualify_measurement", "compare_groups", "lot_acceptance", "optimise_settings")
# Define the same list as a type that allows only these values.
Intent = Literal["detect_small_shift", "weighted_quality", "lab_qc", "tolerate_small_shifts", "expected_drift", "find_variation_source", "prioritise", "setup_check",
                 # Continue the type.
                 "qualify_measurement", "compare_groups", "lot_acceptance", "optimise_settings"]


# Define the shape of the subject of the advice.
class SubjectIn(BaseModel):
    # The parameter number.
    param_id: int
    # The kind of data, "variable" by default.
    kind: Literal["variable", "attribute", "events", "categories"] = "variable"
    # Two or more parameters measured on the same unit, for a multivariate question.
    param_ids: list[int] | None = Field(default=None, min_length=2, max_length=50, description="two or more parameters measured on the same unit: a multivariate question")


# Define the shape of a time window.
class WindowIn(BaseModel):
    # Allow filling the field by its python name or by its alias.
    model_config = ConfigDict(populate_by_name=True)

    # The start; the name in the request is "from".
    from_: UtcDatetime = Field(alias="from")
    # The end.
    to: UtcDatetime

    # Mark the next function as a check that runs after the data is read.
    @model_validator(mode="after")
    # Define the function that checks the order of the times.
    def _ordered(self):
        # If the start is not before the end, do the next line.
        if not self.from_ < self.to:
            # Raise an error saying the start must be before the end.
            raise ValueError("window.from must be before window.to")
        # Return the data.
        return self


# Define the shape of the request for advice.
class AdviceIn(BaseModel):
    # Refuse unknown fields, because the profile is worked out only on the server.
    model_config = ConfigDict(extra="forbid")        # a client-sent profile (or any other unknown field) is refused: the profile is computed server-side only

    # What the advice is about.
    subject: SubjectIn
    # The time window.
    window: WindowIn
    # What the person wants to do; none means plain monitoring.
    intent: Intent | None = Field(default=None, description="what the user wants to do; absent for plain monitoring; any other value -> 400")
    # The shift to detect, in sigma units.
    shift_of_interest: float | None = Field(default=None, gt=0, allow_inf_nan=False, description="the shift to detect, in within-sigma units (CS_SMALL_SHIFT)")
    # The largest acceptable fraction nonconforming.
    delta: float = Field(default=0.01, gt=0, lt=1, allow_inf_nan=False, description="CS_ACCEPTANCE: largest acceptable fraction nonconforming (strictly between 0 and 1)")
    # The error chance per side.
    alpha: float = Field(default=0.00135, gt=0, lt=1, allow_inf_nan=False, description="CS_ACCEPTANCE: type-I error per side (strictly between 0 and 1)")
    # The candidate factors of an experiment.
    candidate_factors: list[str] | None = Field(default=None, max_length=50, description="candidate factors of a designed experiment (CS_DOE)")
    # The factors known to be important.
    known_important_factors: list[str] | None = Field(default=None, max_length=50)


# Define the shape of the profile of the data.
class DataProfileOut(BaseModel):
    # The kind of data.
    data_kind: Literal["variable", "attribute", "multivariate", "events", "categories"]
    # What the person wants to do.
    intent: str | None
    # The number of points.
    n_points: int
    # The smallest sample size.
    n_min: float | None
    # The largest sample size.
    n_max: float | None
    # The most common sample size.
    n_mode: float | None
    # Whether all sample sizes are equal.
    equal_n: bool | None
    # The number of streams.
    n_streams: int | None
    # The lag-1 autocorrelation.
    lag1_autocorr: float | None
    # The reason code if it is missing.
    lag1_autocorr_reason_code: str | None
    # The Mann-Kendall p-value.
    mann_kendall_p: float | None
    # The reason code if it is missing.
    mann_kendall_p_reason_code: str | None
    # The normality p-value.
    normality_p: float | None
    # The reason code if it is missing.
    normality_p_reason_code: str | None
    # The skewness.
    skewness: float | None
    # The reason code if it is missing.
    skewness_reason_code: str | None
    # The expected count per sample.
    expected_count_per_sample: float | None
    # The reason code if it is missing.
    expected_count_per_sample_reason_code: str | None
    # Other context, empty by default.
    context: dict[str, Any] = {}


# Define the shape of one condition checked for a recommendation.
class PreconditionOut(BaseModel):
    # The name of the condition.
    name: str
    # Whether it passed.
    passed: bool
    # The detail text.
    detail: str


# Define the shape of one recommendation.
class RecommendationOut(BaseModel):
    # The rule that made it.
    rule_id: str
    # Its priority.
    priority: int | None = None
    # The chart types recommended.
    chart_types: list[str]
    # The reason.
    reason: str
    # The conditions checked.
    preconditions: list[PreconditionOut]
    # Other charts that could be used.
    alternatives: list[str]
    # Warnings, empty by default.
    warnings: list[str] = []
    # More details, empty by default.
    details: dict[str, Any] = {}


# Define the shape of the whole advice.
class AdviceOut(BaseModel):
    # The profile of the data.
    profile: DataProfileOut
    # The recommendations.
    recommendations: list[RecommendationOut]
    # The warnings.
    warnings: list[str]
    # The version of the rules used.
    rules_version: str | None
