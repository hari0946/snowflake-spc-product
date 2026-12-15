# Import types used to describe the allowed values.
from typing import Any, Literal

# Import the base model class, the Field helper and the function that builds models on the fly.
from pydantic import BaseModel, Field, create_model

# Start a long text that lists the names of the capability numbers in the answer.
_F = ("sigma_within sigma_overall lsl usl target mean cpu cpl cp cpk cp_lower cp_upper cp_df cpk_lower cpk_upper pp ppu ppl ppk pp_lower pp_upper "
      # Continue the list of names.
      "ppk_lower ppk_upper ppk_over_cpk cpm cpmk cr pr k k_signed cpk_potential_if_centred capability_lost_pct target_offset "
      # Continue the list of names.
      "z_usl_within z_lsl_within z_bench_within z_usl_overall z_lsl_overall z_bench_overall p_total_within p_total_overall sigma_level sigma_level_st "
      # Continue the list of names.
      "z_shift_actual z_st z_lt_conventional z_lt_measured ppm_lt_conventional ppm_lt_measured "
      # Continue the list of names.
      "yield_observed_pct yield_observed_lower_95 yield_expected_overall_pct yield_expected_within_pct df_within df_overall "
      # Finish the list and split it into separate names.
      "overall_over_within confidence lsl_t usl_t target_t").split()


# Define the answer that says which quality gates passed.
class GatesOut(BaseModel):
    # Whether the process looks stable, unstable or unknown.
    stability: Literal["stable", "unstable", "unknown"] = "unknown"   # a chart with frozen limits covering the window, no unresolved signal, spread in control
    # True when the process is stable.
    stability_ok: bool                                                # stability == 'stable'
    # How many signals (warnings) were found.
    n_signals: int = 0
    # The ids of those signals.
    signal_ids: list[int] = []
    # Whether the data looks normal; empty when it was not checked.
    normality_ok: bool | None = None                                  # Anderson-Darling p >= 0.05 (n >= 20); null when not assessed
    # Whether there is enough data.
    n_ok: bool
    # Whether there is a preferred amount of data (100 readings or 25 subgroups).
    n_preferred: bool = False                                         # N >= 100 or 25 subgroups
    # The status of the measurement system study.
    msa_status: Literal["acceptable", "conditional", "unacceptable", "unknown", "expired"] = "unknown"
    # Whether all gates passed; if not, the numbers are shown greyed out.
    gates_passed: bool | None = None                                  # stability and normality both hold; false = the numbers are returned but shown greyed


# Define the answer that holds the counts of readings outside the specification.
class ObservedOut(BaseModel):
    # The number of readings.
    n: int
    # How many are below the lower limit.
    n_below: int
    # How many are above the upper limit.
    n_above: int
    # The parts per million below the lower limit.
    ppm_below: float
    # The parts per million above the upper limit.
    ppm_above: float
    # The total parts per million outside the limits.
    ppm_total: float
    # The upper 95 percent bound of the parts per million.
    ppm_upper_95: float
    # How many excluded readings lie outside the specification.
    n_excluded_out_of_spec: int
    # The ids of those excluded readings, so exclusion cannot hide bad product.
    excluded_out_of_spec_ids: list[int] = []         # the excluded readings that lie outside the specification (exclusion cannot hide nonconforming product)
    # True when no reading is outside the specification.
    zero_found: bool = False                          # no reading outside the specification: read ppm_upper_95 as the headline figure


# Define the answer that holds the expected counts outside the specification.
class ExpectedOut(BaseModel):
    # The expected parts per million below the lower limit, using the within sigma.
    ppm_below_within: float | None
    # The expected parts per million above the upper limit, using the within sigma.
    ppm_above_within: float | None
    # The expected total, using the within sigma.
    ppm_total_within: float | None
    # The expected parts per million below the lower limit, using the overall sigma.
    ppm_below_overall: float
    # The expected parts per million above the upper limit, using the overall sigma.
    ppm_above_overall: float
    # The expected total, using the overall sigma.
    ppm_total_overall: float
    # The distribution used; always normal here.
    distribution: Literal["normal"] = "normal"
    # Whether the data passed the normality gate.
    normality_ok: bool | None = None                  # the normality gate behind these expected figures
    # A link to the non-normal method when normality is rejected.
    non_normal_method: str | None = None              # link to the non-normal method when normality is rejected
    # The specification sides that are missing; they count as zero.
    sides_missing: list[str] = []                     # a missing specification side contributes 0 PPM and is named here


# Build the big capability answer model on the fly.
CapabilityOut = create_model(
    # Give the new model the name "CapabilityOut".
    "CapabilityOut",
    # Add the count and the sigma kind fields.
    n=(int, ...), sigma_within_method=(str, ...), sigma_overall_kind=(str, "overall"),
    # Add the fields that say which side limits the Cpk and Cpmk, and how the Cpm target was chosen.
    cpk_side=(str | None, None), cpmk_side=(str | None, None), yield_expected_normality_ok=(bool | None, None), cpm_sigma_kind=(str | None, None), target_is_midpoint=(bool | None, None),
    # Add the Cpm target reason, the interval type and the low-count flag.
    cpm_target_reason=(str | None, None), interval_type=(str, "two_sided"), low_n=(bool, False),
    # Add the sigma level basis, the shift convention and the capped flag.
    sigma_level_basis=(str | None, None), shift_convention=(float, 1.5), z_bench_capped=(bool, False),
    # Add the transform, the flags, the normality details and the coverage.
    transform=(str | None, None), capability_flag=(str | None, None), not_predictive=(list[str], []), normality=(dict[str, Any] | None, None), coverage=(dict[str, Any] | None, None),
    # Add the alternatives, the natural process limits and the verdict fields.
    alternatives=(dict[str, Any] | None, None), natural_process_limits=(dict[str, float | None] | None, None), intervals_valid=(bool | None, None), verdict_rule=(str | None, None), verdicts=(dict[str, str | None], {}), reason_codes=(list[str], []), warnings=(list[str], []),
    # Add the observed counts, the expected counts and the gates.
    observed=(ObservedOut, ...), expected=(ExpectedOut, ...), gates=(GatesOut, ...),
    # Add one optional number for each name in the list above.
    **{f: (float | None, None) for f in _F},
    # Give the model a description.
    __doc__="Capability and performance indices of a parameter's window. Null = not defined (missing limit, zero sigma, missing target).",
)


# Define the answer for capability of non-normal data.
class NonNormalCapOut(BaseModel):
    # The number of readings.
    n: int
    # The method used: fitted or empirical.
    method: Literal["fitted", "empirical"]
    # The distribution name, or empty.
    distribution: str | None
    # The distribution parameters, or empty.
    params: dict[str, float] | None
    # The lower quantile.
    q_low: float
    # The median.
    median: float
    # The upper quantile.
    q_high: float
    # The Pp value; it can be empty.
    pp: float | None
    # The Ppu value; it can be empty.
    ppu: float | None
    # The Ppl value; it can be empty.
    ppl: float | None
    # The Ppk value; it can be empty.
    ppk: float | None
    # The expected parts per million; it can be empty.
    expected_ppm: float | None
    # The goodness-of-fit p value; it can be empty.
    gof_p: float | None
    # A list of warnings.
    warnings: list[str]


# Define the answer of the Box-Cox transform fit.
class BoxCoxOut(BaseModel):
    # The best lambda found.
    lambda_hat: float
    # The log-likelihood at that lambda.
    llf: float
    # The log-likelihood at lambda zero.
    llf_at_zero: float
    # The lower end of the confidence interval for lambda.
    ci_lower: float
    # The upper end of the confidence interval for lambda.
    ci_upper: float
    # The lambda rounded to a simple value; it can be empty.
    lambda_rounded: float | None
    # Whether a transform is needed.
    transform_needed: bool
    # The constant added before transforming.
    shift: float
    # The number of readings.
    n: int
    # Whether the transform is adequate.
    adequate: bool
    # A list of warnings.
    warnings: list[str]
    # The transformed lower specification limit.
    lsl_t: float | None
    # The transformed upper specification limit.
    usl_t: float | None
    # The transformed target.
    target_t: float | None


# Define the answer of the Johnson transform fit.
class JohnsonOut(BaseModel):
    # Which Johnson family was chosen: SU, SL or SB.
    family: Literal["SU", "SL", "SB"]
    # The gamma value.
    gamma: float
    # The eta value.
    eta: float
    # The epsilon value.
    epsilon: float
    # The lambda value; it is sent as "lambda" because lambda is a Python word.
    lambda_: float = Field(alias="lambda")
    # The grid value used.
    z_grid: float
    # The Anderson-Darling p value after transforming.
    ad_p: float
    # The number of readings.
    n: int
    # The transformed lower specification limit.
    lsl_t: float | None
    # The transformed upper specification limit.
    usl_t: float | None
    # The transformed target.
    target_t: float | None
    # Whether the data could be transformed.
    transformable: bool
    # A list of warnings.
    warnings: list[str]

    # Allow the model to be filled by field name as well as by its alias.
    model_config = {"populate_by_name": True}


# Define the answer for attribute capability.
class AttrCapOut(BaseModel):
    # The model used: binomial or Poisson.
    model: Literal["binomial", "poisson"]
    # The number of samples.
    n_samples: int
    # The total number inspected.
    total_inspected: float
    # The total count of defects or defectives.
    total_count: float
    # The average proportion defective; it can be empty.
    p_bar: float | None
    # Defects per unit; it can be empty.
    dpu: float | None
    # The percent defective; it can be empty.
    pct_defective: float | None
    # The parts per million; it can be empty.
    ppm: float | None
    # The lower end of the confidence interval.
    ci_lower: float
    # The upper end of the confidence interval.
    ci_upper: float
    # The Z value; it can be empty.
    z: float | None
    # The conventional sigma level; it can be empty.
    sigma_level_conventional: float | None
    # The Poisson yield; it can be empty.
    yield_poisson: float | None
    # The quality gates as yes/no values.
    gates: dict[str, bool | None]


# Define one row of the defects per million opportunities table.
class DpmoRowOut(BaseModel):
    # The name of the group.
    key: str
    # The number of defects.
    defects: int
    # The number of units.
    units: float
    # The opportunities per unit; it can be empty.
    opportunities_per_unit: float | None
    # Defects per unit.
    dpu: float
    # Defects per opportunity; it can be empty.
    dpo: float | None
    # Defects per million opportunities; it can be empty.
    dpmo: float | None
    # The long-term Z; it can be empty.
    z_lt: float | None
    # The sigma level; it can be empty.
    sigma_level: float | None
    # The first-pass yield from the Poisson model.
    fpy_poisson: float
    # A reason code when a value is empty.
    reason_code: str | None
    # The upper 95 percent bound of the DPMO; it can be empty.
    dpmo_upper_95: float | None


# Define the answer that holds all the DPMO rows.
class DpmoOut(BaseModel):
    # The list of rows.
    rows: list[DpmoRowOut]
    # The shift convention used.
    shift_convention: float


# Define the input of the Z shift calculator.
class ZShiftIn(BaseModel):
    # The short-term Z.
    z_st: float
    # The shift to apply; 1.5 unless the caller says otherwise.
    shift: float = 1.5


# Define the answer of the Z shift calculator.
class ZShiftOut(BaseModel):
    # The long-term Z.
    z_lt: float
    # The long-term parts per million.
    ppm_lt: float


# Define the input of the Taguchi loss calculator.
class TaguchiIn(BaseModel):
    # The measured value.
    y: float
    # The target value.
    target: float
    # The specification limit.
    limit: float
    # The cost when a part is at the limit.
    cost_at_limit: float


# Define the answer of the Taguchi loss calculator.
class TaguchiCalcOut(BaseModel):
    # The loss constant k.
    k: float
    # The loss for the value.
    loss: float


# Define the answer of the Taguchi loss for a whole parameter.
class LossOut(BaseModel):
    # The loss constant for the lower side; it can be empty.
    k_low: float | None
    # The loss constant for the upper side; it can be empty.
    k_high: float | None
    # The currency code.
    currency: str
    # The average loss per unit.
    avg_loss_per_unit: float
    # The total loss.
    total_loss: float
    # The part of the loss caused by variation.
    loss_from_variance: float
    # The part of the loss caused by being off target.
    loss_from_offset: float
    # The number of readings.
    n: int
    # A note that this is a model-based loss, not real booked cost.
    note: str = "Model-based loss, not booked cost"
    # A short label saying the same.
    label: str = "model, not booked cost"
