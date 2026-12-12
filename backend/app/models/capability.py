from typing import Any, Literal

from pydantic import BaseModel, Field, create_model

_F = ("sigma_within sigma_overall lsl usl target mean cpu cpl cp cpk cp_lower cp_upper cp_df cpk_lower cpk_upper pp ppu ppl ppk pp_lower pp_upper "
      "ppk_lower ppk_upper ppk_over_cpk cpm cpmk cr pr k k_signed cpk_potential_if_centred capability_lost_pct target_offset "
      "z_usl_within z_lsl_within z_bench_within z_usl_overall z_lsl_overall z_bench_overall p_total_within p_total_overall sigma_level sigma_level_st "
      "z_shift_actual z_st z_lt_conventional z_lt_measured ppm_lt_conventional ppm_lt_measured "
      "yield_observed_pct yield_observed_lower_95 yield_expected_overall_pct yield_expected_within_pct df_within df_overall "
      "overall_over_within confidence lsl_t usl_t target_t").split()


class GatesOut(BaseModel):
    stability: Literal["stable", "unstable", "unknown"] = "unknown"   # a chart with frozen limits covering the window, no unresolved signal, spread in control
    stability_ok: bool                                                # stability == 'stable'
    n_signals: int = 0
    signal_ids: list[int] = []
    normality_ok: bool | None = None                                  # Anderson-Darling p >= 0.05 (n >= 20); null when not assessed
    n_ok: bool
    n_preferred: bool = False                                         # N >= 100 or 25 subgroups
    msa_status: Literal["acceptable", "conditional", "unacceptable", "unknown", "expired"] = "unknown"
    gates_passed: bool | None = None                                  # stability and normality both hold; false = the numbers are returned but shown greyed


class ObservedOut(BaseModel):
    n: int
    n_below: int
    n_above: int
    ppm_below: float
    ppm_above: float
    ppm_total: float
    ppm_upper_95: float
    n_excluded_out_of_spec: int
    excluded_out_of_spec_ids: list[int] = []         # the excluded readings that lie outside the specification (exclusion cannot hide nonconforming product)
    zero_found: bool = False                          # no reading outside the specification: read ppm_upper_95 as the headline figure


class ExpectedOut(BaseModel):
    ppm_below_within: float | None
    ppm_above_within: float | None
    ppm_total_within: float | None
    ppm_below_overall: float
    ppm_above_overall: float
    ppm_total_overall: float
    distribution: Literal["normal"] = "normal"
    normality_ok: bool | None = None                  # the normality gate behind these expected figures
    non_normal_method: str | None = None              # link to the non-normal method when normality is rejected
    sides_missing: list[str] = []                     # a missing specification side contributes 0 PPM and is named here


CapabilityOut = create_model(
    "CapabilityOut",
    n=(int, ...), sigma_within_method=(str, ...), sigma_overall_kind=(str, "overall"),
    cpk_side=(str | None, None), cpmk_side=(str | None, None), yield_expected_normality_ok=(bool | None, None), cpm_sigma_kind=(str | None, None), target_is_midpoint=(bool | None, None),
    cpm_target_reason=(str | None, None), interval_type=(str, "two_sided"), low_n=(bool, False),
    sigma_level_basis=(str | None, None), shift_convention=(float, 1.5), z_bench_capped=(bool, False),
    transform=(str | None, None), capability_flag=(str | None, None), not_predictive=(list[str], []), normality=(dict[str, Any] | None, None), coverage=(dict[str, Any] | None, None),
    alternatives=(dict[str, Any] | None, None), natural_process_limits=(dict[str, float | None] | None, None), intervals_valid=(bool | None, None), verdict_rule=(str | None, None), verdicts=(dict[str, str | None], {}), reason_codes=(list[str], []), warnings=(list[str], []),
    observed=(ObservedOut, ...), expected=(ExpectedOut, ...), gates=(GatesOut, ...),
    **{f: (float | None, None) for f in _F},
    __doc__="Capability and performance indices of a parameter's window. Null = not defined (missing limit, zero sigma, missing target).",
)


class NonNormalCapOut(BaseModel):
    n: int
    method: Literal["fitted", "empirical"]
    distribution: str | None
    params: dict[str, float] | None
    q_low: float
    median: float
    q_high: float
    pp: float | None
    ppu: float | None
    ppl: float | None
    ppk: float | None
    expected_ppm: float | None
    gof_p: float | None
    warnings: list[str]


class BoxCoxOut(BaseModel):
    lambda_hat: float
    llf: float
    llf_at_zero: float
    ci_lower: float
    ci_upper: float
    lambda_rounded: float | None
    transform_needed: bool
    shift: float
    n: int
    adequate: bool
    warnings: list[str]
    lsl_t: float | None
    usl_t: float | None
    target_t: float | None


class JohnsonOut(BaseModel):
    family: Literal["SU", "SL", "SB"]
    gamma: float
    eta: float
    epsilon: float
    lambda_: float = Field(alias="lambda")
    z_grid: float
    ad_p: float
    n: int
    lsl_t: float | None
    usl_t: float | None
    target_t: float | None
    transformable: bool
    warnings: list[str]

    model_config = {"populate_by_name": True}


class AttrCapOut(BaseModel):
    model: Literal["binomial", "poisson"]
    n_samples: int
    total_inspected: float
    total_count: float
    p_bar: float | None
    dpu: float | None
    pct_defective: float | None
    ppm: float | None
    ci_lower: float
    ci_upper: float
    z: float | None
    sigma_level_conventional: float | None
    yield_poisson: float | None
    gates: dict[str, bool | None]


class DpmoRowOut(BaseModel):
    key: str
    defects: int
    units: float
    opportunities_per_unit: float | None
    dpu: float
    dpo: float | None
    dpmo: float | None
    z_lt: float | None
    sigma_level: float | None
    fpy_poisson: float
    reason_code: str | None
    dpmo_upper_95: float | None


class DpmoOut(BaseModel):
    rows: list[DpmoRowOut]
    shift_convention: float


class ZShiftIn(BaseModel):
    z_st: float
    shift: float = 1.5


class ZShiftOut(BaseModel):
    z_lt: float
    ppm_lt: float


class TaguchiIn(BaseModel):
    y: float
    target: float
    limit: float
    cost_at_limit: float


class TaguchiCalcOut(BaseModel):
    k: float
    loss: float


class LossOut(BaseModel):
    k_low: float | None
    k_high: float | None
    currency: str
    avg_loss_per_unit: float
    total_loss: float
    loss_from_variance: float
    loss_from_offset: float
    n: int
    note: str = "Model-based loss, not booked cost"
    label: str = "model, not booked cost"
