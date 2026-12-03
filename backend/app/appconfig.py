"""APP_CONFIG: environment variable holding JSON, e.g.
{"warehouse": "SPC_WH", "GOOD_QUALITY_CODES": [192], "MAX_ROWS": 200000}
GOOD_QUALITY_CODES is required (no default is assumed). MAX_ROWS defaults to 200000."""
import json
import logging
import os
from dataclasses import dataclass

DEFAULT_MAX_ROWS = 200_000


class AppConfigError(RuntimeError):
    pass


@dataclass(frozen=True)
class AppConfig:
    good_quality_codes: tuple[float, ...]
    max_rows: int


def get_app_config() -> AppConfig:
    raw = os.environ.get("APP_CONFIG")
    if raw is None:
        raise AppConfigError("APP_CONFIG environment variable is not set")
    cfg = json.loads(raw)
    if "GOOD_QUALITY_CODES" not in cfg:
        raise AppConfigError("APP_CONFIG.GOOD_QUALITY_CODES is required")
    codes = cfg["GOOD_QUALITY_CODES"]
    if not isinstance(codes, list) or not codes:
        raise AppConfigError("APP_CONFIG.GOOD_QUALITY_CODES must be a non-empty list")
    max_rows = int(cfg.get("MAX_ROWS", DEFAULT_MAX_ROWS))
    if max_rows < 1:
        raise AppConfigError("APP_CONFIG.MAX_ROWS must be >= 1")
    return AppConfig(tuple(codes), max_rows)


def get_max_rows() -> int:
    """MAX_ROWS only (APP_CONFIG.GOOD_QUALITY_CODES is not needed for uploads)."""
    raw = os.environ.get("APP_CONFIG")
    cfg = json.loads(raw) if raw else {}
    max_rows = int(cfg.get("MAX_ROWS", DEFAULT_MAX_ROWS))
    if max_rows < 1:
        raise AppConfigError("APP_CONFIG.MAX_ROWS must be >= 1")
    return max_rows


def get_limit_comparison() -> str:
    """APP_CONFIG.LIMIT_COMPARISON: 'strict' (default) or 'inclusive'."""
    raw = os.environ.get("APP_CONFIG")
    value = (json.loads(raw) if raw else {}).get("LIMIT_COMPARISON", "strict")
    if value not in ("strict", "inclusive"):
        raise AppConfigError("APP_CONFIG.LIMIT_COMPARISON must be 'strict' or 'inclusive'")
    return value


DEFAULT_AUTOCORR_R1_LIMIT = 0.5
_log = logging.getLogger(__name__)


def get_autocorr_r1_limit() -> float:
    """APP_CONFIG.AUTOCORR_R1_LIMIT (default 0.5): the lag-1 autocorrelation above which the SEM / mean-interval
    independence warning is raised. A missing key falls back to the documented default and says so in the log."""
    raw = os.environ.get("APP_CONFIG")
    cfg = json.loads(raw) if raw else {}
    if "AUTOCORR_R1_LIMIT" not in cfg:
        _log.info("APP_CONFIG.AUTOCORR_R1_LIMIT not set: using the default %s", DEFAULT_AUTOCORR_R1_LIMIT)
        return DEFAULT_AUTOCORR_R1_LIMIT
    value = cfg["AUTOCORR_R1_LIMIT"]
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not 0.0 < value < 1.0:
        raise AppConfigError("APP_CONFIG.AUTOCORR_R1_LIMIT must be a number between 0 and 1")
    return float(value)


DEFAULT_S2_ALPHA = 0.0027


def get_s2_alpha() -> float:
    """APP_CONFIG.S2_ALPHA (default 0.0027): the two-sided false-alarm probability of the S^2 chart's chi-square limits. Must satisfy 0 < alpha < 1."""
    raw = os.environ.get("APP_CONFIG")
    value = (json.loads(raw) if raw else {}).get("S2_ALPHA", DEFAULT_S2_ALPHA)
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not 0.0 < value < 1.0:
        raise AppConfigError("APP_CONFIG.S2_ALPHA must be a number strictly between 0 and 1")
    return float(value)


DEFAULT_MAMR_MAX_SPAN = 50      # chosen default (the guardrail says "a configured maximum" without a number): change it with APP_CONFIG.MAMR_MAX_SPAN


def get_mamr_max_span() -> int:
    """APP_CONFIG.MAMR_MAX_SPAN (default 50): the largest moving-average span w a MAMR chart may use. A whole number >= 2."""
    raw = os.environ.get("APP_CONFIG")
    value = (json.loads(raw) if raw else {}).get("MAMR_MAX_SPAN", DEFAULT_MAMR_MAX_SPAN)
    if isinstance(value, bool) or not isinstance(value, int) or value < 2:
        raise AppConfigError("APP_CONFIG.MAMR_MAX_SPAN must be a whole number >= 2")
    return int(value)


DEFAULT_TREND_EXTRAPOLATION_MULTIPLE = 2.0   # chosen default (the guardrail says "a configured multiple" without a number): APP_CONFIG.TREND_EXTRAPOLATION_MULTIPLE


def get_trend_extrapolation_multiple() -> float:
    """APP_CONFIG.TREND_EXTRAPOLATION_MULTIPLE (default 2): a projection beyond this multiple of the fitted t range carries extrapolation_warning."""
    raw = os.environ.get("APP_CONFIG")
    value = (json.loads(raw) if raw else {}).get("TREND_EXTRAPOLATION_MULTIPLE", DEFAULT_TREND_EXTRAPOLATION_MULTIPLE)
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not value > 1.0:
        raise AppConfigError("APP_CONFIG.TREND_EXTRAPOLATION_MULTIPLE must be a number > 1")
    return float(value)


DEFAULT_MAMR_GAP_MULTIPLE = 3.0


def get_mamr_gap_multiple() -> float:
    """APP_CONFIG.MAMR_GAP_MULTIPLE (default 3): a gap longer than this multiple of the median reading interval restarts the
    moving-average window."""
    raw = os.environ.get("APP_CONFIG")
    value = (json.loads(raw) if raw else {}).get("MAMR_GAP_MULTIPLE", DEFAULT_MAMR_GAP_MULTIPLE)
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not value > 0:
        raise AppConfigError("APP_CONFIG.MAMR_GAP_MULTIPLE must be a number > 0")
    return float(value)


def get_zmr_historical() -> dict[str, tuple[float, float]]:
    """APP_CONFIG.ZMR_HISTORICAL = {"<product_id>": {"target": T, "sigma": s}}: product centre and within sigma entered in
    configuration (they replace the baseline values of the short-run Z-MR chart). Returns {product_id: (target, sigma)}."""
    import math
    raw = os.environ.get("APP_CONFIG")
    cfg = (json.loads(raw) if raw else {}).get("ZMR_HISTORICAL", {})
    if not isinstance(cfg, dict):
        raise AppConfigError("APP_CONFIG.ZMR_HISTORICAL must be an object {product_id: {target, sigma}}")
    out: dict[str, tuple[float, float]] = {}
    for product, v in cfg.items():
        if isinstance(v, dict) and v.get("target") is None and "sigma" in v:
            from app.errors import PreconditionFailed
            raise PreconditionFailed("TARGET_MISSING", f"product {product!r} has no target T_p: the short-run chart cannot standardise its readings without one",
                                     product_id=str(product))
        try:
            target, sigma = float(v["target"]), float(v["sigma"])
        except (KeyError, TypeError, ValueError):
            raise AppConfigError(f"APP_CONFIG.ZMR_HISTORICAL[{product!r}] needs numeric target and sigma") from None
        if not (math.isfinite(target) and math.isfinite(sigma) and sigma >= 0):
            raise AppConfigError(f"APP_CONFIG.ZMR_HISTORICAL[{product!r}]: target must be finite and sigma >= 0")
        out[str(product)] = (target, sigma)
    return out


def get_action_reset_event_types() -> list[str]:
    """APP_CONFIG.ACTION_RESET_EVENT_TYPES (default ['CORRECTIVE_ACTION']): FACT_EVENT types that restart the time-weighted
    charts (EWMA, CUSUM) after a signal. The earlier key EWMA_RESET_EVENT_TYPES is still read when ACTION_RESET_EVENT_TYPES is absent."""
    raw = os.environ.get("APP_CONFIG")
    cfg = json.loads(raw) if raw else {}
    key = "ACTION_RESET_EVENT_TYPES" if "ACTION_RESET_EVENT_TYPES" in cfg else "EWMA_RESET_EVENT_TYPES"
    value = cfg.get(key, ["CORRECTIVE_ACTION"])
    if not isinstance(value, list) or not value or not all(isinstance(v, str) and v.strip() for v in value):
        raise AppConfigError(f"APP_CONFIG.{key} must be a non-empty list of event type names")
    return value


get_ewma_reset_event_types = get_action_reset_event_types      # earlier name


GAP_UNIT_SECONDS = {"seconds": 1.0, "minutes": 60.0, "hours": 3600.0, "days": 86400.0}


def get_g_chart_config() -> tuple[str, list[str] | None]:
    """(gap unit, event types) of the G chart: APP_CONFIG.G_CHART_GAP_UNIT ('seconds' | 'minutes' | 'hours' | 'days', default 'days': the gap
    is the whole number of those units between successive events) and G_CHART_EVENT_TYPES (list of FACT_EVENT types; absent = every event
    of the machine)."""
    raw = os.environ.get("APP_CONFIG")
    cfg = json.loads(raw) if raw else {}
    unit = cfg.get("G_CHART_GAP_UNIT", "days")
    if unit not in GAP_UNIT_SECONDS:
        raise AppConfigError(f"APP_CONFIG.G_CHART_GAP_UNIT must be one of {list(GAP_UNIT_SECONDS)}")
    types = cfg.get("G_CHART_EVENT_TYPES")
    if types is not None and (not isinstance(types, list) or not types or not all(isinstance(v, str) and v.strip() for v in types)):
        raise AppConfigError("APP_CONFIG.G_CHART_EVENT_TYPES must be a non-empty list of event type names")
    return unit, types


def get_t_chart_config() -> tuple[str, list[str] | None]:
    """(time unit, event types) of the T chart: APP_CONFIG.T_CHART_TIME_UNIT ('seconds' | 'minutes' | 'hours' | 'days', default 'hours': the
    interval is the fractional number of those units between successive events) and T_CHART_EVENT_TYPES (absent = every event of the machine)."""
    raw = os.environ.get("APP_CONFIG")
    cfg = json.loads(raw) if raw else {}
    unit = cfg.get("T_CHART_TIME_UNIT", "hours")
    if unit not in GAP_UNIT_SECONDS:
        raise AppConfigError(f"APP_CONFIG.T_CHART_TIME_UNIT must be one of {list(GAP_UNIT_SECONDS)}")
    types = cfg.get("T_CHART_EVENT_TYPES")
    if types is not None and (not isinstance(types, list) or not types or not all(isinstance(v, str) and v.strip() for v in types)):
        raise AppConfigError("APP_CONFIG.T_CHART_EVENT_TYPES must be a non-empty list of event type names")
    return unit, types


def get_demerit_critical_classes() -> list[str]:
    """APP_CONFIG.DEMERIT_CRITICAL_CLASSES (default none): defect class names whose every occurrence raises its own D_CRITICAL_DEFECT
    alert on the demerit chart, whatever the weighted score."""
    raw = os.environ.get("APP_CONFIG")
    value = (json.loads(raw) if raw else {}).get("DEMERIT_CRITICAL_CLASSES", [])
    if not isinstance(value, list) or not all(isinstance(v, str) and v.strip() for v in value):
        raise AppConfigError("APP_CONFIG.DEMERIT_CRITICAL_CLASSES must be a list of class names")
    return value


def get_ccc_config() -> tuple[list[str] | None, int | None]:
    """(event types, run length k) of the CCC chart: APP_CONFIG.CCC_EVENT_TYPES (FACT_EVENT types that mark a defective item; absent = every
    event of the machine) and CCC_RUN_BELOW_MEDIAN (integer >= 2: k consecutive counts below the median signal deterioration; absent = off)."""
    raw = os.environ.get("APP_CONFIG")
    cfg = json.loads(raw) if raw else {}
    types = cfg.get("CCC_EVENT_TYPES")
    if types is not None and (not isinstance(types, list) or not types or not all(isinstance(v, str) and v.strip() for v in types)):
        raise AppConfigError("APP_CONFIG.CCC_EVENT_TYPES must be a non-empty list of event type names")
    k = cfg.get("CCC_RUN_BELOW_MEDIAN")
    if k is not None and (isinstance(k, bool) or not isinstance(k, int) or k < 2):
        raise AppConfigError("APP_CONFIG.CCC_RUN_BELOW_MEDIAN must be an integer >= 2")
    return types, k


def get_sigma_shift() -> float:
    """APP_CONFIG.SIGMA_SHIFT (default 1.5, allowed 0 .. 2): the conventional long-term shift added to a long-term Z_bench for the sigma level."""
    raw = os.environ.get("APP_CONFIG")
    v = (json.loads(raw) if raw else {}).get("SIGMA_SHIFT", 1.5)
    if isinstance(v, bool) or not isinstance(v, (int, float)) or not 0 <= v <= 2:
        raise AppConfigError("APP_CONFIG.SIGMA_SHIFT must be a number between 0 and 2")
    return float(v)


SIGMA_CONVENTIONS = ("s", "c4")


def get_sigma_convention() -> str:
    """APP_CONFIG.SIGMA_CONVENTION (default 's'): overall sigma is the plain sample s ('s', the AIAG Pp / Ppk convention) or s / c4(N) ('c4').
    Checked at start-up: an unknown value stops the application instead of silently using the default."""
    raw = os.environ.get("APP_CONFIG")
    v = (json.loads(raw) if raw else {}).get("SIGMA_CONVENTION", "s")
    if v not in SIGMA_CONVENTIONS:
        raise AppConfigError(f"APP_CONFIG.SIGMA_CONVENTION must be one of {SIGMA_CONVENTIONS}, got {v!r}")
    return v


def get_positive_int(name: str, default: int) -> int:
    """APP_CONFIG.<name> as a positive whole number (default when unset); 0, negative, text, boolean or fractional -> AppConfigError."""
    raw = os.environ.get("APP_CONFIG")
    cfg = json.loads(raw) if raw else {}
    if name not in cfg or cfg[name] is None:
        return default
    v = cfg[name]
    if isinstance(v, bool) or not isinstance(v, int) or v <= 0:
        raise AppConfigError(f"APP_CONFIG.{name} must be a positive whole number")
    return v


def get_status_window_points() -> int:
    """APP_CONFIG.STATUS_WINDOW_POINTS (default 25): how many of the latest points the chart status looks at."""
    return get_positive_int("STATUS_WINDOW_POINTS", 25)


def get_subgroup_max_span_s() -> int | None:
    """APP_CONFIG.SUBGROUP_MAX_SPAN_S (positive duration in seconds; unset = no span check)."""
    return get_positive_int("SUBGROUP_MAX_SPAN_S", 0) or None


def get_adjustment_lookback_points() -> int:
    """APP_CONFIG.ADJUSTMENT_LOOKBACK_POINTS (default 10): how many plotted points before an adjustment a signal may lie and still warrant it."""
    return get_positive_int("ADJUSTMENT_LOOKBACK_POINTS", 10)


def get_min_points_for_limits() -> int:
    """APP_CONFIG.MIN_POINTS_FOR_LIMITS (default 20): the baseline size below which limits are trial and freezing needs an override."""
    return get_positive_int("MIN_POINTS_FOR_LIMITS", 20)


def get_study_validity_days() -> int:
    """APP_CONFIG.STUDY_VALIDITY_DAYS (default 365): how long a measurement-system study stays valid."""
    return get_positive_int("STUDY_VALIDITY_DAYS", 365)


def validate_startup() -> None:
    """Fail fast: validate the settings that change numbers (called when the application starts). Unset APP_CONFIG is fine (defaults)."""
    get_sigma_convention()
    get_sigma_shift()
    get_status_window_points()
    get_subgroup_max_span_s()
    get_adjustment_lookback_points()
    get_min_points_for_limits()
    get_study_validity_days()
    get_event_types()
    get_exclusion_codes()


def get_grr_spread_multiplier() -> float:
    """APP_CONFIG.GRR_SPREAD_MULTIPLIER (6 | 5.15, default 6): the spread multiplier of %tolerance, recorded with the result."""
    raw = os.environ.get("APP_CONFIG")
    v = (json.loads(raw) if raw else {}).get("GRR_SPREAD_MULTIPLIER", 6)
    if isinstance(v, bool) or v not in (6, 5.15):
        raise AppConfigError("APP_CONFIG.GRR_SPREAD_MULTIPLIER must be 6 or 5.15")
    return float(v)


def get_reliability_config() -> dict:
    """APP_CONFIG keys of the asset reliability report: FAILURE_EVENT_TYPES (default FAILURE, BREAKDOWN), PLANNED_EVENT_TYPES (default PLANNED_STOP,
    MAINTENANCE) and MICRO_STOP_MINUTES (default 0 = off: failures shorter than this are counted separately as micro-stops)."""
    raw = os.environ.get("APP_CONFIG")
    cfg = json.loads(raw) if raw else {}
    out = {"failure": cfg.get("FAILURE_EVENT_TYPES", ["FAILURE", "BREAKDOWN"]), "planned": cfg.get("PLANNED_EVENT_TYPES", ["PLANNED_STOP", "MAINTENANCE"]),
           "micro": cfg.get("MICRO_STOP_MINUTES", 0)}
    for k in ("failure", "planned"):
        if not isinstance(out[k], list) or not all(isinstance(v, str) and v.strip() for v in out[k]):
            raise AppConfigError(f"APP_CONFIG {'FAILURE' if k == 'failure' else 'PLANNED'}_EVENT_TYPES must be a list of event type names")
    if isinstance(out["micro"], bool) or not isinstance(out["micro"], (int, float)) or out["micro"] < 0:
        raise AppConfigError("APP_CONFIG.MICRO_STOP_MINUTES must be a number >= 0")
    return out


def get_copq_includes_appraisal() -> bool:
    """APP_CONFIG.COPQ_INCLUDES_APPRAISAL (default false)."""
    raw = os.environ.get("APP_CONFIG")
    v = (json.loads(raw) if raw else {}).get("COPQ_INCLUDES_APPRAISAL", False)
    if not isinstance(v, bool):
        raise AppConfigError("APP_CONFIG.COPQ_INCLUDES_APPRAISAL must be true or false")
    return v


def get_false_alarm_arl0_min() -> float:
    """APP_CONFIG.FALSE_ALARM_ARL0_MIN (default 100): enabling a rule set whose combined in-control ARL is below this needs acknowledge_false_alarm_rate."""
    raw = os.environ.get("APP_CONFIG")
    v = (json.loads(raw) if raw else {}).get("FALSE_ALARM_ARL0_MIN", 100)
    if isinstance(v, bool) or not isinstance(v, (int, float)) or v <= 0:
        raise AppConfigError("APP_CONFIG.FALSE_ALARM_ARL0_MIN must be a number > 0")
    return float(v)


FLAG_DEFAULTS: dict[str, bool] = {}       # per-process defaults (the tests switch the guards off here)


def get_flag(name: str, default: bool = True) -> bool:
    """APP_CONFIG.<name> as a switch (FREEZE_GUARDS, EXCLUSION_GUARDS, STREAM_GUARDS, SPREAD_GATE ...); production default true."""
    raw = os.environ.get("APP_CONFIG")
    v = (json.loads(raw) if raw else {}).get(name, FLAG_DEFAULTS.get(name, default))
    return bool(v)


def get_number(name: str, default: float) -> float:
    raw = os.environ.get("APP_CONFIG")
    v = (json.loads(raw) if raw else {}).get(name, default)
    if isinstance(v, bool) or not isinstance(v, (int, float)):
        raise AppConfigError(f"APP_CONFIG.{name} must be a number")
    return float(v)


def get_sprt_truncation_multiple() -> float:
    """APP_CONFIG.SPRT_TRUNCATION_MULTIPLE (default 3): the SPRT truncation limit as a multiple of the fixed-sample size when the request gives none."""
    v = get_number("SPRT_TRUNCATION_MULTIPLE", 3.0)
    return v if v > 0 else 3.0


DEFAULT_EVENT_TYPES = ["CORRECTIVE_ACTION", "ADJUSTMENT", "ENGINEERED_ADJUSTMENT", "RESET", "CHANGEOVER", "TOOL_CHANGE", "MATERIAL_CHANGE", "SHIFT_CHANGE",
                       "FAILURE", "BREAKDOWN", "PLANNED_STOP", "MAINTENANCE", "CALIBRATION"]      # chosen default (not supplied); APP_CONFIG.EVENT_TYPES replaces it


def get_event_types() -> list[str]:
    """APP_CONFIG.EVENT_TYPES: the allow-list of FACT_EVENT types the events route accepts (free text is refused)."""
    raw = os.environ.get("APP_CONFIG")
    cfg = json.loads(raw) if raw else {}
    v = cfg.get("EVENT_TYPES", DEFAULT_EVENT_TYPES)
    if not isinstance(v, list) or not v or not all(isinstance(t, str) and t.strip() and t.strip() == t and t.upper() == t for t in v):
        raise AppConfigError("APP_CONFIG.EVENT_TYPES must be a non-empty list of upper-case event type names")
    return v


DEFAULT_EXCLUSION_CODES = ["BAD_BATCH", "MEASUREMENT_ERROR", "SETUP", "TOOL_CHANGE", "MATERIAL_CHANGE", "OPERATOR_ERROR", "EQUIPMENT_FAILURE", "KNOWN_SPECIAL_CAUSE", "OTHER"]  # chosen default


def get_exclusion_codes() -> list[str]:
    """APP_CONFIG.EXCLUSION_REASON_CODES: the allow-list of exclusion reason codes (free text is refused)."""
    raw = os.environ.get("APP_CONFIG")
    v = (json.loads(raw) if raw else {}).get("EXCLUSION_REASON_CODES", DEFAULT_EXCLUSION_CODES)
    if not isinstance(v, list) or not v or not all(isinstance(t, str) and t.strip() and t == t.upper() for t in v):
        raise AppConfigError("APP_CONFIG.EXCLUSION_REASON_CODES must be a non-empty list of upper-case codes")
    return v
