# Start of the file description: the APP_CONFIG environment variable holds the app settings as JSON text.
"""APP_CONFIG: environment variable holding JSON, e.g.
{"warehouse": "SPC_WH", "GOOD_QUALITY_CODES": [192], "MAX_ROWS": 200000}
GOOD_QUALITY_CODES is required (no default is assumed). MAX_ROWS defaults to 200000."""
# Import json, used to read the settings text.
import json
# Import logging, used to write notes to the log.
import logging
# Import os, used to read environment variables.
import os
# Import dataclass, a shortcut for making simple data holder classes.
from dataclasses import dataclass

# The default largest number of rows for one request.
DEFAULT_MAX_ROWS = 200_000


# Define the error for a bad or missing setting.
class AppConfigError(RuntimeError):
    # Nothing more is needed in this error class.
    pass


# Mark the next class as a frozen data class, so its values cannot change after it is made.
@dataclass(frozen=True)
# Define the class that holds the main settings.
class AppConfig:
    # The quality codes that count as good readings.
    good_quality_codes: tuple[float, ...]
    # The largest number of rows allowed.
    max_rows: int


# Define the function that reads the main settings.
def get_app_config() -> AppConfig:
    # Read the APP_CONFIG text from the environment.
    raw = os.environ.get("APP_CONFIG")
    # If it is not set at all, do the next line.
    if raw is None:
        # Refuse because the settings are required.
        raise AppConfigError("APP_CONFIG environment variable is not set")
    # Turn the text into a dictionary.
    cfg = json.loads(raw)
    # If the good quality codes are missing, do the next line.
    if "GOOD_QUALITY_CODES" not in cfg:
        # Refuse because they are required.
        raise AppConfigError("APP_CONFIG.GOOD_QUALITY_CODES is required")
    # Read the good quality codes.
    codes = cfg["GOOD_QUALITY_CODES"]
    # If they are not a list, or the list is empty, do the next line.
    if not isinstance(codes, list) or not codes:
        # Refuse because they must be a non-empty list.
        raise AppConfigError("APP_CONFIG.GOOD_QUALITY_CODES must be a non-empty list")
    # Read the largest number of rows, using the default if it is not set.
    max_rows = int(cfg.get("MAX_ROWS", DEFAULT_MAX_ROWS))
    # If it is less than 1, do the next line.
    if max_rows < 1:
        # Refuse because it must be at least 1.
        raise AppConfigError("APP_CONFIG.MAX_ROWS must be >= 1")
    # Return the settings as one object.
    return AppConfig(tuple(codes), max_rows)


# Define the function that reads only the largest number of rows.
def get_max_rows() -> int:
    # Description text: the quality codes are not needed for uploads.
    """MAX_ROWS only (APP_CONFIG.GOOD_QUALITY_CODES is not needed for uploads)."""
    # Read the APP_CONFIG text from the environment.
    raw = os.environ.get("APP_CONFIG")
    # Turn it into a dictionary, or an empty one if it is not set.
    cfg = json.loads(raw) if raw else {}
    # Read the largest number of rows, using the default if it is not set.
    max_rows = int(cfg.get("MAX_ROWS", DEFAULT_MAX_ROWS))
    # If it is less than 1, do the next line.
    if max_rows < 1:
        # Refuse because it must be at least 1.
        raise AppConfigError("APP_CONFIG.MAX_ROWS must be >= 1")
    # Return the number of rows.
    return max_rows


# Define the function that reads how limits are compared.
def get_limit_comparison() -> str:
    # Description text: strict (the default) or inclusive.
    """APP_CONFIG.LIMIT_COMPARISON: 'strict' (default) or 'inclusive'."""
    # Read the APP_CONFIG text from the environment.
    raw = os.environ.get("APP_CONFIG")
    # Read the setting, using "strict" if it is not set.
    value = (json.loads(raw) if raw else {}).get("LIMIT_COMPARISON", "strict")
    # If it is not one of the two allowed words, do the next line.
    if value not in ("strict", "inclusive"):
        # Refuse with a clear message.
        raise AppConfigError("APP_CONFIG.LIMIT_COMPARISON must be 'strict' or 'inclusive'")
    # Return the setting.
    return value


# The default limit for the lag-1 autocorrelation warning.
DEFAULT_AUTOCORR_R1_LIMIT = 0.5
# Create a logger for this file.
_log = logging.getLogger(__name__)


# Define the function that reads the autocorrelation limit.
def get_autocorr_r1_limit() -> float:
    # Description text: above this limit, a warning says the readings are not independent.
    """APP_CONFIG.AUTOCORR_R1_LIMIT (default 0.5): the lag-1 autocorrelation above which the SEM / mean-interval
    independence warning is raised. A missing key falls back to the documented default and says so in the log."""
    # Read the APP_CONFIG text from the environment.
    raw = os.environ.get("APP_CONFIG")
    # Turn it into a dictionary, or an empty one if it is not set.
    cfg = json.loads(raw) if raw else {}
    # If the setting is not given, do the next lines.
    if "AUTOCORR_R1_LIMIT" not in cfg:
        # Write a note in the log that the default is used.
        _log.info("APP_CONFIG.AUTOCORR_R1_LIMIT not set: using the default %s", DEFAULT_AUTOCORR_R1_LIMIT)
        # Return the default.
        return DEFAULT_AUTOCORR_R1_LIMIT
    # Read the given value.
    value = cfg["AUTOCORR_R1_LIMIT"]
    # If it is not a number between 0 and 1, do the next line.
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not 0.0 < value < 1.0:
        # Refuse with a clear message.
        raise AppConfigError("APP_CONFIG.AUTOCORR_R1_LIMIT must be a number between 0 and 1")
    # Return the value as a decimal number.
    return float(value)


# The default false alarm chance of the S-squared chart.
DEFAULT_S2_ALPHA = 0.0027


# Define the function that reads the S-squared false alarm chance.
def get_s2_alpha() -> float:
    # Description text: it must be strictly between 0 and 1.
    """APP_CONFIG.S2_ALPHA (default 0.0027): the two-sided false-alarm probability of the S^2 chart's chi-square limits. Must satisfy 0 < alpha < 1."""
    # Read the APP_CONFIG text from the environment.
    raw = os.environ.get("APP_CONFIG")
    # Read the setting, using the default if it is not set.
    value = (json.loads(raw) if raw else {}).get("S2_ALPHA", DEFAULT_S2_ALPHA)
    # If it is not a number between 0 and 1, do the next line.
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not 0.0 < value < 1.0:
        # Refuse with a clear message.
        raise AppConfigError("APP_CONFIG.S2_ALPHA must be a number strictly between 0 and 1")
    # Return the value as a decimal number.
    return float(value)


# The default largest span of a moving average chart, a developer choice that can be changed.
DEFAULT_MAMR_MAX_SPAN = 50      # chosen default (the guardrail says "a configured maximum" without a number): change it with APP_CONFIG.MAMR_MAX_SPAN


# Define the function that reads the largest moving average span.
def get_mamr_max_span() -> int:
    # Description text: a whole number of at least 2.
    """APP_CONFIG.MAMR_MAX_SPAN (default 50): the largest moving-average span w a MAMR chart may use. A whole number >= 2."""
    # Read the APP_CONFIG text from the environment.
    raw = os.environ.get("APP_CONFIG")
    # Read the setting, using the default if it is not set.
    value = (json.loads(raw) if raw else {}).get("MAMR_MAX_SPAN", DEFAULT_MAMR_MAX_SPAN)
    # If it is not a whole number of at least 2, do the next line.
    if isinstance(value, bool) or not isinstance(value, int) or value < 2:
        # Refuse with a clear message.
        raise AppConfigError("APP_CONFIG.MAMR_MAX_SPAN must be a whole number >= 2")
    # Return the value as a whole number.
    return int(value)


# The default multiple for extrapolating a trend, a developer choice that can be changed.
DEFAULT_TREND_EXTRAPOLATION_MULTIPLE = 2.0   # chosen default (the guardrail says "a configured multiple" without a number): APP_CONFIG.TREND_EXTRAPOLATION_MULTIPLE


# Define the function that reads the trend extrapolation multiple.
def get_trend_extrapolation_multiple() -> float:
    # Description text: a projection beyond this multiple carries a warning.
    """APP_CONFIG.TREND_EXTRAPOLATION_MULTIPLE (default 2): a projection beyond this multiple of the fitted t range carries extrapolation_warning."""
    # Read the APP_CONFIG text from the environment.
    raw = os.environ.get("APP_CONFIG")
    # Read the setting, using the default if it is not set.
    value = (json.loads(raw) if raw else {}).get("TREND_EXTRAPOLATION_MULTIPLE", DEFAULT_TREND_EXTRAPOLATION_MULTIPLE)
    # If it is not a number above 1, do the next line.
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not value > 1.0:
        # Refuse with a clear message.
        raise AppConfigError("APP_CONFIG.TREND_EXTRAPOLATION_MULTIPLE must be a number > 1")
    # Return the value as a decimal number.
    return float(value)


# The default gap multiple of the moving average chart.
DEFAULT_MAMR_GAP_MULTIPLE = 3.0


# Define the function that reads the moving average gap multiple.
def get_mamr_gap_multiple() -> float:
    # Description text: a longer gap restarts the moving average window.
    """APP_CONFIG.MAMR_GAP_MULTIPLE (default 3): a gap longer than this multiple of the median reading interval restarts the
    moving-average window."""
    # Read the APP_CONFIG text from the environment.
    raw = os.environ.get("APP_CONFIG")
    # Read the setting, using the default if it is not set.
    value = (json.loads(raw) if raw else {}).get("MAMR_GAP_MULTIPLE", DEFAULT_MAMR_GAP_MULTIPLE)
    # If it is not a number above 0, do the next line.
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not value > 0:
        # Refuse with a clear message.
        raise AppConfigError("APP_CONFIG.MAMR_GAP_MULTIPLE must be a number > 0")
    # Return the value as a decimal number.
    return float(value)


# Define the function that reads the historical values of the short-run chart.
def get_zmr_historical() -> dict[str, tuple[float, float]]:
    # Description text: product centre and sigma typed in the settings; it returns a dictionary of pairs.
    """APP_CONFIG.ZMR_HISTORICAL = {"<product_id>": {"target": T, "sigma": s}}: product centre and within sigma entered in
    configuration (they replace the baseline values of the short-run Z-MR chart). Returns {product_id: (target, sigma)}."""
    # Import math here, where it is needed.
    import math
    # Read the APP_CONFIG text from the environment.
    raw = os.environ.get("APP_CONFIG")
    # Read the setting, or an empty one if it is not set.
    cfg = (json.loads(raw) if raw else {}).get("ZMR_HISTORICAL", {})
    # If it is not a dictionary, do the next line.
    if not isinstance(cfg, dict):
        # Refuse with a clear message.
        raise AppConfigError("APP_CONFIG.ZMR_HISTORICAL must be an object {product_id: {target, sigma}}")
    # Start an empty answer.
    out: dict[str, tuple[float, float]] = {}
    # Go through each product and its values.
    for product, v in cfg.items():
        # If the product has a sigma but no target, do the next lines.
        if isinstance(v, dict) and v.get("target") is None and "sigma" in v:
            # Import the error here, where it is needed.
            from app.errors import PreconditionFailed
            # Refuse because the short-run chart cannot standardise without a target.
            raise PreconditionFailed("TARGET_MISSING", f"product {product!r} has no target T_p: the short-run chart cannot standardise its readings without one",
                                     # Add the product id to the error.
                                     product_id=str(product))
        # Start a block that catches bad values.
        try:
            # Read the target and the sigma as numbers.
            target, sigma = float(v["target"]), float(v["sigma"])
        # If a value is missing or not a number, catch that error.
        except (KeyError, TypeError, ValueError):
            # Refuse with a clear message.
            raise AppConfigError(f"APP_CONFIG.ZMR_HISTORICAL[{product!r}] needs numeric target and sigma") from None
        # If the target or the sigma is not finite, or sigma is negative, do the next line.
        if not (math.isfinite(target) and math.isfinite(sigma) and sigma >= 0):
            # Refuse with a clear message.
            raise AppConfigError(f"APP_CONFIG.ZMR_HISTORICAL[{product!r}]: target must be finite and sigma >= 0")
        # Store the pair for this product.
        out[str(product)] = (target, sigma)
    # Return the dictionary.
    return out


# Define the function that reads the event types that restart a chart.
def get_action_reset_event_types() -> list[str]:
    # Description text: the default is corrective action; an earlier setting name is still read.
    """APP_CONFIG.ACTION_RESET_EVENT_TYPES (default ['CORRECTIVE_ACTION']): FACT_EVENT types that restart the time-weighted
    charts (EWMA, CUSUM) after a signal. The earlier key EWMA_RESET_EVENT_TYPES is still read when ACTION_RESET_EVENT_TYPES is absent."""
    # Read the APP_CONFIG text from the environment.
    raw = os.environ.get("APP_CONFIG")
    # Turn it into a dictionary, or an empty one if it is not set.
    cfg = json.loads(raw) if raw else {}
    # Pick the new setting name if it is given, otherwise the earlier name.
    key = "ACTION_RESET_EVENT_TYPES" if "ACTION_RESET_EVENT_TYPES" in cfg else "EWMA_RESET_EVENT_TYPES"
    # Read the list, using the default if it is not set.
    value = cfg.get(key, ["CORRECTIVE_ACTION"])
    # If it is not a non-empty list of names, do the next line.
    if not isinstance(value, list) or not value or not all(isinstance(v, str) and v.strip() for v in value):
        # Refuse with a clear message.
        raise AppConfigError(f"APP_CONFIG.{key} must be a non-empty list of event type names")
    # Return the list.
    return value


# Keep the earlier function name working.
get_ewma_reset_event_types = get_action_reset_event_types      # earlier name


# The number of seconds in each time unit.
GAP_UNIT_SECONDS = {"seconds": 1.0, "minutes": 60.0, "hours": 3600.0, "days": 86400.0}


# Define the function that reads the G chart settings.
def get_g_chart_config() -> tuple[str, list[str] | None]:
    # Description text: the gap unit and the event types.
    """(gap unit, event types) of the G chart: APP_CONFIG.G_CHART_GAP_UNIT ('seconds' | 'minutes' | 'hours' | 'days', default 'days': the gap
    is the whole number of those units between successive events) and G_CHART_EVENT_TYPES (list of FACT_EVENT types; absent = every event
    of the machine)."""
    # Read the APP_CONFIG text from the environment.
    raw = os.environ.get("APP_CONFIG")
    # Turn it into a dictionary, or an empty one if it is not set.
    cfg = json.loads(raw) if raw else {}
    # Read the gap unit, using days if it is not set.
    unit = cfg.get("G_CHART_GAP_UNIT", "days")
    # If it is not a known unit, do the next line.
    if unit not in GAP_UNIT_SECONDS:
        # Refuse and list the allowed units.
        raise AppConfigError(f"APP_CONFIG.G_CHART_GAP_UNIT must be one of {list(GAP_UNIT_SECONDS)}")
    # Read the event types, which may be empty.
    types = cfg.get("G_CHART_EVENT_TYPES")
    # If they are given but are not a non-empty list of names, do the next line.
    if types is not None and (not isinstance(types, list) or not types or not all(isinstance(v, str) and v.strip() for v in types)):
        # Refuse with a clear message.
        raise AppConfigError("APP_CONFIG.G_CHART_EVENT_TYPES must be a non-empty list of event type names")
    # Return the unit and the event types.
    return unit, types


# Define the function that reads the T chart settings.
def get_t_chart_config() -> tuple[str, list[str] | None]:
    # Description text: the time unit and the event types.
    """(time unit, event types) of the T chart: APP_CONFIG.T_CHART_TIME_UNIT ('seconds' | 'minutes' | 'hours' | 'days', default 'hours': the
    interval is the fractional number of those units between successive events) and T_CHART_EVENT_TYPES (absent = every event of the machine)."""
    # Read the APP_CONFIG text from the environment.
    raw = os.environ.get("APP_CONFIG")
    # Turn it into a dictionary, or an empty one if it is not set.
    cfg = json.loads(raw) if raw else {}
    # Read the time unit, using hours if it is not set.
    unit = cfg.get("T_CHART_TIME_UNIT", "hours")
    # If it is not a known unit, do the next line.
    if unit not in GAP_UNIT_SECONDS:
        # Refuse and list the allowed units.
        raise AppConfigError(f"APP_CONFIG.T_CHART_TIME_UNIT must be one of {list(GAP_UNIT_SECONDS)}")
    # Read the event types, which may be empty.
    types = cfg.get("T_CHART_EVENT_TYPES")
    # If they are given but are not a non-empty list of names, do the next line.
    if types is not None and (not isinstance(types, list) or not types or not all(isinstance(v, str) and v.strip() for v in types)):
        # Refuse with a clear message.
        raise AppConfigError("APP_CONFIG.T_CHART_EVENT_TYPES must be a non-empty list of event type names")
    # Return the unit and the event types.
    return unit, types


# Define the function that reads the critical defect classes of the demerit chart.
def get_demerit_critical_classes() -> list[str]:
    # Description text: every occurrence of these classes raises its own alert.
    """APP_CONFIG.DEMERIT_CRITICAL_CLASSES (default none): defect class names whose every occurrence raises its own D_CRITICAL_DEFECT
    alert on the demerit chart, whatever the weighted score."""
    # Read the APP_CONFIG text from the environment.
    raw = os.environ.get("APP_CONFIG")
    # Read the setting, using an empty list if it is not set.
    value = (json.loads(raw) if raw else {}).get("DEMERIT_CRITICAL_CLASSES", [])
    # If it is not a list of names, do the next line.
    if not isinstance(value, list) or not all(isinstance(v, str) and v.strip() for v in value):
        # Refuse with a clear message.
        raise AppConfigError("APP_CONFIG.DEMERIT_CRITICAL_CLASSES must be a list of class names")
    # Return the list.
    return value


# Define the function that reads the CCC chart settings.
def get_ccc_config() -> tuple[list[str] | None, int | None]:
    # Description text: the event types that mark a defective item and the run length.
    """(event types, run length k) of the CCC chart: APP_CONFIG.CCC_EVENT_TYPES (FACT_EVENT types that mark a defective item; absent = every
    event of the machine) and CCC_RUN_BELOW_MEDIAN (integer >= 2: k consecutive counts below the median signal deterioration; absent = off)."""
    # Read the APP_CONFIG text from the environment.
    raw = os.environ.get("APP_CONFIG")
    # Turn it into a dictionary, or an empty one if it is not set.
    cfg = json.loads(raw) if raw else {}
    # Read the event types, which may be empty.
    types = cfg.get("CCC_EVENT_TYPES")
    # If they are given but are not a non-empty list of names, do the next line.
    if types is not None and (not isinstance(types, list) or not types or not all(isinstance(v, str) and v.strip() for v in types)):
        # Refuse with a clear message.
        raise AppConfigError("APP_CONFIG.CCC_EVENT_TYPES must be a non-empty list of event type names")
    # Read the run length, which may be empty.
    k = cfg.get("CCC_RUN_BELOW_MEDIAN")
    # If it is given but is not a whole number of at least 2, do the next line.
    if k is not None and (isinstance(k, bool) or not isinstance(k, int) or k < 2):
        # Refuse with a clear message.
        raise AppConfigError("APP_CONFIG.CCC_RUN_BELOW_MEDIAN must be an integer >= 2")
    # Return the event types and the run length.
    return types, k


# Define the function that reads the sigma shift.
def get_sigma_shift() -> float:
    # Description text: the usual long-term shift added to the long-term Z; the default is 1.5.
    """APP_CONFIG.SIGMA_SHIFT (default 1.5, allowed 0 .. 2): the conventional long-term shift added to a long-term Z_bench for the sigma level."""
    # Read the APP_CONFIG text from the environment.
    raw = os.environ.get("APP_CONFIG")
    # Read the setting, using 1.5 if it is not set.
    v = (json.loads(raw) if raw else {}).get("SIGMA_SHIFT", 1.5)
    # If it is not a number from 0 to 2, do the next line.
    if isinstance(v, bool) or not isinstance(v, (int, float)) or not 0 <= v <= 2:
        # Refuse with a clear message.
        raise AppConfigError("APP_CONFIG.SIGMA_SHIFT must be a number between 0 and 2")
    # Return the value as a decimal number.
    return float(v)


# The two allowed ways to estimate the overall sigma.
SIGMA_CONVENTIONS = ("s", "c4")


# Define the function that reads the sigma convention.
def get_sigma_convention() -> str:
    # Description text: the plain sample s (the default) or s divided by c4.
    """APP_CONFIG.SIGMA_CONVENTION (default 's'): overall sigma is the plain sample s ('s', the AIAG Pp / Ppk convention) or s / c4(N) ('c4').
    Checked at start-up: an unknown value stops the application instead of silently using the default."""
    # Read the APP_CONFIG text from the environment.
    raw = os.environ.get("APP_CONFIG")
    # Read the setting, using "s" if it is not set.
    v = (json.loads(raw) if raw else {}).get("SIGMA_CONVENTION", "s")
    # If it is not an allowed value, do the next line.
    if v not in SIGMA_CONVENTIONS:
        # Refuse so the app stops instead of silently using the default.
        raise AppConfigError(f"APP_CONFIG.SIGMA_CONVENTION must be one of {SIGMA_CONVENTIONS}, got {v!r}")
    # Return the value.
    return v


# Define the function that reads a setting as a positive whole number.
def get_positive_int(name: str, default: int) -> int:
    # Description text: a missing setting gives the default; bad values are refused.
    """APP_CONFIG.<name> as a positive whole number (default when unset); 0, negative, text, boolean or fractional -> AppConfigError."""
    # Read the APP_CONFIG text from the environment.
    raw = os.environ.get("APP_CONFIG")
    # Turn it into a dictionary, or an empty one if it is not set.
    cfg = json.loads(raw) if raw else {}
    # If the setting is missing or empty, do the next line.
    if name not in cfg or cfg[name] is None:
        # Return the default.
        return default
    # Read the value.
    v = cfg[name]
    # If it is not a whole number above 0, do the next line.
    if isinstance(v, bool) or not isinstance(v, int) or v <= 0:
        # Refuse with a clear message.
        raise AppConfigError(f"APP_CONFIG.{name} must be a positive whole number")
    # Return the value.
    return v


# Define the function that reads how many latest points the chart status looks at.
def get_status_window_points() -> int:
    # Description text: the default is 25.
    """APP_CONFIG.STATUS_WINDOW_POINTS (default 25): how many of the latest points the chart status looks at."""
    # Return the setting, with 25 as the default.
    return get_positive_int("STATUS_WINDOW_POINTS", 25)


# Define the function that reads the largest time span of a subgroup.
def get_subgroup_max_span_s() -> int | None:
    # Description text: in seconds; when it is not set there is no check.
    """APP_CONFIG.SUBGROUP_MAX_SPAN_S (positive duration in seconds; unset = no span check)."""
    # Return the setting, or None if it is not set.
    return get_positive_int("SUBGROUP_MAX_SPAN_S", 0) or None


# Define the function that reads the look-back for adjustments.
def get_adjustment_lookback_points() -> int:
    # Description text: how many points before an adjustment a signal may lie; the default is 10.
    """APP_CONFIG.ADJUSTMENT_LOOKBACK_POINTS (default 10): how many plotted points before an adjustment a signal may lie and still warrant it."""
    # Return the setting, with 10 as the default.
    return get_positive_int("ADJUSTMENT_LOOKBACK_POINTS", 10)


# Define the function that reads the minimum number of points for limits.
def get_min_points_for_limits() -> int:
    # Description text: below this the limits are trial limits; the default is 20.
    """APP_CONFIG.MIN_POINTS_FOR_LIMITS (default 20): the baseline size below which limits are trial and freezing needs an override."""
    # Return the setting, with 20 as the default.
    return get_positive_int("MIN_POINTS_FOR_LIMITS", 20)


# Define the function that reads how long a measurement system study stays valid.
def get_study_validity_days() -> int:
    # Description text: the default is 365 days.
    """APP_CONFIG.STUDY_VALIDITY_DAYS (default 365): how long a measurement-system study stays valid."""
    # Return the setting, with 365 as the default.
    return get_positive_int("STUDY_VALIDITY_DAYS", 365)


# Define the function that checks the settings when the app starts.
def validate_startup() -> None:
    # Description text: it fails fast on settings that change numbers; no setting at all is fine.
    """Fail fast: validate the settings that change numbers (called when the application starts). Unset APP_CONFIG is fine (defaults)."""
    # Check the sigma convention.
    get_sigma_convention()
    # Check the sigma shift.
    get_sigma_shift()
    # Check the status window.
    get_status_window_points()
    # Check the subgroup span.
    get_subgroup_max_span_s()
    # Check the adjustment look-back.
    get_adjustment_lookback_points()
    # Check the minimum points for limits.
    get_min_points_for_limits()
    # Check the study validity days.
    get_study_validity_days()
    # Check the event types.
    get_event_types()
    # Check the exclusion codes.
    get_exclusion_codes()


# Define the function that reads the spread multiplier of the gauge R&R.
def get_grr_spread_multiplier() -> float:
    # Description text: 6 (the default) or 5.15.
    """APP_CONFIG.GRR_SPREAD_MULTIPLIER (6 | 5.15, default 6): the spread multiplier of %tolerance, recorded with the result."""
    # Read the APP_CONFIG text from the environment.
    raw = os.environ.get("APP_CONFIG")
    # Read the setting, using 6 if it is not set.
    v = (json.loads(raw) if raw else {}).get("GRR_SPREAD_MULTIPLIER", 6)
    # If it is not 6 or 5.15, do the next line.
    if isinstance(v, bool) or v not in (6, 5.15):
        # Refuse with a clear message.
        raise AppConfigError("APP_CONFIG.GRR_SPREAD_MULTIPLIER must be 6 or 5.15")
    # Return the value as a decimal number.
    return float(v)


# Define the function that reads the reliability settings.
def get_reliability_config() -> dict:
    # Description text: the failure event types, the planned event types and the micro stop minutes.
    """APP_CONFIG keys of the asset reliability report: FAILURE_EVENT_TYPES (default FAILURE, BREAKDOWN), PLANNED_EVENT_TYPES (default PLANNED_STOP,
    MAINTENANCE) and MICRO_STOP_MINUTES (default 0 = off: failures shorter than this are counted separately as micro-stops)."""
    # Read the APP_CONFIG text from the environment.
    raw = os.environ.get("APP_CONFIG")
    # Turn it into a dictionary, or an empty one if it is not set.
    cfg = json.loads(raw) if raw else {}
    # Build the answer with the failure and planned event types, using the defaults if they are not set.
    out = {"failure": cfg.get("FAILURE_EVENT_TYPES", ["FAILURE", "BREAKDOWN"]), "planned": cfg.get("PLANNED_EVENT_TYPES", ["PLANNED_STOP", "MAINTENANCE"]),
           # Add the micro stop minutes; zero means off.
           "micro": cfg.get("MICRO_STOP_MINUTES", 0)}
    # Go through the failure and planned lists.
    for k in ("failure", "planned"):
        # If a list is not a list of names, do the next line.
        if not isinstance(out[k], list) or not all(isinstance(v, str) and v.strip() for v in out[k]):
            # Refuse with a clear message.
            raise AppConfigError(f"APP_CONFIG {'FAILURE' if k == 'failure' else 'PLANNED'}_EVENT_TYPES must be a list of event type names")
    # If the micro stop minutes is not a number of at least 0, do the next line.
    if isinstance(out["micro"], bool) or not isinstance(out["micro"], (int, float)) or out["micro"] < 0:
        # Refuse with a clear message.
        raise AppConfigError("APP_CONFIG.MICRO_STOP_MINUTES must be a number >= 0")
    # Return the answer.
    return out


# Define the function that reads whether the cost of poor quality includes appraisal.
def get_copq_includes_appraisal() -> bool:
    # Description text: the default is false.
    """APP_CONFIG.COPQ_INCLUDES_APPRAISAL (default false)."""
    # Read the APP_CONFIG text from the environment.
    raw = os.environ.get("APP_CONFIG")
    # Read the setting, using False if it is not set.
    v = (json.loads(raw) if raw else {}).get("COPQ_INCLUDES_APPRAISAL", False)
    # If it is not true or false, do the next line.
    if not isinstance(v, bool):
        # Refuse with a clear message.
        raise AppConfigError("APP_CONFIG.COPQ_INCLUDES_APPRAISAL must be true or false")
    # Return the value.
    return v


# Define the function that reads the lowest allowed in-control run length.
def get_false_alarm_arl0_min() -> float:
    # Description text: below this, a rule set needs an acknowledgement; the default is 100.
    """APP_CONFIG.FALSE_ALARM_ARL0_MIN (default 100): enabling a rule set whose combined in-control ARL is below this needs acknowledge_false_alarm_rate."""
    # Read the APP_CONFIG text from the environment.
    raw = os.environ.get("APP_CONFIG")
    # Read the setting, using 100 if it is not set.
    v = (json.loads(raw) if raw else {}).get("FALSE_ALARM_ARL0_MIN", 100)
    # If it is not a number above 0, do the next line.
    if isinstance(v, bool) or not isinstance(v, (int, float)) or v <= 0:
        # Refuse with a clear message.
        raise AppConfigError("APP_CONFIG.FALSE_ALARM_ARL0_MIN must be a number > 0")
    # Return the value as a decimal number.
    return float(v)


# The default values of the switches, kept for the whole process; the tests switch guards off here.
FLAG_DEFAULTS: dict[str, bool] = {}       # per-process defaults (the tests switch the guards off here)


# Define the function that reads a setting as an on/off switch.
def get_flag(name: str, default: bool = True) -> bool:
    # Description text: used for guards such as FREEZE_GUARDS; the production default is on.
    """APP_CONFIG.<name> as a switch (FREEZE_GUARDS, EXCLUSION_GUARDS, STREAM_GUARDS, SPREAD_GATE ...); production default true."""
    # Read the APP_CONFIG text from the environment.
    raw = os.environ.get("APP_CONFIG")
    # Read the setting, using the process default or the given default if it is not set.
    v = (json.loads(raw) if raw else {}).get(name, FLAG_DEFAULTS.get(name, default))
    # Return the value as True or False.
    return bool(v)


# Define the function that reads a setting as a number.
def get_number(name: str, default: float) -> float:
    # Read the APP_CONFIG text from the environment.
    raw = os.environ.get("APP_CONFIG")
    # Read the setting, using the given default if it is not set.
    v = (json.loads(raw) if raw else {}).get(name, default)
    # If it is not a number, do the next line.
    if isinstance(v, bool) or not isinstance(v, (int, float)):
        # Refuse with a clear message.
        raise AppConfigError(f"APP_CONFIG.{name} must be a number")
    # Return the value as a decimal number.
    return float(v)


# Define the function that reads the truncation multiple of the sequential test.
def get_sprt_truncation_multiple() -> float:
    # Description text: the default is 3 times the fixed sample size.
    """APP_CONFIG.SPRT_TRUNCATION_MULTIPLE (default 3): the SPRT truncation limit as a multiple of the fixed-sample size when the request gives none."""
    # Read the setting, using 3 if it is not set.
    v = get_number("SPRT_TRUNCATION_MULTIPLE", 3.0)
    # Return it if it is above zero, otherwise 3.
    return v if v > 0 else 3.0


# The default list of event types the events route accepts, a developer choice.
DEFAULT_EVENT_TYPES = ["CORRECTIVE_ACTION", "ADJUSTMENT", "ENGINEERED_ADJUSTMENT", "RESET", "CHANGEOVER", "TOOL_CHANGE", "MATERIAL_CHANGE", "SHIFT_CHANGE",
                       # Add the remaining event types to that list.
                       "FAILURE", "BREAKDOWN", "PLANNED_STOP", "MAINTENANCE", "CALIBRATION"]      # chosen default (not supplied); APP_CONFIG.EVENT_TYPES replaces it


# Define the function that reads the allowed event types.
def get_event_types() -> list[str]:
    # Description text: free text is refused.
    """APP_CONFIG.EVENT_TYPES: the allow-list of FACT_EVENT types the events route accepts (free text is refused)."""
    # Read the APP_CONFIG text from the environment.
    raw = os.environ.get("APP_CONFIG")
    # Turn it into a dictionary, or an empty one if it is not set.
    cfg = json.loads(raw) if raw else {}
    # Read the setting, using the default list if it is not set.
    v = cfg.get("EVENT_TYPES", DEFAULT_EVENT_TYPES)
    # If it is not a non-empty list of clean upper-case names, do the next line.
    if not isinstance(v, list) or not v or not all(isinstance(t, str) and t.strip() and t.strip() == t and t.upper() == t for t in v):
        # Refuse with a clear message.
        raise AppConfigError("APP_CONFIG.EVENT_TYPES must be a non-empty list of upper-case event type names")
    # Return the list.
    return v


# The default list of exclusion reason codes, a developer choice.
DEFAULT_EXCLUSION_CODES = ["BAD_BATCH", "MEASUREMENT_ERROR", "SETUP", "TOOL_CHANGE", "MATERIAL_CHANGE", "OPERATOR_ERROR", "EQUIPMENT_FAILURE", "KNOWN_SPECIAL_CAUSE", "OTHER"]  # chosen default


# Define the function that reads the allowed exclusion reason codes.
def get_exclusion_codes() -> list[str]:
    # Description text: free text is refused.
    """APP_CONFIG.EXCLUSION_REASON_CODES: the allow-list of exclusion reason codes (free text is refused)."""
    # Read the APP_CONFIG text from the environment.
    raw = os.environ.get("APP_CONFIG")
    # Read the setting, using the default list if it is not set.
    v = (json.loads(raw) if raw else {}).get("EXCLUSION_REASON_CODES", DEFAULT_EXCLUSION_CODES)
    # If it is not a non-empty list of upper-case codes, do the next line.
    if not isinstance(v, list) or not v or not all(isinstance(t, str) and t.strip() and t == t.upper() for t in v):
        # Refuse with a clear message.
        raise AppConfigError("APP_CONFIG.EXCLUSION_REASON_CODES must be a non-empty list of upper-case codes")
    # Return the list.
    return v
