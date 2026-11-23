"""Pure helpers so NaN/Infinity never reach a response."""
import math


def finite_or_none(value: float | None, reason_code: str) -> tuple[float | None, str | None]:
    """Return (value, None) when finite, else (None, reason_code)."""
    if value is None or not math.isfinite(value):
        return None, reason_code
    return float(value), None
