# A note at the top of the file: these helpers make sure NaN or infinity never reach an answer.
"""Pure helpers so NaN/Infinity never reach a response."""
# Import the math tools, used to check whether a number is finite.
import math


# Define a function that gives back a number if it is finite, or nothing and a reason code if it is not.
def finite_or_none(value: float | None, reason_code: str) -> tuple[float | None, str | None]:
    # A note on what the function returns.
    """Return (value, None) when finite, else (None, reason_code)."""
    # If there is no value, or it is NaN or infinite, do the next line.
    if value is None or not math.isfinite(value):
        # Return no value and the reason code, so the caller can explain why.
        return None, reason_code
    # Otherwise return the value as a normal number and no reason.
    return float(value), None
