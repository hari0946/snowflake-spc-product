# Start of the file description: every error answer is a flat JSON object with a code and a detail.
"""Error contract: every error body is flat JSON {code, detail, ...extras}.

400 INVALID_INPUT (incl. request validation)  404 unknown object  409 precondition not met
422 for INSUFFICIENT_DATA {n_found, n_required}, WINDOW_TOO_LARGE {max_rows} and ZERO_VARIANCE.
"""
# Import re, used for pattern matching.
import re
# Import Any, a type hint that means "any kind of value".
from typing import Any

# Import the web application and request types.
from fastapi import FastAPI, Request
# Import the error type of request checking.
from fastapi.exceptions import RequestValidationError
# Import the JSON answer type.
from fastapi.responses import JSONResponse
# Import the standard HTTP error type, under another name.
from starlette.exceptions import HTTPException as StarletteHTTPException


# Define the base error type for all errors of this app.
class AppError(Exception):
    # The default HTTP status code is 500.
    status_code = 500
    # The default error code is INTERNAL_ERROR.
    code = "INTERNAL_ERROR"

    # Define how an error is created, with a message and optional extra fields.
    def __init__(self, detail: str | None = None, **extra: Any) -> None:
        # Keep the message, or use the code if there is none.
        self.detail = detail or self.code
        # Keep the extra fields.
        self.extra = extra
        # Pass the message to the normal Exception.
        super().__init__(self.detail)

    # Define the method that builds the answer body.
    def body(self) -> dict[str, Any]:
        # Return the code, the message and the extra fields.
        return {"code": self.code, "detail": self.detail, **self.extra}

    # Define how the error is copied between processes.
    def __reduce__(self):
        # Description text: it makes the error survive being sent from a worker process.
        """Picklable whatever the subclass constructor looks like, so an error raised in the process pool reaches the caller intact."""
        # Return the recipe to rebuild the error with the same code, message and extras.
        return (_rebuild_app_error, (type(self), self.code, self.detail, self.extra))


# Define the helper that rebuilds an error.
def _rebuild_app_error(cls, code, detail, extra):
    # Make an empty error of the right type.
    err = Exception.__new__(cls)
    # Fill in its message.
    Exception.__init__(err, detail)
    # Set its code, message and extra fields.
    err.code, err.detail, err.extra = code, detail, extra
    # Return the rebuilt error.
    return err


# Define the error for bad input.
class InvalidInput(AppError):
    # Its HTTP status code is 400.
    status_code = 400
    # Its code is INVALID_INPUT.
    code = "INVALID_INPUT"


# Define the error for a missing lot id.
class LotIdRequired(InvalidInput):
    # Description text: a Levey-Jennings chart needs the lot of every result.
    """400. A Levey-Jennings chart needs the control lot of every result (V_MEASUREMENT.LOT_ID); a result without one cannot be assigned to a lot."""
    # Its code is LOT_ID_REQUIRED.
    code = "LOT_ID_REQUIRED"


# Define the base error for things that were not found.
class NotFound(AppError):
    # Its HTTP status code is 404.
    status_code = 404
    # Its code is NOT_FOUND.
    code = "NOT_FOUND"


# Define the error for a condition that is not met.
class PreconditionFailed(AppError):
    # Description text: pass a specific code and message.
    """409. Pass a specific code, e.g. PreconditionFailed('LIMITS_NOT_FROZEN', 'Freeze limits first')."""
    # Its HTTP status code is 409.
    status_code = 409
    # Its default code is PRECONDITION_FAILED.
    code = "PRECONDITION_FAILED"

    # Define how this error is created; it needs a code and a message.
    def __init__(self, code: str, detail: str, **extra: Any) -> None:
        # Pass the message and the extra fields to the base error.
        super().__init__(detail, **extra)
        # Store the specific code.
        self.code = code


# Define the error for readings of mixed streams.
class MixedStreams(InvalidInput):
    # Description text: the window holds more than one machine and product pair.
    """400. The chart's window holds readings of more than one (MACHINE_ID, PRODUCT_ID) stream."""
    # Its code is MIXED_STREAMS.
    code = "MIXED_STREAMS"


# Define the error for mixed units.
class MixedUnits(InvalidInput):
    # Description text: one request names parameters with different units.
    """400. One request names more than one parameter; a range across different units is meaningless."""
    # Its code is MIXED_UNITS.
    code = "MIXED_UNITS"


# Define the error for bad inspection rows.
class InvalidInspection(InvalidInput):
    # Description text: sample size below 1, too many defectives, or bad counts.
    """400. V_INSPECTION rows with a sample size below 1, defectives above the sample size, or negative / fractional counts."""
    # Its code is INVALID_INSPECTION.
    code = "INVALID_INSPECTION"

    # Define how this error is created; it takes a message and the ids of the bad inspections.
    def __init__(self, detail: str, inspection_ids: list[int]) -> None:
        # Pass the message and the ids to the base error.
        super().__init__(detail, inspection_ids=inspection_ids)


# Define the error for too little data.
class InsufficientData(AppError):
    # Its HTTP status code is 422.
    status_code = 422
    # Its code is INSUFFICIENT_DATA.
    code = "INSUFFICIENT_DATA"

    # Define how this error is created; it takes the rows found, the rows needed and an optional message.
    def __init__(self, n_found: int, n_required: int, detail: str | None = None) -> None:
        # Pass the message and the extra fields to the base error.
        super().__init__(
            # Use the given message, or build one that shows how many rows were found and needed.
            detail or f"Found {n_found} usable rows, at least {n_required} required",
            # Add the number of rows found.
            n_found=n_found,
            # Add the number of rows needed.
            n_required=n_required,
        )


# Define the error for zero variance.
class ZeroVariance(AppError):
    # Description text: every subgroup has zero spread, so no limits can be made.
    """422. Every subgroup of two or more readings has zero spread, so sigma is 0 and no limits can be made."""
    # Its HTTP status code is 422.
    status_code = 422
    # Its code is ZERO_VARIANCE.
    code = "ZERO_VARIANCE"


# Define the error for an undefined slope.
class SlopeUndefined(AppError):
    # Description text: every time in the fit is the same.
    """422. Every t in the fit is the same, so the regression slope is undefined."""
    # Its HTTP status code is 422.
    status_code = 422
    # Its code is SLOPE_UNDEFINED.
    code = "SLOPE_UNDEFINED"


# Define the error for a window with too many rows.
class WindowTooLarge(AppError):
    # Its HTTP status code is 422.
    status_code = 422
    # Its code is WINDOW_TOO_LARGE.
    code = "WINDOW_TOO_LARGE"

    # Define how this error is created; it takes the largest number of rows allowed.
    def __init__(self, max_rows: int) -> None:
        # Pass a message that shows the limit, and the limit as an extra field.
        super().__init__(f"Window has more than {max_rows} rows", max_rows=max_rows)


# Define the error for a chart that was not found.
class ChartNotFound(NotFound):
    # Its code is CHART_NOT_FOUND.
    code = "CHART_NOT_FOUND"

    # Define how this error is created; it takes the chart id.
    def __init__(self, chart_id) -> None:
        # Pass a message that shows the chart id.
        super().__init__(f"No chart with CHART_ID {chart_id!r}")


# Define the error for limits that were not found.
class LimitsNotFound(NotFound):
    # Its code is LIMITS_NOT_FOUND.
    code = "LIMITS_NOT_FOUND"

    # Define how this error is created; it takes a message.
    def __init__(self, detail: str) -> None:
        # Pass the message to the base error.
        super().__init__(detail)


# Define the error for a request with no login.
class Unauthenticated(AppError):
    # Its HTTP status code is 401.
    status_code = 401
    # Its code is UNAUTHENTICATED.
    code = "UNAUTHENTICATED"


# Define the error for too many attempts.
class TooManyAttempts(AppError):
    # Its HTTP status code is 429.
    status_code = 429
    # Its code is TOO_MANY_ATTEMPTS.
    code = "TOO_MANY_ATTEMPTS"


# Define the error for something that is not allowed.
class Forbidden(AppError):
    # Its HTTP status code is 403.
    status_code = 403
    # Its code is FORBIDDEN.
    code = "FORBIDDEN"


# Define the error for an approver who is also the requester.
class ApproverMustDiffer(Forbidden):
    # Description text: a critical chart's revision cannot be approved by the person who asked for it.
    """A critical chart's limit revision cannot be approved by the person who requested it."""
    # Its code is APPROVER_MUST_DIFFER.
    code = "APPROVER_MUST_DIFFER"


# Define the error for an unknown constants version.
class ConstantsVersionNotFound(NotFound):
    # Its code is CONSTANTS_VERSION_NOT_FOUND.
    code = "CONSTANTS_VERSION_NOT_FOUND"

    # Define how this error is created; it takes the version asked for and the current one.
    def __init__(self, version: str, current: str | None) -> None:
        # Pass a message that shows both versions.
        super().__init__(f"Unknown constants version {version!r}; the available version is {current!r}")


# Define the error for a signal that was not found.
class SignalNotFound(NotFound):
    # Its code is SIGNAL_NOT_FOUND.
    code = "SIGNAL_NOT_FOUND"

    # Define how this error is created; it takes the signal id.
    def __init__(self, signal_id) -> None:
        # Pass a message that shows the signal id.
        super().__init__(f"No stored signal with SIGNAL_ID {signal_id!r}")


# Define the error for a reading that was not found.
class MeasurementNotFound(NotFound):
    # Its code is MEASUREMENT_NOT_FOUND.
    code = "MEASUREMENT_NOT_FOUND"

    # Define how this error is created; it takes the reading id.
    def __init__(self, measurement_id) -> None:
        # Pass a message that shows the reading id.
        super().__init__(f"No measurement with MEASUREMENT_ID {measurement_id!r}")


# Define the error for a parameter that was not found.
class ParameterNotFound(NotFound):
    # Its code is PARAMETER_NOT_FOUND.
    code = "PARAMETER_NOT_FOUND"

    # Define how this error is created; it takes the parameter id.
    def __init__(self, param_id) -> None:
        # Pass a message that shows the parameter id.
        super().__init__(f"No parameter with PARAM_ID {param_id!r}")


# Define the error for a bad argument; it is also a normal ValueError.
class BadArgument(InvalidInput, ValueError):
    # Description text: status 400, and callers that already catch ValueError still work.
    """400, and still a ValueError for pure-function callers that already catch that."""


# Define the error for a broken constants table.
class ConstantsCorrupt(AppError):
    # Description text: status 500 with a controlled body, so no stack trace reaches the client.
    """500 with a controlled body: the constants table holds a value that cannot be right (d2 = 0, NaN, ...). No stack trace reaches the client."""
    # Its HTTP status code is 500.
    status_code = 500
    # Its code is CONSTANTS_TABLE_CORRUPT.
    code = "CONSTANTS_TABLE_CORRUPT"


# Define the error for data that must be positive.
class NonPositiveData(AppError):
    # Description text: a transformation was given zero or negative readings.
    """422. A transformation that needs positive readings was given zero or negative ones (a recorded shift makes them positive)."""
    # Its HTTP status code is 422.
    status_code = 422
    # Its code is NON_POSITIVE_DATA.
    code = "NON_POSITIVE_DATA"


# Define the error for a number search that failed.
class OptimiserFailed(AppError):
    # Description text: the search hit its limit or gave a non-finite result, so nothing is stored.
    """422. A numerical search hit its iteration cap or time budget, or produced a non-finite result: nothing is stored and the reason code says which."""
    # Its HTTP status code is 422.
    status_code = 422
    # Its code is OPTIMISER_FAILED.
    code = "OPTIMISER_FAILED"

    # Define how this error is created; it takes a message and a reason code.
    def __init__(self, detail: str, reason_code: str) -> None:
        # Pass the message and the reason code to the base error.
        super().__init__(detail, reason_code=reason_code)


# Define the error for limits that are not in order.
class LimitsInconsistent(AppError):
    # Description text: the limits broke the rule 0 <= LCL < CL < UCL, so none are returned.
    """500 with a controlled body: computed limits broke 0 <= LCL < CL < UCL, so none are returned."""
    # Its HTTP status code is 500.
    status_code = 500
    # Its code is LIMITS_INCONSISTENT.
    code = "LIMITS_INCONSISTENT"


# Define the error for mixed constants versions.
class ConstantsVersionMismatch(PreconditionFailed):
    # Description text: factors from different versions must never be combined.
    """409. Factors from different CONSTANTS_VERSIONs must never be combined in one calculation."""

    # Define how this error is created; it takes the list of versions.
    def __init__(self, versions) -> None:
        # Pass a message that lists the versions.
        super().__init__("CONSTANTS_VERSION_MISMATCH", f"factors from different constants versions cannot be mixed: {sorted(map(str, set(versions)))}",
                         # Add the sorted list of versions as an extra field.
                         versions=sorted(map(str, set(versions))))


# Define the error for a rule that does not apply to the chart.
class RuleNotApplicable(InvalidInput):
    # Description text: a normal-theory rule was asked for on a chart that is not normal.
    """400. A normal-theory zone or run rule was requested on a chart / panel whose statistic is not normal (R, S, MR panels use the beyond-limit rule only)."""
    # Its code is RULE_NOT_APPLICABLE.
    code = "RULE_NOT_APPLICABLE"


# Define the error for an unsupported chart type.
class UnsupportedChartType(InvalidInput):
    # Its code is UNSUPPORTED_CHART_TYPE.
    code = "UNSUPPORTED_CHART_TYPE"


# A lookup from HTTP status codes to error code names.
_HTTP_CODES = {404: "NOT_FOUND", 405: "METHOD_NOT_ALLOWED"}


# Define a helper that builds a JSON answer.
def _json(status: int, body: dict[str, Any]) -> JSONResponse:
    # Return the JSON answer with the given status and body.
    return JSONResponse(status_code=status, content=body)


# A pattern for short plain text that is safe to show back to the caller.
_ECHOABLE = re.compile(r"^[\w.%+\-]{1,40}$")


# Define a helper that names the rejected value in an error message.
def _offending(e: dict[str, Any]) -> str:
    # Description text: it only shows short plain tokens or numbers, never free text.
    """' (got 101)': names the rejected value when it is a short plain token or number. Anything with spaces, quotes or
    other punctuation (SQL-looking text, free text) is never echoed back."""
    # Read the rejected value.
    value = e.get("input")
    # If it is a yes/no value, missing, or not text or a number, do the next line.
    if isinstance(value, bool) or value is None or not isinstance(value, (str, int, float)):
        # Return an empty text.
        return ""
    # Turn the value into text.
    text = str(value)
    # Return " (got ...)" if the text is safe, otherwise an empty text.
    return f" (got {text})" if _ECHOABLE.match(text) else ""


# Define the function that connects the error handlers to the app.
def register_error_handlers(app: FastAPI) -> None:
    # Mark the next function as the handler for app errors.
    @app.exception_handler(AppError)
    # Define the handler for app errors.
    async def _app_error(_: Request, exc: AppError) -> JSONResponse:
        # Return a JSON answer with the error's status and body.
        return _json(exc.status_code, exc.body())

    # Mark the next function as the handler for request checking errors.
    @app.exception_handler(RequestValidationError)
    # Define the handler for request checking errors.
    async def _validation(_: Request, exc: RequestValidationError) -> JSONResponse:
        # Join the messages of all problems into one text.
        detail = "; ".join(
            # Each message names the field, the problem and (if safe) the rejected value.
            f"{'.'.join(str(p) for p in e['loc'])}: {e['msg']}{_offending(e)}" for e in exc.errors()
        )
        # Return a 400 answer with the code INVALID_INPUT and that text.
        return _json(400, {"code": "INVALID_INPUT", "detail": detail})

    # Mark the next function as the handler for standard HTTP errors.
    @app.exception_handler(StarletteHTTPException)
    # Define the handler for standard HTTP errors.
    async def _http(_: Request, exc: StarletteHTTPException) -> JSONResponse:
        # Pick the error code name for the status, or HTTP_ERROR.
        code = _HTTP_CODES.get(exc.status_code, "HTTP_ERROR")
        # Return an answer with the same status, the code and the message.
        return _json(exc.status_code, {"code": code, "detail": str(exc.detail)})

    # Mark the next function as the handler for any other error.
    @app.exception_handler(Exception)
    # Define the handler for any other error.
    async def _unhandled(_: Request, exc: Exception) -> JSONResponse:
        # Return a 500 answer that shows no details.
        return _json(500, {"code": "INTERNAL_ERROR", "detail": "Internal server error"})


# Define the error for a missing reason.
class ReasonRequired(InvalidInput):
    # Description text: an exclusion needs a reason code and a reason of at least 10 characters.
    """400. An exclusion (or re-inclusion) needs a reason code and a reason of at least 10 characters."""
    # Its code is REASON_REQUIRED.
    code = "REASON_REQUIRED"


# Define the error for groups that overlap.
class OverlappingGroups(InvalidInput):
    # Its code is OVERLAPPING_GROUPS.
    code = "OVERLAPPING_GROUPS"


# Define the error for a missing pairing key.
class PairingKeyRequired(InvalidInput):
    # Its code is PAIRING_KEY_REQUIRED.
    code = "PAIRING_KEY_REQUIRED"


# Define the error for a missing target.
class TargetRequired(InvalidInput):
    # Its code is TARGET_REQUIRED.
    code = "TARGET_REQUIRED"


# Define the error for a bad sampling interval.
class InvalidInterval(AppError):
    # Description text: the interval is missing, zero or negative.
    """The sampling interval is missing, zero or negative: an average time to signal cannot be formed."""
    # Its HTTP status code is 422.
    status_code = 422
    # Its code is INVALID_INTERVAL.
    code = "INVALID_INTERVAL"
