"""Error contract: every error body is flat JSON {code, detail, ...extras}.

400 INVALID_INPUT (incl. request validation)  404 unknown object  409 precondition not met
422 for INSUFFICIENT_DATA {n_found, n_required}, WINDOW_TOO_LARGE {max_rows} and ZERO_VARIANCE.
"""
from typing import Any

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from starlette.exceptions import HTTPException as StarletteHTTPException


class AppError(Exception):
    status_code = 500
    code = "INTERNAL_ERROR"

    def __init__(self, detail: str | None = None, **extra: Any) -> None:
        self.detail = detail or self.code
        self.extra = extra
        super().__init__(self.detail)

    def body(self) -> dict[str, Any]:
        return {"code": self.code, "detail": self.detail, **self.extra}


class InvalidInput(AppError):
    status_code = 400
    code = "INVALID_INPUT"


class NotFound(AppError):
    status_code = 404
    code = "NOT_FOUND"


class PreconditionFailed(AppError):
    """409. Pass a specific code, e.g. PreconditionFailed('LIMITS_NOT_FROZEN', 'Freeze limits first')."""
    status_code = 409
    code = "PRECONDITION_FAILED"

    def __init__(self, code: str, detail: str, **extra: Any) -> None:
        super().__init__(detail, **extra)
        self.code = code


class MixedStreams(InvalidInput):
    """400. The chart's window holds readings of more than one (MACHINE_ID, PRODUCT_ID) stream."""
    code = "MIXED_STREAMS"


class InvalidInspection(InvalidInput):
    """400. V_INSPECTION rows with a sample size below 1, defectives above the sample size, or negative / fractional counts."""
    code = "INVALID_INSPECTION"

    def __init__(self, detail: str, inspection_ids: list[int]) -> None:
        super().__init__(detail, inspection_ids=inspection_ids)


class InsufficientData(AppError):
    status_code = 422
    code = "INSUFFICIENT_DATA"

    def __init__(self, n_found: int, n_required: int, detail: str | None = None) -> None:
        super().__init__(
            detail or f"Found {n_found} usable rows, at least {n_required} required",
            n_found=n_found,
            n_required=n_required,
        )


class ZeroVariance(AppError):
    """422. Every subgroup of two or more readings has zero spread, so sigma is 0 and no limits can be made."""
    status_code = 422
    code = "ZERO_VARIANCE"


class SlopeUndefined(AppError):
    """422. Every t in the fit is the same, so the regression slope is undefined."""
    status_code = 422
    code = "SLOPE_UNDEFINED"


class WindowTooLarge(AppError):
    status_code = 422
    code = "WINDOW_TOO_LARGE"

    def __init__(self, max_rows: int) -> None:
        super().__init__(f"Window has more than {max_rows} rows", max_rows=max_rows)


class ChartNotFound(NotFound):
    code = "CHART_NOT_FOUND"

    def __init__(self, chart_id) -> None:
        super().__init__(f"No chart with CHART_ID {chart_id!r}")


class LimitsNotFound(NotFound):
    code = "LIMITS_NOT_FOUND"

    def __init__(self, detail: str) -> None:
        super().__init__(detail)


class Unauthenticated(AppError):
    status_code = 401
    code = "UNAUTHENTICATED"


class Forbidden(AppError):
    status_code = 403
    code = "FORBIDDEN"


class ConstantsVersionNotFound(NotFound):
    code = "CONSTANTS_VERSION_NOT_FOUND"

    def __init__(self, version: str, current: str | None) -> None:
        super().__init__(f"Unknown constants version {version!r}; the available version is {current!r}")


class SignalNotFound(NotFound):
    code = "SIGNAL_NOT_FOUND"

    def __init__(self, signal_id) -> None:
        super().__init__(f"No stored signal with SIGNAL_ID {signal_id!r}")


class MeasurementNotFound(NotFound):
    code = "MEASUREMENT_NOT_FOUND"

    def __init__(self, measurement_id) -> None:
        super().__init__(f"No measurement with MEASUREMENT_ID {measurement_id!r}")


class ParameterNotFound(NotFound):
    code = "PARAMETER_NOT_FOUND"

    def __init__(self, param_id) -> None:
        super().__init__(f"No parameter with PARAM_ID {param_id!r}")


class UnsupportedChartType(InvalidInput):
    code = "UNSUPPORTED_CHART_TYPE"


_HTTP_CODES = {404: "NOT_FOUND", 405: "METHOD_NOT_ALLOWED"}


def _json(status: int, body: dict[str, Any]) -> JSONResponse:
    return JSONResponse(status_code=status, content=body)


def register_error_handlers(app: FastAPI) -> None:
    @app.exception_handler(AppError)
    async def _app_error(_: Request, exc: AppError) -> JSONResponse:
        return _json(exc.status_code, exc.body())

    @app.exception_handler(RequestValidationError)
    async def _validation(_: Request, exc: RequestValidationError) -> JSONResponse:
        detail = "; ".join(
            f"{'.'.join(str(p) for p in e['loc'])}: {e['msg']}" for e in exc.errors()
        )
        return _json(400, {"code": "INVALID_INPUT", "detail": detail})

    @app.exception_handler(StarletteHTTPException)
    async def _http(_: Request, exc: StarletteHTTPException) -> JSONResponse:
        code = _HTTP_CODES.get(exc.status_code, "HTTP_ERROR")
        return _json(exc.status_code, {"code": code, "detail": str(exc.detail)})

    @app.exception_handler(Exception)
    async def _unhandled(_: Request, exc: Exception) -> JSONResponse:
        return _json(500, {"code": "INTERNAL_ERROR", "detail": "Internal server error"})


class ReasonRequired(InvalidInput):
    """400. An exclusion (or re-inclusion) needs a reason code and a reason of at least 10 characters."""
    code = "REASON_REQUIRED"
