from app.models.schemas import ErrorBody, InsufficientDataBody

# Documented in OpenAPI for every router; 422 is only INSUFFICIENT_DATA / WINDOW_TOO_LARGE.
ERROR_RESPONSES = {
    400: {"model": ErrorBody, "description": "INVALID_INPUT"},
    404: {"model": ErrorBody, "description": "Unknown object"},
    409: {"model": ErrorBody, "description": "Precondition not met, e.g. LIMITS_NOT_FROZEN"},
    422: {
        "model": InsufficientDataBody,
        "description": "INSUFFICIENT_DATA {n_found, n_required} or WINDOW_TOO_LARGE {max_rows}",
    },
}

# Routes that need the X-User / X-Role headers add these.
AUTH_RESPONSES = {
    401: {"model": ErrorBody, "description": "UNAUTHENTICATED: X-User or X-Role header missing"},
    403: {"model": ErrorBody, "description": "FORBIDDEN: the role is not allowed"},
}
