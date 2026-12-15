# Import the shapes of the two kinds of error answer.
from app.models.schemas import ErrorBody, InsufficientDataBody

# Documented in OpenAPI for every router; 422 is only INSUFFICIENT_DATA / WINDOW_TOO_LARGE.
# Start the table of error answers that every router shows in its documentation.
ERROR_RESPONSES = {
    # 400 means the input was wrong.
    400: {"model": ErrorBody, "description": "INVALID_INPUT"},
    # 404 means the object asked for does not exist.
    404: {"model": ErrorBody, "description": "Unknown object"},
    # 409 means a condition for the action is not met, for example the limits are not frozen yet.
    409: {"model": ErrorBody, "description": "Precondition not met, e.g. LIMITS_NOT_FROZEN"},
    # 422 means there is not enough data, or the time range is too large.
    422: {
        # The shape of the 422 answer.
        "model": InsufficientDataBody,
        # The description of the 422 answer.
        "description": "INSUFFICIENT_DATA {n_found, n_required} or WINDOW_TOO_LARGE {max_rows}",
    },
}

# Routes that need the X-User / X-Role headers add these.
# Start the table of extra error answers for routes that need a user.
AUTH_RESPONSES = {
    # 401 means the user header is missing.
    401: {"model": ErrorBody, "description": "UNAUTHENTICATED: X-User or X-Role header missing"},
    # 403 means the role is not allowed to do this.
    403: {"model": ErrorBody, "description": "FORBIDDEN: the role is not allowed"},
}
