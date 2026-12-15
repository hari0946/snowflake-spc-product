# Set the default allowed difference for number comparisons in tests.
DEFAULT_TOL = 1e-4


# Define a function that checks that two numbers are close enough.
def assert_close(actual, expected, tol: float = DEFAULT_TOL) -> None:
    # Explain that the allowed difference is absolute and that a test may pass its own value.
    """Absolute tolerance: |actual - expected| <= tol. A TEST line that states another tolerance
    overrides the default by passing tol=..."""
    # Fail the test with a clear message if the difference is larger than the allowed one.
    assert abs(actual - expected) <= tol, f"{actual!r} != {expected!r} (abs tol {tol})"
