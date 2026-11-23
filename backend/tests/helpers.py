DEFAULT_TOL = 1e-4


def assert_close(actual, expected, tol: float = DEFAULT_TOL) -> None:
    """Absolute tolerance: |actual - expected| <= tol. A TEST line that states another tolerance
    overrides the default by passing tol=..."""
    assert abs(actual - expected) <= tol, f"{actual!r} != {expected!r} (abs tol {tol})"
