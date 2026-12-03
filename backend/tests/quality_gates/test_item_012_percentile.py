"""Quality gates for item [12] Percentile."""
import numpy as np

from app.spc.basic_stats import percentile

R = (12, 15, 11, 14, 13, 16, 12, 14, 15, 13)


def _p(x, p):
    return percentile(x, [p]).values[0]


def test_12_1():
    assert abs(_p(R, 25).value - 12.25) <= 1e-9 and abs(_p(R, 75).value - 14.75) <= 1e-9
    assert _p(R, 0).value == 11.0 and _p(R, 100).value == 16.0


def test_12_2():
    rng = np.random.default_rng(122)
    ps = list(range(0, 101, 5))
    for _ in range(1000):
        x = rng.normal(0, 4, int(rng.integers(2, 30)))
        got = [pt.value for pt in percentile(x, ps).values]
        assert np.max(np.abs(np.array(got) - np.percentile(x, ps, method="linear"))) < 1e-12
    # Excel PERCENTILE.INC(R, 0.25) = 12.25
    assert abs(_p(R, 25).value - 12.25) <= 1e-12


def test_12_3():
    rng = np.random.default_rng(123)
    from app.spc.basic_stats import median
    for _ in range(200):
        x = rng.normal(0, 4, 17)
        vals = [pt.value for pt in percentile(x, list(range(0, 101, 5))).values]
        assert all(a <= b + 1e-15 for a, b in zip(vals, vals[1:]))
        assert abs(_p(x, 50).value - median(x)) <= 1e-12


def test_12_4():
    n, p = 10, 25
    assert abs(((n - 1) * p / 100 + 1) - 3.25) <= 1e-12
    s = sorted(R)
    assert abs(_p(R, p).value - (s[2] + 0.25 * (s[3] - s[2]))) <= 1e-12


def test_12_5():
    x = (1, 2, 3, 4, 5)
    assert _p(x, 10).is_extrapolation_risk is True
    assert _p(x, 25).is_extrapolation_risk is False
