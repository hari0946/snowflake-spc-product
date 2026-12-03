"""Quality gates for item [21] Tolerance interval."""
import numpy as np
from scipy import stats

from app.spc.basic_stats import (sample_standard_deviation as sd, tolerance_factor_exact,
                                 tolerance_factor_howe, tolerance_interval)

R = (12, 15, 11, 14, 13, 16, 12, 14, 15, 13)


def test_21_1():
    r = tolerance_interval(R, 0.99, 0.95, method="howe", lsl=8, usl=19)
    assert abs(r.k_howe - 4.4446) <= 1e-3 and abs(r.k_exact - 4.4369) <= 1e-3
    assert abs(r.lower - 6.4725) <= 1e-3 and abs(r.upper - 20.5275) <= 1e-3
    assert r.inside_spec is False


def test_21_2():
    r = tolerance_interval(R, 0.99, 0.95)
    assert r.k_method == "exact_iso16269_6" and tolerance_interval(R, 0.99, 0.95, method="howe").k_method == "howe"
    assert abs(r.k_howe - r.k_exact) / r.k_exact < 0.01
    gaps = {n: tolerance_factor_howe(n, 0.99, 0.95) - tolerance_factor_exact(n, 0.99, 0.95) for n in (30, 100)}
    print("howe - exact gap:", gaps)
    assert abs(tolerance_factor_exact(100, 0.99, 0.95) - 2.934) <= 0.01
    assert abs(tolerance_factor_howe(100, 0.99, 0.95) - 2.934) <= 0.01


def test_21_3():
    k = lambda n, p, g: tolerance_factor_exact(n, p, g)
    assert k(10, 0.90, 0.95) < k(10, 0.95, 0.95) < k(10, 0.99, 0.95)
    assert k(10, 0.99, 0.90) < k(10, 0.99, 0.95) < k(10, 0.99, 0.99)
    assert k(10, 0.99, 0.95) > k(20, 0.99, 0.95) > k(50, 0.99, 0.95)
    h = tolerance_factor_howe
    assert h(10, 0.90, 0.95) < h(10, 0.99, 0.95) and h(10, 0.99, 0.90) < h(10, 0.99, 0.95) and h(10, 0.99, 0.95) > h(40, 0.99, 0.95)


def test_21_4():
    n, P, g = 10, 0.99, 0.95
    ref = stats.norm.ppf((1 + P) / 2) * np.sqrt((n - 1) * (1 + 1 / n) / stats.chi2.ppf(1 - g, n - 1))
    assert abs(tolerance_factor_howe(n, P, g) - ref) <= 1e-12


def test_21_5():
    rng = np.random.default_rng(215)
    k = tolerance_factor_howe(30, 0.9, 0.95)
    ok = 0
    reps = 5000
    for _ in range(reps):
        x = rng.normal(size=30)
        m, s = x.mean(), sd(x)
        cover = stats.norm.cdf(m + k * s) - stats.norm.cdf(m - k * s)       # share of a large new sample inside
        ok += cover >= 0.9
    assert ok / reps >= 0.94
