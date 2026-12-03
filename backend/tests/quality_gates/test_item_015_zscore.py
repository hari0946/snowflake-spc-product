"""Quality gates for item [15] Z-score."""
import numpy as np

from app.spc.basic_stats import descriptive_reference, z_score
from app.spc.rules import build_context

R = (12, 15, 11, 14, 13, 16, 12, 14, 15, 13)


def test_15_1():
    m, s = descriptive_reference(R)
    assert abs(m - 13.5) <= 1e-4 and abs(s - 1.5811) <= 1e-4
    assert abs(z_score(17, m, s) - 2.2136) <= 1e-4 and abs(z_score(13.5, m, s)) <= 1e-4


def test_15_2():
    m, s = descriptive_reference(R)
    assert z_score(17, 13.5, 1.9) == (17 - 13.5) / 1.9           # baseline: frozen CL and within sigma
    assert z_score(17, m, s) == (17 - m) / s                      # descriptive: the window's own mean and s


def test_15_3():
    x = [0.0] * 9 + [1.0]
    m, s = descriptive_reference(x)
    assert abs(z_score(1.0, m, s) - 2.846) <= 1e-3 and abs(z_score(1.0, m, s) - 9 / np.sqrt(10)) <= 1e-9
    rng = np.random.default_rng(153)
    bound = 9 / np.sqrt(10) + 1e-9
    for _ in range(2000):
        y = rng.normal(0, 1, 10) ** 3
        m, s = descriptive_reference(y)
        assert max(z_score(list(y), m, s)) <= bound and min(z_score(list(y), m, s)) >= -bound


def test_15_4():
    m, s = descriptive_reference(R)
    assert z_score(m + 1.0, m, 1.0) > 0 and z_score(m - 1.0, m, 1.0) < 0
    assert abs(z_score(m + s, m, s) - 1.0) <= 1e-12


def test_15_5():
    cl, sigma_within = 13.5, 2.2648
    pts = [12.0, 15.0, 18.0]
    ctx = build_context(pts, cl, sigma_within)
    assert np.array_equal(ctx.z, (np.array(pts) - cl) / sigma_within)
    s_overall = descriptive_reference(R)[1]
    assert not np.allclose(ctx.z, (np.array(pts) - cl) / s_overall)
