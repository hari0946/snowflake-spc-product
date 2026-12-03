"""Quality gates for item [82] Generalized variance chart."""
import math

import numpy as np
from scipy import stats

from app.spc.multivariate import generalized_variance_chart as gvc, gv_constants, gv_limits
from tests.quality_gates._mv import data_with_moments


def test_82_1():
    b1, b2 = gv_constants(5, 2)
    assert abs(b1 - 0.75) <= 1e-4 and abs(b2 - 0.84375) <= 1e-4 and abs(math.sqrt(b2) - 0.9186) <= 1e-4
    r = gv_limits(3.56, 5, 2)
    assert abs(r.cl - 2.67) <= 1e-3 and abs(r.ucl - 12.4802) <= 1e-3 and r.lcl == 0.0 and r.lcl_is_clamped
    assert abs(3.56 * (b1 - 3 * math.sqrt(b2)) - (-7.1402)) <= 1e-3


def test_82_2():
    rng = np.random.default_rng(822)
    g = [rng.normal(0, 1, (6, 3)) for _ in range(12)]
    r = gvc(g)
    assert np.allclose(r.det_s, [np.linalg.det(np.cov(x, rowvar=False)) for x in g], atol=1e-12)
    n, p = 6, 3
    pr = lambda off: math.prod(n - i + off for i in range(1, p + 1))
    assert abs(r.limits.b1 - (n - 1) ** (-p) * pr(0)) <= 1e-12
    assert abs(r.limits.b2 - (n - 1) ** (-2 * p) * pr(0) * (pr(2) - pr(0))) <= 1e-12


def test_82_3():
    r = gv_limits(3.56, 5, 2, "probability")
    q = lambda prob: stats.chi2.ppf(prob, 2 * 5 - 4)
    for got, prob in ((r.ucl, 1 - 0.00135), (r.lcl, 0.00135)):
        assert abs(got - 3.56 * (q(prob) / (2 * 4)) ** 2) <= 1e-9


def test_82_4():
    rng = np.random.default_rng(824)
    x = rng.normal(0, 1, (6, 2))
    k = 3.0
    scaled = x * np.array([k, 1.0])
    assert abs(np.linalg.det(np.cov(scaled, rowvar=False)) - k ** 2 * np.linalg.det(np.cov(x, rowvar=False))) <= 1e-9


def test_82_5():
    rng = np.random.default_rng(825)
    sig = np.array([[2.0, 0.6], [0.6, 1.0]])
    dets = [np.linalg.det(np.cov(rng.multivariate_normal([0, 0], sig, 5), rowvar=False)) for _ in range(40000)]
    b1, _ = gv_constants(5, 2)
    assert abs(np.mean(dets) - b1 * np.linalg.det(sig)) / (b1 * np.linalg.det(sig)) < 0.02
