"""Quality gates for item [84] Multivariate capability (MCp)."""
import math

import numpy as np
from scipy import special, stats

from app.spc.multivariate import multivariate_capability_mcp as mcp
from tests.quality_gates._mv import data_with_moments

S = np.array([[2.0, 0.5], [0.5, 2.0]])
S = S * (3.56 ** 0.5 / np.sqrt(np.linalg.det(S)))                              # |S| = 3.56
LSL, USL = [-5.5, -2.5], [5.5, 2.5]                                             # tolerances 11 and 5


def _x(mean=(0.0, 0.0)):
    return data_with_moments(200, mean, S, seed=3)


def test_84_1():
    assert abs(np.linalg.det(S) - 3.56) <= 1e-9
    c = stats.chi2.ppf(0.9973, 2)
    area = math.pi * c * math.sqrt(3.56) / special.gamma(2)
    assert abs(c - 11.8290) <= 1e-3 and abs(area - 70.1170) <= 1e-2
    assert abs(11 * 5 / area - 0.7844) <= 1e-3                                    # the source's rectangle method
    assert abs(math.pi * 5.5 * 2.5 / area - 43.2 / 70.1170) <= 1e-3 and abs(43.2 / 70.1170 - 0.616) <= 1e-3
    assert abs(mcp(_x(), LSL, USL).mcp - 13.75 / (c * math.sqrt(3.56))) <= 1e-9


def test_84_2():
    c = stats.chi2.ppf(0.9973, 2)
    ref = (math.pi * 5.5 * 2.5) / (math.pi * c * math.sqrt(3.56) / special.gamma(2))
    assert abs(mcp(_x(), LSL, USL).mcp - ref) <= 1e-9


def test_84_3():
    on, off = mcp(_x(), LSL, USL), mcp(_x((2.0, 1.0)), LSL, USL)
    assert abs(on.mcp - off.mcp) <= 1e-9 and off.mcpm < on.mcpm and off.expected_ppm_joint > on.expected_ppm_joint


def test_84_4():
    assert mcp(_x(), LSL, USL).method == "taam_ellipsoid"


def test_84_5():
    x = np.random.default_rng(845).normal(10, 2, (200, 1))
    r = mcp(x, [4.0], [16.0])
    cp = 12.0 / (6 * x.std(ddof=1))
    assert abs(r.mcp - cp) <= 1e-3 * cp
