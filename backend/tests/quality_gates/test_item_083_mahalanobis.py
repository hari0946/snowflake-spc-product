"""Quality gates for item [83] Mahalanobis distance."""
import numpy as np
from scipy import stats
from scipy.spatial.distance import mahalanobis as sp_mahal

from app.spc.multivariate import hotelling_t2_individual_readings as t2i, mahalanobis_distance as maha
from tests.quality_gates._mv import MU2, S2, data_with_moments

BASE = data_with_moments(10, MU2, S2)
NEW = np.array([[16.0, 5.0]])


def test_83_1():
    mom, pts = maha(BASE, NEW)
    assert abs(np.linalg.det(S2) - 0.726624) <= 1e-6
    assert abs(pts[-1].d2 - 27.8425) <= 1e-3 and abs(pts[-1].d2 - 27.881) > 1e-3


def test_83_2():
    mom, pts = maha(BASE, NEW)
    assert pts[0].cutoff_type == "beta" and pts[0].in_reference is True and pts[-1].cutoff_type == "f" and pts[-1].in_reference is False
    big = data_with_moments(500, MU2, S2)
    _, p2 = maha(big, NEW, cutoff="chi2")
    assert p2[-1].cutoff_type == "chi2" and abs(p2[-1].cutoff - stats.chi2.ppf(1 - 0.0027, 2)) <= 1e-9


def test_83_3():
    _, pts = maha(BASE, NEW)
    ref = sp_mahal(NEW[0], MU2, np.linalg.inv(S2)) ** 2
    assert abs(pts[-1].d2 - ref) <= 1e-9


def test_83_4():
    _, pts = maha(BASE, NEW)
    assert abs(pts[-1].d2 - t2i(BASE, NEW).t2_new[0]) <= 1e-9


def test_83_5():
    rng = np.random.default_rng(835)
    a = rng.normal(0, 1, (40, 3)) @ rng.normal(0, 1, (3, 3)) + 5
    A = np.array([[2.0, 0.3, 0.1], [0.0, 1.5, -0.4], [0.2, 0.0, 3.0]])
    y = np.array([[1.0, 2.0, 3.0]])
    d1 = maha(a, y)[1][-1].d2
    d2 = maha(a @ A.T + 7, y @ A.T + 7)[1][-1].d2
    assert abs(d1 - d2) <= 1e-6 * d1
