"""Quality gates for item [70] Laney P' and U'."""
import numpy as np

from app.spc import constants
from scipy import stats

from app.spc.charts_attribute import laney_pp_and_up as laney, p_chart

D, N = [4, 6, 3, 5, 7], [100] * 5


def test_70_1():
    r = laney("P", D, N)
    for a, b in zip(r.z, (-0.4588, 0.4588, -0.9177, 0.0, 0.9177)):
        assert abs(a - b) <= 1e-4
    mr = np.abs(np.diff(r.z))
    assert np.allclose(mr, (0.9177, 1.3765, 0.9177, 0.9177), atol=1e-4) and abs(mr.mean() - 1.0324) <= 1e-4
    assert abs(r.sigma_z - 0.9149) <= 1e-4 and abs(3 * r.sigma_z * np.sqrt(0.05 * 0.95 / 100) - 0.0598) <= 1e-4
    assert abs(r.ucl[0] - 0.1098) <= 1e-4 and r.lcl[0] == 0.0
    assert abs(mr.mean() / 1.128 - 0.9152) <= 1e-4 and abs(r.sigma_z - 0.9152) > 1e-5


def test_70_2():
    r = laney("P", D, N, sigma_z=1.0)
    p = p_chart(D, N)
    assert np.allclose(r.ucl, p.ucl) and np.allclose(r.lcl, p.lcl)


def test_70_3():
    r = laney("P", D, N)
    assert abs(r.dispersion.chi2 - 2.1053) <= 1e-4 and r.dispersion.df == 4
    rng = np.random.default_rng(703)
    p = rng.beta(5, 95, 40)
    d = rng.binomial(1000, p)
    o = laney("P", d, [1000] * 40)
    assert o.sigma_z > 1 and o.dispersion.verdict == "overdispersed"


def test_70_4():
    c = [6, 9, 4, 10, 5]
    r = laney("U", c, [2, 3, 2, 3, 2])
    assert all(v >= 0 for v in r.lcl) and r.sigma_z > 0
    se = np.sqrt(r.center / np.array([2, 3, 2, 3, 2]))
    z = (np.array(c) / np.array([2, 3, 2, 3, 2]) - r.center) / se
    assert abs(r.sigma_z - np.mean(np.abs(np.diff(z))) / constants.d2(2)) <= 1e-9


def test_70_5():
    rng = np.random.default_rng(705)
    d = rng.binomial(100, 0.05, 30)
    order = rng.permutation(30)
    sorted_ = laney("P", d, [100] * 30).sigma_z
    shuffled = laney("P", d[order], [100] * 30).sigma_z
    assert sorted_ != shuffled                         # the moving range depends on order, so the service sorts first
    times = np.arange(30)[order]                       # the service sorts by MEASURED_AT first
    resorted = laney("P", d[order][np.argsort(times)], [100] * 30).sigma_z
    assert resorted == sorted_
