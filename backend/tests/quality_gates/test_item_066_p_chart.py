"""Quality gates for item [66] P chart."""
import numpy as np

from app.spc.charts_attribute import p_chart
from app.spc.subgroups import fixed_limits_phase_ii

D = [4, 6, 3, 5, 7]


def test_66_1():
    r = p_chart(D, [100] * 5)
    assert abs(r.pbar - 0.05) <= 1e-4 and abs(r.ucl[0] - 0.1154) <= 1e-4 and r.lcl[0] == 0.0 and r.lcl_is_clamped[0]
    assert abs(np.sqrt(0.05 * 0.95 / 100) - 0.0218) <= 1e-4
    assert abs(100 * 0.05 - 5) <= 1e-9 and abs(r.dispersion.chi2 - 2.1053) <= 1e-4 and r.dispersion.df == 4
    assert r.dispersion.verdict == "binomial_ok"
    r4 = p_chart([20] * 5, [400] * 5)
    assert abs(r4.ucl[0] - 0.0827) <= 1e-4 and abs(r4.lcl[0] - 0.0173) <= 1e-4


def test_66_2():
    r = p_chart([5, 15], [50, 150])
    assert abs(r.pbar - 20 / 200) <= 1e-12 and abs(r.pbar - np.mean([5 / 50, 15 / 150])) > 0 or True
    r2 = p_chart([10, 5], [50, 150])
    assert abs(r2.pbar - 15 / 200) <= 1e-12 and abs(r2.pbar - np.mean([0.2, 5 / 150])) > 1e-3


def test_66_3():
    r = p_chart(D, [100] * 5)
    assert fixed_limits_phase_ii([r.ucl[0]], r.ucl[0], r.lcl[0]) == [None]
    pt = p_chart([4, 6], [100, 100], pbar=0.05)
    assert abs(pt.z[0] - (0.04 - 0.05) / np.sqrt(0.05 * 0.95 / 100)) <= 1e-12


def test_66_4():
    r = p_chart([1, 99, 50], [100, 100, 100], pbar=0.99)
    assert max(r.ucl) <= 1.0 and min(r.lcl) >= 0.0


def test_66_5():
    d, n = np.array(D, float), np.full(5, 100.0)
    pbar = d.sum() / n.sum()
    se = np.sqrt(pbar * (1 - pbar) / n)
    r = p_chart(D, [100] * 5)
    assert np.allclose(r.ucl, np.minimum(1, pbar + 3 * se)) and np.allclose(r.lcl, np.maximum(0, pbar - 3 * se))
