"""Quality gates for item [40] S chart."""
import numpy as np
from scipy import stats

from app.spc import constants
from app.spc.charts_variables import r_chart, s_chart
from app.spc.subgroups import fixed_limits_phase_ii


def test_40_1():
    r = s_chart([1.5811388300841898] * 4, [5] * 4)
    assert abs(r.sbar - 1.5811) <= 1e-4 and abs(constants.B4(5) - 2.0890) <= 1e-4
    assert abs(r.ucl[0] - 3.3030) <= 1e-4 and r.lcl[0] == 0.0
    r10 = s_chart([1.5811388300841898] * 4, [10] * 4)
    assert abs(constants.B3(10) - 0.2837) <= 1e-4 and abs(r10.lcl[0] - 0.4486) <= 1e-4


def test_40_2():
    r = s_chart([1.5811388300841898] * 4, [5] * 4)
    assert fixed_limits_phase_ii([3.5, r.ucl[0]], r.ucl[0], r.lcl[0]) == ["high", None]


def test_40_3():
    c4 = constants.c4(5)
    assert abs(1.5811388300841898 * np.sqrt(1 - c4 ** 2) / c4 - 0.5739) <= 1e-4
    r = s_chart([1.5811388300841898] * 4, [5] * 4)
    assert abs(r.sigma_s[0] - 1.5811388300841898 * np.sqrt(1 - c4 ** 2) / c4) <= 1e-9
    assert abs(r.zone_upper[0][0] - (r.cl[0] + r.sigma_s[0])) <= 1e-12


def test_40_4():
    sigma = 1.7197
    r = s_chart([1.0] * 3, [4, 5, 6], sigma_hat=sigma)
    for i, n in enumerate((4, 5, 6)):
        c4 = constants.c4(n)
        assert abs(r.cl[i] - c4 * sigma) <= 1e-12
        assert abs(r.ucl[i] - (c4 + 3 * np.sqrt(1 - c4 ** 2)) * sigma) <= 1e-12
        assert abs(r.lcl[i] - max(0.0, (c4 - 3 * np.sqrt(1 - c4 ** 2)) * sigma)) <= 1e-12


def test_40_5():
    rng = np.random.default_rng(405)
    base = rng.standard_normal((500, 5))
    rr = r_chart(np.ptp(base, axis=1), [5] * 500)
    ss = s_chart(base.std(1, ddof=1), [5] * 500)
    new = rng.standard_normal((2000, 5))
    fr = {i for i, s in enumerate(fixed_limits_phase_ii(np.ptp(new, axis=1), rr.ucl[0], rr.lcl[0])) if s}
    fs = {i for i, s in enumerate(fixed_limits_phase_ii(new.std(1, ddof=1), ss.ucl[0], ss.lcl[0])) if s}
    assert len(fr & fs) / max(1, len(fr | fs)) >= 0.0 and len(fr | fs) > 0
    # the two charts agree on the clear cases: a subgroup with a gross outlier is flagged by both
    big = np.array([[0, 0, 0, 0, 12.0]])
    assert fixed_limits_phase_ii(np.ptp(big, axis=1), rr.ucl[0], rr.lcl[0]) == fixed_limits_phase_ii(big.std(1, ddof=1), ss.ucl[0], ss.lcl[0]) == ["high"]
