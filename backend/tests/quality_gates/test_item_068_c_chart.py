"""Quality gates for item [68] C chart."""
import numpy as np

from app.spc.charts_attribute import c_chart
from app.spc.subgroups import fixed_limits_phase_ii


def test_68_1():
    r = c_chart([3, 5, 4, 6, 2])
    assert abs(r.cl - 4.0) <= 1e-9 and abs(r.ucl - 10.0) <= 1e-9 and r.lcl == 0.0
    assert fixed_limits_phase_ii([11, 10], r.ucl, r.lcl) == ["high", None]
    h = c_chart([16, 16], cbar=16.0)
    assert abs(h.lcl - 4.0) <= 1e-9 and abs(h.ucl - 28.0) <= 1e-9


def test_68_2():
    for cb in (1.0, 5.0, 8.0, 8.99):
        assert c_chart([int(cb)] * 3, cbar=cb).lcl == 0.0
    assert c_chart([9, 9], cbar=9.01).lcl > 0 and c_chart([9, 9], cbar=9.01).lcl_is_clamped is False


def test_68_3():
    rng = np.random.default_rng(683)
    r = c_chart([50] * 3, cbar=50.0)
    c = rng.poisson(50, 1_000_000)
    rate = np.mean((c > r.ucl) | (c < r.lcl))
    assert 0.0015 <= rate <= 0.0045


def test_68_4():
    r = c_chart([6, 10, 8, 8, 8, 8, 8, 8][:2] + [8] * 6)
    d = c_chart([2 * v for v in [3, 5, 4, 6, 2]])
    assert abs(d.cl - 8) <= 1e-9 and abs(d.ucl - (8 + 3 * np.sqrt(8))) <= 1e-9 and abs(d.ucl - 16.4853) <= 1e-4


def test_68_5():
    c = np.array([3, 5, 4, 6, 2])
    r = c_chart(c)
    assert abs(r.ucl - (c.mean() + 3 * np.sqrt(c.mean()))) <= 1e-12 and abs(r.lcl - max(0, c.mean() - 3 * np.sqrt(c.mean()))) <= 1e-12
