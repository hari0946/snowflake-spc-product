"""Quality gates for item [73] T chart."""
import numpy as np
import pytest

from app.spc.charts_attribute import T_EXPONENT, t_back_transform, t_chart, t_transform
from app.spc.charts_variables import i_chart_individuals


def test_73_1():
    y = t_transform([10.0, 1.0, 0.0])
    assert abs(y[0] - 1.8957) <= 1e-4 and abs(10.0 ** (1 / 3.6) - 1.8957) <= 1e-4 and abs(10.0 ** 0.2777 - 1.8957) > 1e-4
    assert abs(t_back_transform(y[:1])[0] - 10.0) <= 1e-4 and abs(1.8957 ** 3.6 - 10.0) <= 1e-2
    assert y[1] == 1.0 and y[2] == 0.0


def test_73_2():
    assert T_EXPONENT == 1.0 / 3.6 and T_EXPONENT not in (0.2777, 0.28)


def test_73_3():
    rng = np.random.default_rng(733)
    r = t_chart(rng.exponential(10, 30))
    assert r.lcl_time >= 0.0
    low = t_chart([0.1, 50.0, 0.2, 60.0, 0.1, 70.0])
    assert low.lcl_y < 0 and low.lcl_time == 0.0 and low.lcl_is_clamped is True


def test_73_4():
    rng = np.random.default_rng(734)
    t = rng.exponential(10, 40)
    r = t_chart(t)
    ref = i_chart_individuals(t_transform(t))
    assert abs(r.cl_y - ref.cl) <= 1e-12 and abs(r.ucl_y - ref.ucl) <= 1e-12 and abs(r.lcl_y - ref.lcl) <= 1e-12


def test_73_5():
    rng = np.random.default_rng(735)
    r = t_chart(rng.exponential(10, 20000))
    y = t_transform(rng.exponential(10, 1_000_000))
    rate = np.mean((y > r.ucl_y) | (y < r.lcl_y))
    assert 0.0004 <= rate <= 0.0015                                  # about 0.07 % per point
