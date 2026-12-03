"""Quality gates for item [59] EWMA steady-state limits."""
import math

from app.spc.charts_time_weighted import ewma_half_width, ewma_steady_state_limits as ss, steady_state_half_width


def test_59_1():
    r = ss(13.0, 1.5, 0.2, 3.0)
    assert abs(math.sqrt(0.2 / 1.8) - 0.3333) <= 1e-4 and abs(r.half_width - 1.5) <= 1e-4
    assert abs(r.lcl - 11.5) <= 1e-4 and abs(r.ucl - 14.5) <= 1e-4
    assert r.converged_at_i == 9 == math.ceil(math.log(0.02) / (2 * math.log(0.8)))
    assert abs(ss(13.0, 1.5, 1.0, 3.0).half_width - 4.5) <= 1e-4


def test_59_2():
    h = steady_state_half_width(1.5, 0.2, 3.0)
    assert abs(ewma_half_width(9, 1.5, 0.2, 3.0) - h) / h < 0.01
    assert abs(ewma_half_width(3, 1.5, 0.2, 3.0) - h) / h >= 0.01


def test_59_3():
    assert ss(13.0, 1.5, 0.1, 3.0).converged_at_i == 19


def test_59_4():
    for lam in (0.1, 0.2, 0.5):
        h = steady_state_half_width(1.5, lam, 3.0)
        assert all(h > ewma_half_width(i, 1.5, lam, 3.0) for i in range(1, 21))


def test_59_5():
    a, b = ss(13.0, 1.5, 0.2, 3.0), ss(13.0, 1.5, 0.2, 3.0)
    assert a == b and abs((a.ucl + a.lcl) / 2 - 13.0) <= 1e-12
