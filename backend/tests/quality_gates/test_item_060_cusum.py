"""Quality gates for item [60] Tabular CUSUM."""
import numpy as np
import pandas as pd

from app.spc.charts_time_weighted import cusum_arl0, tabular_cusum


def _t(n):
    return pd.date_range("2026-01-01", periods=n, freq="h")


def test_60_1():
    r = tabular_cusum([12, 15, 11, 14, 13], _t(5), 13.0, 1.5, 0.5, 5.0)
    assert [round(v, 9) for v in r.c_plus] == [0, 1.25, 0, 0.25, 0]
    assert [round(v, 9) for v in r.c_minus] == [0.25, 0, 1.25, 0, 0]
    assert 0.5 * 1.5 == 0.75 and 5 * 1.5 == 7.5 and not any(r.signal)


def test_60_2():
    r = tabular_cusum([12, 15, 15.9, 16.25, 16.05], _t(5), 13.0, 1.5, 0.5, 5.0)
    for a, b in zip(r.c_plus, (0, 1.25, 3.40, 5.90, 8.20)):
        assert abs(a - b) <= 1e-9
    assert r.signal[:4] == [None] * 4 and r.signal[4] == "high" and r.n_plus[4] == 4
    assert abs(r.shift_estimate - 15.80) <= 1e-9


def test_60_3():
    base = [13.0 + 0.75 + 7.5 / 1]                                   # one reading that lands C+ exactly on H
    assert tabular_cusum([13 + 0.75 + 7.5], _t(1), 13.0, 1.5, 0.5, 5.0).signal == [None]
    assert tabular_cusum([13 + 0.75 + 7.5001], _t(1), 13.0, 1.5, 0.5, 5.0).signal == ["high"]


def test_60_4():
    rng = np.random.default_rng(604)
    for _ in range(100):
        r = tabular_cusum(rng.normal(13, 3, 50), _t(50), 13.0, 1.5, 0.5, 5.0)
        assert min(r.c_plus) >= 0 and min(r.c_minus) >= 0


def test_60_5():
    assert 400 <= cusum_arl0(0.5, 5.0) <= 530
    rng = np.random.default_rng(605)
    lens = []
    for _ in range(400):
        x = rng.standard_normal(3000)
        cp = cm = 0.0
        n = 3000
        for i, v in enumerate(x):
            cp = max(0.0, v - 0.5 + cp); cm = max(0.0, -0.5 - v + cm)
            if cp > 5 or cm > 5:
                n = i + 1
                break
        lens.append(n)
    assert 380 <= np.mean(lens) <= 550
