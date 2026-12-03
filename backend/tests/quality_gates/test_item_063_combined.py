"""Quality gates for item [63] Combined Shewhart and CUSUM."""
import numpy as np
import pandas as pd

from app.spc.charts_time_weighted import combined_arl0, combined_shewhart_and_cusum as comb, shewhart_code


def _t(n):
    return pd.date_range("2026-01-01", periods=n, freq="h")


def test_63_1():
    r = comb([14.95, 18.55], _t(2), 13.0, 1.5, 0.5, 5.0, 3.5)
    assert abs(r.cusum.c_plus[1] - 6.0) <= 1e-9 and r.cusum.signal[1] is None
    assert abs(r.z[1] - 3.7) <= 1e-9 and r.shewhart[1] == "high" and r.signal[1] is True
    assert shewhart_code(3.5) == "SHEWHART_3_5" and abs(13 + 3.5 * 1.5 - 18.25) <= 1e-12


def test_63_2():
    assert comb([13 + 3.5 * 1.5], _t(1), 13.0, 1.5, 0.5, 5.0, 3.5).shewhart == [None]
    assert comb([13 + 0.75 + 7.5], _t(1), 13.0, 1.5, 0.5, 5.0, 3.5).cusum.signal == [None]


def test_63_3():
    a = comb([14.95, 18.55, 14.95], _t(3), 13.0, 1.5, 0.5, 5.0)
    b = comb([14.95, 18.55, 14.95], _t(3), 13.0, 1.5, 0.5, 5.0, 100.0)               # Shewhart effectively off
    assert a.cusum.c_plus == b.cusum.c_plus and a.cusum.c_minus == b.cusum.c_minus


def test_63_4():
    assert 330 <= combined_arl0(0.5, 5.0, 3.5) <= 450
    rng = np.random.default_rng(634)
    lens = []
    for _ in range(400):
        cp = cm = 0.0
        n = 3000
        for i, v in enumerate(rng.standard_normal(3000)):
            cp = max(0.0, v - 0.5 + cp); cm = max(0.0, -0.5 - v + cm)
            if cp > 5 or cm > 5 or abs(v) > 3.5:
                n = i + 1
                break
        lens.append(n)
    assert 300 <= np.mean(lens) <= 480


def test_63_5():
    r = comb([13.0, 22.0], _t(2), 13.0, 1.5, 0.5, 5.0, 3.5)
    assert r.cusum.signal[1] == "high" and r.shewhart[1] == "high" and r.signal[1] is True        # both rules, one combined signal
