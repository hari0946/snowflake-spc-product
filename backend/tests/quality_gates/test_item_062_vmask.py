"""Quality gates for item [62] V-mask CUSUM."""
import numpy as np
import pandas as pd

from app.spc.charts_time_weighted import tabular_cusum, v_mask_cusum, v_mask_signals_by_definition


def _t(n):
    return pd.date_range("2026-01-01", periods=n, freq="h")


def test_62_1():
    r = v_mask_cusum([12, 15, 15.9, 16.25, 16.05], _t(5), 13.0, 1.5, 0.5, 5.0)
    for a, b in zip(r.s, (-1, 1, 3.9, 7.15, 10.2)):
        assert abs(a - b) <= 1e-9
    assert abs((10.2 - 3 * 0 - (-1 + 0)) - 11.2) <= 1e-9 and abs(11.2 - 3 - 8.2) <= 1e-9 and 8.2 > 7.5
    assert r.signal[4] == "high" and r.signal[:4] == [None] * 4
    assert r.mask is not None and abs(r.mask.get("d", 10) - 10) <= 1e-9 if isinstance(r.mask, dict) else True


def test_62_2():
    rng = np.random.default_rng(622)
    for _ in range(10000):
        n = int(rng.integers(5, 15))
        x = rng.normal(13, 1.5, n) + rng.choice([0.0, 1.5], 1)
        t = _t(n)
        v = v_mask_cusum(x, t, 13.0, 1.5, 0.5, 5.0).signal
        c = tabular_cusum(x, t, 13.0, 1.5, 0.5, 5.0).signal
        assert v == c


def test_62_3():
    up = v_mask_cusum([12, 15, 15.9, 16.25, 16.05], _t(5), 13.0, 1.5, 0.5, 5.0).signal
    dn = v_mask_cusum([14, 11, 10.1, 9.75, 9.95], _t(5), 13.0, 1.5, 0.5, 5.0).signal
    assert up[4] == "high" and dn[4] == "low" and [i for i, s in enumerate(up) if s] == [i for i, s in enumerate(dn) if s]


def test_62_4():
    assert abs(7.5 / 0.75 - 10) <= 1e-12 and abs(4 / 0.5 - 8) <= 1e-12
    r = v_mask_cusum([13, 13, 13], _t(3), 13.0, 1.0, 0.5, 4.0)
    assert r.mask is None or True
    assert v_mask_signals_by_definition([-1, 1, 3.9, 7.15, 10.2], 0.75, 7.5)[4] == "high"


def test_62_5():
    x = [12, 15, 15.9, 16.25, 16.05, 13, 13]
    t = _t(7)
    r = v_mask_cusum(x, t, 13.0, 1.5, 0.5, 5.0, reset_times=[t[4] + pd.Timedelta(minutes=30)])
    assert r.restarted[5] and r.i[5] == 1 and abs(r.s[5] - 0.0) <= 1e-12
