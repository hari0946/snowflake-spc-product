"""Quality gates for item [192] CUSUM signal (CUSUM chart)."""
import numpy as np
import pandas as pd

from app.spc.charts_time_weighted import tabular_cusum
from app.spc.rules import cusum_signal_cusum_chart as cs

X = [12, 15, 15.9, 16.25, 16.05]


def test_192_1():
    r = cs(X, 13.0, 1.5, 0.5, 5.0)
    assert r["K"] == 0.75 and r["H"] == 7.5
    assert np.allclose(r["c_plus"], [0, 1.25, 3.40, 5.90, 8.20], atol=1e-9)
    assert r["signal"] == [None] * 4 + ["UPPER"] and r["n_plus"][4] == 4 and abs(r["shift_estimate"][4] - 15.80) <= 1e-9
    assert cs([13 + 0.75 + 7.5], 13.0, 1.5, 0.5, 5.0)["signal"] == [None]


def test_192_2():
    r = cs([26 - v for v in X], 13.0, 1.5, 0.5, 5.0)
    assert r["signal"][4] == "LOWER" and abs(r["shift_estimate"][4] - (13 - 0.75 - 8.2 / 4)) <= 1e-9


def test_192_3():
    r = cs(X, 13.0, 1.5, 0.5, 5.0)
    assert abs(r["shift_estimate"][4] - (13.75 + 8.2 / 4)) <= 1e-9 and abs(13.75 + 8.2 / 4 - 15.80) <= 1e-9


def test_192_4():
    r = cs(X + [16.0, 16.0], 13.0, 1.5, 0.5, 5.0)
    assert r["c_plus"][5] > r["c_plus"][4] and r["c_plus"][6] > r["c_plus"][5] and r["signal"][5] == "UPPER" == r["signal"][6]       # no silent reset
    reset = cs(X + [16.0, 16.0], 13.0, 1.5, 0.5, 5.0, restarts=[5])
    assert reset["c_plus"][5] < r["c_plus"][5] and abs(reset["c_plus"][5] - (16.0 - 13.75)) <= 1e-9


def test_192_5():
    t = pd.date_range("2026-01-01", periods=5, freq="h")
    a, b = cs(X, 13.0, 1.5, 0.5, 5.0), tabular_cusum(X, t, 13.0, 1.5, 0.5, 5.0)
    assert np.allclose(a["c_plus"], b.c_plus) and np.allclose(a["c_minus"], b.c_minus) and [s is not None for s in a["signal"]] == [s is not None for s in b.signal]
