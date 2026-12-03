"""Quality gates for item [58] EWMA chart."""
import numpy as np
import pytest
import pandas as pd

from app.spc.charts_time_weighted import ewma_arl0, ewma_chart, ewma_half_width

X = [12, 15, 11, 14, 13]
T = pd.date_range("2026-01-01", periods=5, freq="h")


def test_58_1():
    r = ewma_chart(X, T, 13.0, 1.5, 0.2, 3.0)
    for a, b in zip(r.z, (12.8, 13.24, 12.792, 13.0336, 13.0269)):
        assert abs(a - b) <= 1e-4
    assert abs(ewma_half_width(1, 1.5, 0.2, 3) - 0.9) <= 1e-4 and abs(ewma_half_width(5, 1.5, 0.2, 3) - 1.4172) <= 1e-4


def test_58_2():
    r = ewma_chart(X, T, 13.0, 1.5, 1.0, 3.0)
    assert r.z == [float(v) for v in X]
    assert all(abs((u - 13.0) - 4.5) <= 1e-12 for u in r.ucl) and all(abs((13.0 - l) - 4.5) <= 1e-12 for l in r.lcl)


def test_58_3():
    rng = np.random.default_rng(583)
    x = rng.normal(13, 1.5, 100)
    t = pd.date_range("2026-01-01", periods=100, freq="h")
    r = ewma_chart(x, t, 13.0, 1.5, 0.2, 3.0)
    ref = pd.Series(np.concatenate([[13.0], x])).ewm(alpha=0.2, adjust=False).mean().to_numpy()[1:]
    assert np.max(np.abs(np.array(r.z) - ref)) <= 1e-12


def test_58_4():
    x = [13, 13, 18, 18, 18, 13, 13, 13]
    t = pd.date_range("2026-01-01", periods=8, freq="h")
    r = ewma_chart(x, t, 13.0, 1.5, 0.2, 3.0, reset_times=[t[4] + pd.Timedelta(minutes=30)])
    assert r.restarted[5] and r.i[5] == 1 and abs(r.z[5] - (0.2 * 13 + 0.8 * 13.0)) <= 1e-12


def test_58_5():
    assert 450 <= ewma_arl0(0.2, 2.962) <= 560                                   # in-control ARL about 500
    rng = np.random.default_rng(585)
    lens = []
    t = pd.date_range("2026-01-01", periods=2000, freq="h")
    for _ in range(300):
        r = ewma_chart(rng.standard_normal(2000), t, 0.0, 1.0, 0.2, 2.962, limit_form="steady_state")
        s = [i for i, v in enumerate(r.signal) if v]
        lens.append(s[0] + 1 if s else 2000)
    assert abs(np.mean(lens) - ewma_arl0(0.2, 2.962)) / ewma_arl0(0.2, 2.962) < 0.25      # the simulation agrees with the Markov value
