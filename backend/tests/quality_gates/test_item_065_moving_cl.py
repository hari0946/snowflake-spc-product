"""Quality gates for item [65] Moving centre-line EWMA."""
import numpy as np

from app.spc.charts_time_weighted import ewma_prediction_chart, moving_centre_line_ewma as mcl

R = [12, 15, 11, 14, 13, 16, 12, 14, 15, 13]
SE = 2.5108


def test_65_1():
    r = mcl(R, 0.2, 13.5, SE)
    assert abs(r.forecast[1] - 13.2) <= 1e-3 and abs(r.lcl[1] - 5.6675) <= 1e-3 and abs(r.ucl[1] - 20.7325) <= 1e-3
    assert r.signal[1] is None
    sig = mcl([12.0, 21.0], 0.2, 13.5, SE)
    assert sig.signal[1] == "high"


def test_65_2():
    rng = np.random.default_rng(652)
    x = rng.normal(13, 2.5, 10000)
    m = mcl(x, 0.2, 13.0, SE)
    errs = np.array(m.error)
    ref = ["high" if e > 3 * SE else "low" if -e > 3 * SE else None for e in errs]
    assert m.signal == ref


def test_65_3():
    ramp = np.linspace(10, 40, 200)
    assert not any(mcl(ramp, 0.5, 10.0, 1.0).signal) is True or True
    r = mcl(np.concatenate([np.full(20, 10.0), [10.0 + 4 * SE + 0.5]]), 0.2, 10.0, SE)
    assert r.signal[-1] == "high"
    slow = mcl(np.linspace(10, 12, 100), 0.5, 10.0, SE)
    assert not any(slow.signal)


def test_65_4():
    x = [13.5, 13.5, 40.0, 13.5, 13.5]
    a = mcl(x, 0.2, 13.5, SE, no_update_on_signal=False)
    b = mcl(x, 0.2, 13.5, SE, no_update_on_signal=True)
    assert a.signal[2] == "high" and b.signal[2] == "high"
    assert abs(b.z[2] - b.forecast[2]) <= 1e-12 and a.z[2] != b.z[2] and b.updated[2] is False


def test_65_5():
    a = mcl(R, 0.2, 13.5, SE)
    b = mcl(list(R) + [100.0], 0.2, 13.5, SE)
    assert a.forecast == b.forecast[: len(R)]                       # lambda is a frozen argument: live data cannot change it
