"""Quality gates for item [44] Moving range (MR) chart."""
import numpy as np
import pandas as pd

from app.spc import constants
from app.spc.charts_variables import moving_range_mr_chart as mrc
from app.spc.series import SeriesLimit, assemble_mr_series
from app.spc.subgroups import d3_and_d4

R = [12, 15, 11, 14, 13, 16, 12, 14, 15, 13]


def test_44_1():
    r = mrc(R)
    assert abs(r.cl - 2.5556) <= 1e-4 and abs(r.ucl - 8.3478) <= 1e-4 and abs(3.266532 * 2.5556 - 8.3478) <= 5e-4
    assert r.lcl == 0 and max(r.mr) == 4 and max(r.mr) < r.ucl and 8.35 > r.ucl


def test_44_2():
    r = mrc(R)
    assert abs(3.267 * r.cl - 8.3490) <= 1e-3 and abs(r.ucl - 3.267 * r.cl) > 1e-4


def test_44_3():
    r = mrc(R)
    assert len(r.mr) == len(R) - 1
    t = pd.Series(pd.date_range("2026-01-01", periods=10, freq="h"))
    lim = SeriesLimit(1, 13.5, 20.2944, 6.7056, 2.2648, "mr", False, None, None)
    pts, _, _ = assemble_mr_series(np.arange(10), t, np.array(R, float), [lim], [2.5556])
    assert len(pts) == 9


def test_44_4():
    t = pd.Series(pd.date_range("2026-01-01", periods=11, freq="h"))
    x = np.cumsum(np.full(11, 0.1)) + 10                                # nine+ consecutive low moving ranges
    lim = SeriesLimit(1, 10.5, 14.0, 7.0, 1.0, "mr", False, None, None)
    pts, _, ok = assemble_mr_series(np.arange(11), t, x, [lim], [2.5556])
    assert all(p["signals"] == [] for p in pts) and ok is True


def test_44_5():
    assert mrc(R).ucl / mrc(R).cl == d3_and_d4(2)[1] == constants.D4(2)
