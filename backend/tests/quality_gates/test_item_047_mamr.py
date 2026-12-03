"""Quality gates for item [47] Moving average chart (MAMR)."""
import numpy as np
import pandas as pd

from app.spc.charts_variables import i_chart_individuals, moving_average_chart_mamr as mamr
from app.spc.series import SeriesLimit, assemble_mamr_series
from app.spc.subgroups import fixed_limits_phase_ii

R = [12, 15, 11, 14, 13, 16, 12, 14, 15, 13]
T = pd.Series(pd.date_range("2026-01-01", periods=10, freq="h"))


def test_47_1():
    r = mamr(R, T, 3)
    assert abs(r.ma[2] - 12.6667) <= 1e-3 and abs(r.ma[3] - 13.3333) <= 1e-3 and abs(r.ma[4] - 12.6667) <= 1e-3
    sigma = i_chart_individuals(R).sigma
    assert abs(sigma - 2.2648) <= 1e-3
    assert abs(13.5 + 3 * sigma / np.sqrt(3) - 17.4227) <= 1e-3 and abs(13.5 - 3 * sigma / np.sqrt(3) - 9.5773) <= 1e-3
    assert abs(3 * sigma - 6.7944) <= 1e-3 and abs(3 * sigma / np.sqrt(2) - 4.8044) <= 1e-3


def test_47_2():
    r = mamr(R, T, 3)
    assert r.w_eff[:4] == [1, 2, 3, 3]
    lim = SeriesLimit(1, 13.5, 20.2944, 6.7056, 2.2648, "mr", False, None, None)
    pts = assemble_mamr_series(np.arange(10), T, np.array(R, float), [lim], 3)
    assert abs(pts[0]["ucl"] - (13.5 + 3 * 2.2648)) <= 1e-9 and abs(pts[1]["ucl"] - (13.5 + 3 * 2.2648 / np.sqrt(2))) <= 1e-9


def test_47_3():
    rng = np.random.default_rng(473)
    x = rng.normal(10, 2, 60)
    ma = mamr(x, pd.Series(pd.date_range("2026-01-01", periods=60, freq="h")), 5).ma
    ref = pd.Series(x).rolling(5, min_periods=1).mean().to_numpy()
    assert np.max(np.abs(np.array(ma) - ref)) <= 1e-12


def test_47_4():
    assert fixed_limits_phase_ii([17.4227], 17.4227, 9.5773) == [None]


def test_47_5():
    t = pd.Series(pd.date_range("2026-01-01", periods=15, freq="h"))
    lim = SeriesLimit(1, 13.5, 20.2944, 6.7056, 2.2648, "mr", False, None, None)
    pts = assemble_mamr_series(np.arange(15), t, np.full(15, 14.0), [lim], 3)      # a long run above the centre line
    assert all(p["signals"] == [] for p in pts)
