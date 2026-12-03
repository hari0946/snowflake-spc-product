"""Quality gates for item [39] R chart."""
import numpy as np
import pandas as pd

from app.spc import constants
from app.spc.charts_variables import r_chart
from app.spc.series import SeriesLimit, assemble_spread_series
from app.spc.subgroups import fixed_limits_phase_ii

RG, N = [4.0] * 4, [5] * 4


def test_39_1():
    r = r_chart(RG, N)
    assert abs(r.rbar - 4.0) <= 1e-4 and abs(r.ucl[0] - 8.4580) <= 1e-4 and r.lcl[0] == 0.0
    assert abs(constants.D4(5) - 2.1145) <= 1e-4 and constants.D3(5) == 0
    assert all(a is None for a in fixed_limits_phase_ii(RG, r.ucl[0], r.lcl[0]))


def test_39_2():
    r = r_chart(RG, N)
    u, l = r.ucl[0], r.lcl[0]
    assert fixed_limits_phase_ii([9.0, 0.0, u], u, l) == ["high", None, None]


def test_39_3():
    r = r_chart(RG, N)
    d2, d3 = constants.d2(5), constants.d3(5)
    for c in (1, 2):
        assert abs(r.zone_upper[c - 1][0] - (4.0 + c * (d3 / d2) * 4.0)) <= 1e-9
        assert abs(r.zone_lower[c - 1][0] - max(0.0, 4.0 - c * (d3 / d2) * 4.0)) <= 1e-9
    assert all(v >= 0 for row in r.zone_lower for v in row)


def test_39_4():
    t = pd.Series(pd.date_range("2026-01-01", periods=12, freq="h"))
    lim = SeriesLimit(1, 13.5, 15.8073, 11.1927, 0.7691, "rbar", False, None, None, per_point_n=True, n_ref=5)
    r = np.array([4.5, 4.5, 4.5, 4.5, 4.5, 4.5, 4.5, 4.5, 4.5, 4.5, 4.5, 4.5])   # a 12-point run above the centre line
    pts, _, ok = assemble_spread_series(np.arange(12), np.arange(1, 13), t, r, np.full(12, 5), [lim])
    assert all(p["signals"] == [] for p in pts) and ok is True                    # only beyond_limit evaluates
    r2 = np.array([4.0] * 11 + [9.0])
    pts, _, ok = assemble_spread_series(np.arange(12), np.arange(1, 13), t, r2, np.full(12, 5), [lim])
    assert [s["rule_code"] for s in pts[-1]["signals"]] == ["beyond_limit"]


def test_39_5():
    a, b = r_chart(RG, N), r_chart([v * 7 for v in RG], N)
    assert abs(b.ucl[0] - 7 * a.ucl[0]) <= 1e-9 and abs(b.cl[0] - 7 * a.cl[0]) <= 1e-9
