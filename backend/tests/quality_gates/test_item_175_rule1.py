"""Quality gates for item [175] Rule 1: one point beyond 3 sigma."""
import numpy as np
import pandas as pd

from app.spc import rules
from app.spc.series import SeriesLimit, assemble_spread_series, signal_records

BL = [{"rule_code": "beyond_limit", "enabled": True, "params": {}}]


def _ev(x, cl=0.0, sigma=1.0, ucl=None, lcl=None, comparison="strict"):
    return rules.evaluate(x, cl, sigma, rules.CUSTOM, ucl, lcl, custom_rules=BL, limit_comparison=comparison)


def test_175_1():
    s = _ev([3.13, 3.00, -3.01])
    assert [(g["point_index"], g["side"]) for g in s] == [(0, "UPPER"), (2, "LOWER")]
    inc = _ev([3.00], comparison="inclusive")
    assert [(g["point_index"], g["side"]) for g in inc] == [(0, "UPPER")]
    t = pd.Series(pd.date_range("2026-01-01", periods=3, freq="h"))
    lim = SeriesLimit(1, 13.5, 15.8073, 11.1927, 0.7691, "rbar", False, None, None, per_point_n=True, n_ref=5)
    pts, _, _ = assemble_spread_series(np.arange(3), np.arange(1, 4), t, np.array([0.0, 4.0, 4.0]), np.full(3, 5), [lim])
    assert pts[0]["lcl"] == 0.0 and pts[0]["lcl_is_clamped"] is True and pts[0]["signals"] == []       # R chart: LCL clamped, range 0 -> none


def test_175_2():
    s = _ev([3.1, -2.9, 3.3, -2.7], ucl=3.2, lcl=-2.8)
    assert [(g["point_index"], g["side"]) for g in s] == [(1, "LOWER"), (2, "UPPER")]            # 3.1 is inside UCL 3.2; -2.9 is below LCL -2.8


def test_175_3():
    ucl = np.array([3.0, 3.5, 2.5])
    lcl = -ucl
    s = _ev([3.2, 3.2, 2.6], ucl=ucl, lcl=lcl)
    assert [g["point_index"] for g in s] == [0, 2]                                                # point 1 is inside its own wider limits


def test_175_4():
    z = np.random.default_rng(1754).standard_normal(1_000_000)
    rate = len(_ev(z)) / len(z)
    assert abs(rate - 0.0027) <= 0.0003


def test_175_5():
    t = pd.Series(pd.date_range("2026-01-01", periods=3, freq="h"))
    lim = SeriesLimit(1, 0.0, 3.0, -3.0, 1.0, "mr", False, None, None)
    rec = signal_records(np.array([101, 102, 103]), t, np.array([0.0, 3.5, -3.5]), [lim], rules.CUSTOM, custom_rules=BL)
    assert [(r["point_id"], r["rule_code"], r["side"]) for r in rec] == [(102, "beyond_limit", "UPPER"), (103, "beyond_limit", "LOWER")]
